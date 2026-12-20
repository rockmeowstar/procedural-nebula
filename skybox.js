import { vertex, fragment } from "./skybox-shader.js";

const canvas = document.querySelector("#sky");
const status = document.querySelector("#status");
const randomButton = document.querySelector("#random");
const exportButton = document.querySelector("#export");
const galaxySelect = document.querySelector("#galaxy");
const galaxies = ["spiral", "lenticular", "elliptical", "irregular"];
const side = 4096;
const localCUDA = document.querySelector('meta[name="skybox-backend"]')?.content === "cuda";
const sourceSide = localCUDA ? 4096 : 2048;
const regionCount = 4;
const faces = ["pos-x", "neg-x", "pos-y", "neg-y", "pos-z", "neg-z"];

function makeProgram(gl) {
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(program, shader);
        gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    return program;
}

const hex = bytes => Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
const randomSeed = () => hex(crypto.getRandomValues(new Uint8Array(20)));

function skyRotation(seed) {
    const unit = offset => parseInt(seed.slice(offset, offset + 8), 16) / 0x100000000;
    const t = unit(8), a = 2 * Math.PI * unit(16), b = 2 * Math.PI * unit(24);
    // Uniform unit quaternion: the plane normal and the rotation around it
    // are both unrestricted.
    const x = Math.sqrt(1 - t) * Math.sin(a);
    const y = Math.sqrt(1 - t) * Math.cos(a);
    const z = Math.sqrt(t) * Math.sin(b);
    const w = Math.sqrt(t) * Math.cos(b);
    return [
        1 - 2*(y*y + z*z), 2*(x*y + z*w),     2*(x*z - y*w),
        2*(x*y - z*w),     1 - 2*(x*x + z*z), 2*(y*z + x*w),
        2*(x*z + y*w),     2*(y*z - x*w),     1 - 2*(x*x + y*y),
    ];
}

let worker;
let browserCPU = new URLSearchParams(location.search).get("backend") === "cpu";

function browserFrame(seed, region, galaxy) {
    worker ??= new Worker(new URL("./render-worker.js?v=5.2.0", import.meta.url), { type: "module" });
    return new Promise((resolve, reject) => {
        const finish = (callback, value) => {
            worker.removeEventListener("message", receive);
            worker.removeEventListener("error", fail);
            callback(value);
        };
        const receive = ({ data }) => {
            if (data.type === "frame") finish(resolve, data);
            if (data.type === "error") finish(reject, Error(data.message));
        };
        const fail = event => finish(reject, Error(event.message || "Could not start the generator"));
        worker.addEventListener("message", receive);
        worker.addEventListener("error", fail);
        worker.postMessage({ seed, region, morphology: galaxy, width: sourceSide,
                             height: sourceSide, forceCPU: browserCPU });
    });
}

async function originalFrame(seed, region, galaxy) {
    if (!localCUDA) {
        const frame = await browserFrame(seed, region, galaxy);
        if (frame.backend === "cpu") browserCPU = true;
        const pixels = new ImageData(new Uint8ClampedArray(frame.pixels), frame.width, frame.height);
        const bitmap = await createImageBitmap(pixels, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        return { bitmap, backend: frame.backend, width: frame.width };
    }
    const query = new URLSearchParams({ seed, width: sourceSide, height: sourceSide });
    const response = await fetch(`/api/skybox-source/${galaxy}/${region}?${query}`);
    if (!response.ok || response.headers.get("X-Nebula-Seed") !== seed) {
        throw Error(`The CUDA API did not return a v5 frame (HTTP ${response.status})`);
    }
    const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    return { bitmap, backend: "CUDA", width: bitmap.width };
}

const crcTable = Uint32Array.from({ length: 256 }, (_, i) => {
    for (let b = 0; b < 8; b++) i = (i >>> 1) ^ (i & 1 ? 0xedb88320 : 0);
    return i;
});

// PNGs are already compressed. ZIP stores them without a second compression pass.
async function makeZip(files) {
    const parts = [], directory = [];
    let offset = 0, directorySize = 0;
    for (const [name, blob] of files) {
        const filename = new TextEncoder().encode(name);
        let crc = 0xffffffff;
        for (const b of new Uint8Array(await blob.arrayBuffer())) crc = (crc >>> 8) ^ crcTable[(crc ^ b) & 255];
        const local = new DataView(new ArrayBuffer(30));
        const central = new DataView(new ArrayBuffer(46));
        local.setUint32(0, 0x04034b50, true);
        central.setUint32(0, 0x02014b50, true);
        central.setUint16(4, 20, true);
        central.setUint32(42, offset, true);
        for (const [header, base] of [[local, 4], [central, 6]]) {
            header.setUint16(base, 20, true);
            header.setUint16(base + 8, 33, true);
            header.setUint32(base + 10, crc ^ 0xffffffff, true);
            header.setUint32(base + 14, blob.size, true);
            header.setUint32(base + 18, blob.size, true);
            header.setUint16(base + 22, filename.length, true);
        }
        parts.push(local.buffer, filename, blob);
        directory.push(central.buffer, filename);
        offset += local.byteLength + filename.length + blob.size;
        directorySize += central.byteLength + filename.length;
    }
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true);
    end.setUint16(8, files.length, true);
    end.setUint16(10, files.length, true);
    end.setUint32(12, directorySize, true);
    end.setUint32(16, offset, true);
    return new Blob([...parts, ...directory, end.buffer], { type: "application/zip" });
}

function start() {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance", failIfMajorPerformanceCaveat: true });
    if (!gl) throw Error("Hardware-accelerated WebGL 2 is unavailable");
    if (gl.getParameter(gl.MAX_TEXTURE_SIZE) < 2 * sourceSide) {
        throw Error(`GPU does not support ${sourceSide} × ${2 * sourceSide} skybox layer textures`);
    }
    const program = makeProgram(gl);
    gl.useProgram(program);
    gl.disable(gl.DITHER);
    const uniforms = Object.fromEntries([
        "size", "face", "camera", "zoom", "regionA", "regionB", "regionC", "regionD", "blendPhase",
        "skyRotation", "morphology",
    ].map(name => [name, gl.getUniformLocation(program, name)]));
    ["regionA", "regionB", "regionC", "regionD"].forEach((name, index) => gl.uniform1i(uniforms[name], index));

    const url = new URL(location.href);
    const requested = url.searchParams.get("seed") ?? "";
    const initialSeed = /^[a-f\d]{40}$/i.test(requested) ? requested.toLowerCase() : randomSeed();
    const canExport = gl.getParameter(gl.MAX_TEXTURE_SIZE) >= side;
    const viewportLimit = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    const renderbufferLimit = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
    let yaw = 0, pitch = 0, zoom = 0.58, pointer, scheduled = false, exporting = false;
    let seed, sourceDescription = "";
    let galaxy = galaxies.includes(url.searchParams.get("galaxy")) ? url.searchParams.get("galaxy") : galaxies[0];
    galaxySelect.value = galaxy;
    let textures = [];
    const ready = () => {
        status.textContent = `v5 · ${sourceDescription} · seed ${seed}`;
        if (!canExport) status.textContent += " · GPU does not support 4096² textures";
    };

    function upload(frame, index, texture) {
        gl.activeTexture(gl.TEXTURE0 + index);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, frame);
        gl.generateMipmap(gl.TEXTURE_2D);
    }

    async function generate(nextSeed, nextGalaxy) {
        randomButton.disabled = exportButton.disabled = galaxySelect.disabled = true;
        const nextTextures = [];
        const sourceSizes = new Set();
        try {
            for (let i = 0; i < regionCount; i++) {
                status.textContent = `Generator v5 · region ${i + 1}/${regionCount}…`;
                const frame = await originalFrame(nextSeed, i, nextGalaxy);
                try {
                    sourceSizes.add(`${frame.backend} ${frame.width}²`);
                    const texture = gl.createTexture();
                    nextTextures.push(texture);
                    upload(frame.bitmap, i, texture);
                    const error = gl.getError();
                    if (error !== gl.NO_ERROR) throw Error(`Could not upload the panorama to the GPU: ${error}`);
                } finally {
                    frame.bitmap.close();
                    bindRegions(textures);
                }
            }
            textures.forEach(texture => gl.deleteTexture(texture));
            textures = nextTextures;
            bindRegions(textures);
            seed = nextSeed;
            sourceDescription = [...sourceSizes].join(" / ");
            galaxy = nextGalaxy;
            gl.uniform1i(uniforms.morphology, galaxies.indexOf(galaxy));
            gl.uniform1f(uniforms.blendPhase, parseInt(seed.slice(-6), 16) / 0xffffff * 6.2831853);
            gl.uniformMatrix3fv(uniforms.skyRotation, false, skyRotation(seed));
            url.searchParams.set("seed", seed);
            url.searchParams.set("galaxy", galaxy);
            history.replaceState(null, "", url);
            ready();
            requestPreview();
        } catch (error) {
            nextTextures.forEach(texture => gl.deleteTexture(texture));
            status.textContent = error.message;
        } finally {
            if (!gl.isContextLost()) {
                randomButton.disabled = galaxySelect.disabled = false;
                exportButton.disabled = !seed || !canExport;
                galaxySelect.value = galaxy;
            }
        }
    }

    function bindRegions(regions) {
        for (let i = 0; i < regionCount; i++) {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, regions[i] ?? null);
        }
    }

    function draw(face, width, height) {
        gl.viewport(0, 0, width, height);
        gl.uniform1i(uniforms.face, face);
        gl.uniform2f(uniforms.size, width, height);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    function preview() {
        scheduled = false;
        if (!seed) return;
        const dpr = Math.min(devicePixelRatio, Math.min(viewportLimit[0], renderbufferLimit) / innerWidth,
                             Math.min(viewportLimit[1], renderbufferLimit) / innerHeight);
        const width = Math.max(1, Math.round(innerWidth * dpr));
        const height = Math.max(1, Math.round(innerHeight * dpr));
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
        const x = Math.sin(yaw), z = Math.cos(yaw), s = Math.sin(pitch), c = Math.cos(pitch);
        gl.uniformMatrix3fv(uniforms.camera, false, [z,0,-x, -x*s,c,-z*s, x*c,s,z*c]);
        gl.uniform1f(uniforms.zoom, zoom);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        draw(-1, width, height);
    }

    function requestPreview() {
        if (!scheduled) {
            scheduled = true;
            requestAnimationFrame(preview);
        }
    }

    async function exportFaces() {
        const target = gl.createFramebuffer();
        const texture = gl.createTexture();
        try {
            gl.activeTexture(gl.TEXTURE0 + regionCount);
            gl.bindTexture(gl.TEXTURE_2D, texture);
            gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, side, side);
            gl.bindFramebuffer(gl.FRAMEBUFFER, target);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
            if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
                throw Error("GPU could not allocate a 4096 × 4096 buffer");
            }
            const bitmap = document.createElement("canvas");
            bitmap.width = bitmap.height = side;
            const ctx = bitmap.getContext("2d", { alpha: false });
            if (!ctx) throw Error("Could not allocate a canvas for PNG export");
            const rgba = ctx.createImageData(side, side);
            const files = [];
            for (let i = 0; i < faces.length; i++) {
                status.textContent = `Face ${i + 1}/6 · ${faces[i]} · 4096 × 4096`;
                await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
                gl.bindFramebuffer(gl.FRAMEBUFFER, target);
                draw(i, side, side);
                gl.readPixels(0, 0, side, side, gl.RGBA, gl.UNSIGNED_BYTE, rgba.data);
                const error = gl.getError();
                if (error !== gl.NO_ERROR) throw Error(`GPU readback failed: ${error}`);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                ctx.putImageData(rgba, 0, 0);
                const png = await new Promise(resolve => bitmap.toBlob(resolve, "image/png"));
                if (!png) throw Error(`Could not save ${faces[i]}.png`);
                files.push([`${faces[i]}.png`, png]);
            }
            bitmap.width = bitmap.height = 1;
            status.textContent = "Packing six PNGs…";
            const zip = await makeZip(files);
            const download = document.createElement("a");
            download.href = URL.createObjectURL(zip);
            download.download = `nebula-skybox-${galaxy}-${seed}.zip`;
            download.click();
            setTimeout(() => URL.revokeObjectURL(download.href), 60_000);
        } finally {
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.deleteFramebuffer(target);
            gl.deleteTexture(texture);
        }
    }

    canvas.addEventListener("pointerdown", event => {
        if (pointer !== undefined || event.button !== 0) return;
        pointer = event.pointerId;
        canvas.setPointerCapture(pointer);
    });
    canvas.addEventListener("lostpointercapture", () => { pointer = undefined; });
    canvas.addEventListener("pointermove", event => {
        if (event.pointerId !== pointer) return;
        yaw -= event.movementX * 0.004;
        pitch = Math.min(Math.PI/2, Math.max(-Math.PI/2, pitch + event.movementY*0.004));
        requestPreview();
    });
    canvas.addEventListener("wheel", event => {
        event.preventDefault();
        zoom = Math.min(1.5, Math.max(0.25, zoom * Math.exp(event.deltaY*0.001)));
        requestPreview();
    }, { passive: false });
    window.addEventListener("resize", requestPreview);
    canvas.addEventListener("webglcontextlost", () => {
        randomButton.disabled = exportButton.disabled = galaxySelect.disabled = true;
        status.textContent = "GPU context lost. Please reload the page.";
    });
    randomButton.addEventListener("click", () => generate(randomSeed(), galaxy));
    galaxySelect.addEventListener("change", () => generate(seed ?? initialSeed, galaxySelect.value));
    exportButton.addEventListener("click", async () => {
        if (exporting) return;
        exporting = randomButton.disabled = exportButton.disabled = galaxySelect.disabled = true;
        try {
            await exportFaces();
            if (!gl.isContextLost()) ready();
        } catch (error) {
            status.textContent = error.message;
        } finally {
            exporting = false;
            if (!gl.isContextLost()) randomButton.disabled = exportButton.disabled = galaxySelect.disabled = false;
        }
    });
    generate(initialSeed, galaxy);
}

try {
    start();
} catch (error) {
    status.textContent = error.message;
    console.error(error);
}
