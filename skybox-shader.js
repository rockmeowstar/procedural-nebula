export const vertex = `#version 300 es
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

export const fragment = `#version 300 es
precision highp float;
uniform vec2 size;
uniform int face;
uniform mat3 camera;
uniform mat3 skyRotation;
uniform float zoom;
uniform sampler2D regionA, regionB, regionC, regionD;
uniform float blendPhase;
uniform int morphology;
out vec4 pixel;

vec3 ray(vec2 st) {
    // Export rows are written top-first; all faces use OpenGL cube directions.
    if (face == 0) return vec3(1.0,-st.y,-st.x);
    if (face == 1) return vec3(-1.0,-st.y,st.x);
    if (face == 2) return vec3(st.x,1.0,st.y);
    if (face == 3) return vec3(st.x,-1.0,-st.y);
    if (face == 4) return vec3(st.x,-st.y,1.0);
    return vec3(-st.x,-st.y,-1.0);
}

const vec3 galacticNorth = vec3(-0.259, 0.966, 0.0);
const vec3 galacticCenter = vec3(0.268, 0.072, 0.961);

vec3 readLayer(sampler2D tex, vec2 uv) {
    return (face < 0 ? texture(tex, uv) : textureLod(tex, uv, 0.0)).rgb;
}

vec3 readStars(sampler2D tex, vec2 uv) {
    // Keep a filtered preview, but preserve the peak of a point source when
    // projecting full-resolution texels onto a cube face.
    if (face < 0) return texture(tex, uv, -0.65).rgb;
    vec2 dimensions = vec2(textureSize(tex, 0));
    vec2 pixel = uv * dimensions - 0.5;
    vec2 fraction = fract(pixel);
    vec2 sharp = mix(fraction, fraction*fraction*(3.0-2.0*fraction), 0.73);
    return textureLod(tex, (floor(pixel) + sharp + 0.5) / dimensions, 0.0).rgb;
}

vec3 sampleRegion(sampler2D tex, vec3 d, vec3 axis, float alignment, vec4 structure) {
    vec3 right = normalize(cross(galacticNorth, axis));
    vec3 up = cross(axis, right);
    vec2 uv = 0.5 + 0.5 * vec2(dot(d, right), -dot(d, up)) / (1.0 + max(0.0, alignment));
    uv.y *= 0.5;
    vec3 fog = readLayer(tex, uv);
    vec3 stars = max(vec3(0.0), readStars(tex, uv + vec2(0.0,0.5)) - 8.0/255.0);
    float luminance = dot(fog,vec3(0.2126,0.7152,0.0722));
    vec3 neutral = luminance * mix(vec3(0.91,0.97,1.12), vec3(1.10,1.02,0.90), structure.y);
    vec3 clouds = mix(neutral, fog, 0.35 + 0.25*structure.x);
    vec3 gray = vec3(dot(clouds,vec3(0.2126,0.7152,0.0722)));
    clouds = clamp(gray + 2.0 * (clouds - gray), 0.0, 1.0);
    clouds *= ((morphology == 0 ? 0.041 : 0.025) + 0.68*structure.x) * (0.65 + 0.55*luminance);
    vec3 glow = structure.w * vec3(1.0,0.87,0.72);
    vec3 rgb = vec3(0.012,0.016,0.024) + glow + clouds + stars * (0.83 + 0.17*structure.z);
    return rgb * rgb;
}

vec4 galaxyStructure(vec3 d, vec3 warp) {
    float center = exp(4.2 * (dot(d, galacticCenter) - 1.0));
    float latitude = dot(d, galacticNorth);
    if (morphology == 1) {
        float lens = exp(-0.5*pow(latitude / 0.14, 2.0));
        return vec4(0.21*lens+0.08*center, 0.82, 0.56*lens+0.44*center, 0.025*lens+0.08*center);
    }
    if (morphology == 2) {
        float spheroid = exp(-2.3*(1.0-dot(d,galacticCenter))-1.5*latitude*latitude);
        return vec4(0.10*spheroid, 1.0, spheroid, 0.13*pow(spheroid,1.4));
    }
    if (morphology == 3) {
        vec3 p = normalize(d + 0.38*warp);
        float knotA = exp(5.0*(dot(p,vec3(0.22,0.36,0.906))-1.0));
        float knotB = exp(8.0*(dot(p,vec3(-0.819,-0.28,0.50))-1.0));
        float knotC = exp(6.0*(dot(p,vec3(0.718,-0.54,-0.44))-1.0));
        float knots = clamp(0.55*knotA+0.42*knotB+0.60*knotC,0.0,1.0);
        return vec4(knots, 0.48*knotA+0.25*knotB, knots, 0.007*knots);
    }
    latitude += 0.073*dot(warp,galacticNorth);
    float width = 0.092 + 0.075*center + 0.090*dot(warp,galacticNorth);
    float thin = exp(-0.5*pow(latitude/width, 2.0));
    float thick = exp(-0.5*pow(latitude/(width*2.72), 2.0));
    float glow = (0.39+0.61*center) * (0.72*thin+0.28*thick);
    return vec4(glow, center, thin, 0.0);
}

vec4 projectNebula(vec3 d) {
    // The tetrahedral layout avoids privileging an equator or a cube edge.
    const vec3 a = vec3(0.0, 0.0, 1.0);
    const vec3 b = vec3(0.0, 0.94280904, -0.33333333);
    const vec3 c = vec3(-0.81649658, -0.47140452, -0.33333333);
    const vec3 e = vec3(0.81649658, -0.47140452, -0.33333333);
    vec4 alignment = vec4(dot(d,a), dot(d,b), dot(d,c), dot(d,e));
    // Warp only the blend weights. Star positions and cloud shapes stay in the v5 frames.
    vec3 warp = 0.14 * sin(mat3(2.,-4.,3., 4.,3.,-5., -3.,3.,4.) * d + blendPhase)
              + 0.045 * sin(11.0 * d.yzx - 8.0 * d.zxy + 2.0 * blendPhase);
    vec4 score = alignment + vec4(dot(warp,a), dot(warp,b), dot(warp,c), dot(warp,e));
    float best = max(max(score.x, score.y), max(score.z, score.w));
    vec4 weights = smoothstep(vec4(-0.56), vec4(0.0), score - best)
                 * smoothstep(vec4(0.03), vec4(0.27), alignment);
    weights /= dot(weights, vec4(1.0));
    vec4 structure = galaxyStructure(d, warp);
    vec3 rgb = weights.x * sampleRegion(regionA,d,a,alignment.x,structure)
             + weights.y * sampleRegion(regionB,d,b,alignment.y,structure)
             + weights.z * sampleRegion(regionC,d,c,alignment.z,structure)
             + weights.w * sampleRegion(regionD,d,e,alignment.w,structure);
    return vec4(sqrt(rgb),1.0);
}

void main() {
    vec3 dir;
    if (face < 0) {
        vec2 st = (2.0 * gl_FragCoord.xy - size) / size.y;
        dir = camera * vec3(st * zoom, 1.0);
    } else {
        vec2 edge = (2.0 * floor(gl_FragCoord.xy) - (size - 1.0)) / (size - 1.0);
        dir = ray(edge);
        dir = mix(dir,vec3(0.0),equal(dir,vec3(0.0)));
    }
    pixel = projectNebula(skyRotation * normalize(dir));
}`;
