"""Shared skybox source generation for the CUDA API and browser worker."""
from hashlib import sha256

import numpy as np
from PIL import Image

from generate import DEFAULT_WALLPAPER_VERSION, wallpaper_layers


def skybox_source(seed, region, morphology, size, compute):
    source_seed = seed if region == 0 else sha256(f"skybox:{seed}:{region}".encode()).hexdigest()[:40]
    shift = (int(seed[:8], 16) / 2**32 - 0.5) * 0.055
    hues = (0.09, 0.11, 0.08, 0.13) if morphology in ("elliptical", "lenticular") else (0.10, 0.62, 0.06, 0.59)
    fog, stars = wallpaper_layers(source_seed, DEFAULT_WALLPAPER_VERSION, True, compute,
                                  uniform_palette=True, target_hue=(hues[region] + shift) % 1,
                                  size=size, star_diameter=0.39, star_density=1.6, detail_scale=0.5,
                                  skybox_region=region, morphology=morphology)
    cuda = compute is not None and compute.name == "cuda"
    xp = compute.cp if cuda else np
    image = Image.new("RGB", (size[0], 2 * size[1]))
    for y, layer in ((0, fog), (size[1], stars + 8)):
        pixels = xp.clip(layer, 0, 255).astype(xp.uint8)
        image.paste(Image.fromarray(pixels.get() if cuda else pixels), (0, y))
    return image
