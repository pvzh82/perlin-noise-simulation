import os, time
import numpy as np
from analysis import fractal_perlin
import imageio


hmap = fractal_perlin(
    shape=(512, 512),
    base_res=(4, 4),
    octaves=8,
    persistence=0.6,
    lacunarity=2.0,
    seed=int(time.time()),
)

hmap_normalized = (hmap + 1.0) / 2.0
hmap_uint8 = (hmap_normalized * 255).astype(np.uint8)


output_path = "cubicum/assets/heightmaps/terrain.png"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
imageio.imwrite(output_path, hmap_uint8)

print(f"Heightmap saved in: {output_path}")
print(f"Perlin range: [{hmap.min():.3f}, {hmap.max():.3f}]")
