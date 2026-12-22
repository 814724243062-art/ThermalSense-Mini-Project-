"""Create clearly-labelled synthetic thermal-like images for software demonstration only.
These are NOT real thermal-camera measurements and must not be used to validate performance.
"""
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path("dataset")
SIZE = 64
rng = np.random.default_rng(42)

def make_image(anomaly: bool):
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    base = 0.42 + 0.08 * np.sin(x / 9) + 0.05 * np.cos(y / 11)
    noise = rng.normal(0, 0.025, (SIZE, SIZE))
    img = base + noise
    if anomaly:
        cx, cy = rng.integers(12, 52, size=2)
        radius = rng.integers(5, 13)
        blob = np.exp(-((x-cx)**2 + (y-cy)**2) / (2 * radius**2))
        img += rng.choice([-1, 1]) * rng.uniform(0.25, 0.42) * blob
    img = np.clip(img, 0, 1)
    # Thermal-style colour palette for visualization; model learns the pixel patterns.
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(img * 2.0, 0, 1) * 255
    rgb[..., 1] = np.clip((img - 0.25) * 1.8, 0, 1) * 255
    rgb[..., 2] = np.clip((0.8 - img) * 1.7, 0, 1) * 255
    return Image.fromarray(rgb.astype(np.uint8))

for label, folder in [(0, OUT/"normal"), (1, OUT/"anomaly")]:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(200):
        make_image(bool(label)).save(folder / f"{'anomaly' if label else 'normal'}_{i:03d}.png")

print("Created 400 synthetic demo images in dataset/. These are not real thermal-camera data.")
