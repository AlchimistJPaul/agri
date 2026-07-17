import rasterio
import numpy as np

input_path = "orthophoto_final1.tif"
output_path = "orthophoto_transparent.tif"

with rasterio.open(input_path) as src:
    rgb = src.read()
    profile = src.profile

    # Créer canal alpha
    alpha = np.where(
        (rgb[0] == 0) & (rgb[1] == 0) & (rgb[2] == 0),
        0,        # transparent
        255       # opaque
    ).astype(np.uint8)

    profile.update(count=4)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(rgb[0], 1)
        dst.write(rgb[1], 2)
        dst.write(rgb[2], 3)
        dst.write(alpha, 4)

print("Orthophoto avec transparence créée")