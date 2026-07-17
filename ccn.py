import os
import rasterio
from rasterio.windows import Window
import numpy as np
from tqdm import tqdm

# =======================
# PARAMÈTRES
# =======================
ORTHO_PATH = r"C:/Users/paul/Downloads/ok11.tif"     # orthophoto d'entrée
OUT_DIR = r"tiles_cnn"             # dossier de sortie
TILE_SIZE = 256                    # taille des tuiles en pixels (128, 256, 512)
OVERLAP = 0                        # overlap en pixels (0 si pas besoin)
SAVE_AS_NPY = False                # True = .npy | False = .tif
# =======================

os.makedirs(OUT_DIR, exist_ok=True)

with rasterio.open(ORTHO_PATH) as src:
    width = src.width
    height = src.height
    count = src.count
    crs = src.crs
    nodata = src.nodata

    step = TILE_SIZE - OVERLAP
    tile_id = 0

    for y in tqdm(range(0, height - TILE_SIZE + 1, step), desc="Découpe lignes"):
        for x in range(0, width - TILE_SIZE + 1, step):

            window = Window(x, y, TILE_SIZE, TILE_SIZE)
            data = src.read(window=window)  # shape = (bands, H, W)

            # ignorer tuiles vides
            if nodata is not None:
                valid = np.any(data != nodata)
                if not valid:
                    continue

            if SAVE_AS_NPY:
                out_path = os.path.join(OUT_DIR, f"tile_{tile_id:06d}.npy")
                np.save(out_path, data.astype(np.float32))

            else:
                out_path = os.path.join(OUT_DIR, f"tile_{tile_id:06d}.tif")
                transform = src.window_transform(window)

                meta = {
                    "driver": "GTiff",
                    "height": TILE_SIZE,
                    "width": TILE_SIZE,
                    "count": count,
                    "dtype": data.dtype,
                    "crs": crs,
                    "transform": transform
                }

                with rasterio.open(out_path, "w", **meta) as dst:
                    dst.write(data)

            tile_id += 1

print(f"✅ Découpage terminé : {tile_id} tuiles créées dans '{OUT_DIR}'")
