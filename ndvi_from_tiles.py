import os
import rasterio
import numpy as np
from tqdm import tqdm

# =========================
# PARAMÈTRES
# =========================
TILES_DIR = r"tiles_cnn"       # dossier contenant les tuiles EXISTANTES
OUT_DIR = r"tiles_cnn/tiles_ndvi"  # dossier de sortie NDVI

RED_BAND = 1                   # ⚠️ adapter si besoin
NIR_BAND = 4                   # ⚠️ adapter si besoin
# =========================

os.makedirs(OUT_DIR, exist_ok=True)

def compute_ndvi(red, nir):
    red = red.astype(np.float32)
    nir = nir.astype(np.float32)
    ndvi = (nir - red) / (nir + red)
    ndvi[(nir + red) == 0] = np.nan
    return ndvi

tiles = [f for f in os.listdir(TILES_DIR) if f.lower().endswith(".tif")]

for tile_name in tqdm(tiles, desc="Calcul NDVI"):
    tile_path = os.path.join(TILES_DIR, tile_name)

    with rasterio.open(tile_path) as src:
        red = src.read(RED_BAND)
        nir = src.read(NIR_BAND)

        ndvi = compute_ndvi(red, nir)

        meta = src.meta.copy()
        meta.update({
            "count": 1,
            "dtype": "float32",
            "nodata": -9999.0
        })

        out_path = os.path.join(OUT_DIR, tile_name.replace(".tif", "_ndvi.tif"))

        ndvi_out = np.where(np.isnan(ndvi), -9999.0, ndvi)

        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(ndvi_out, 1)

print(f"✅ NDVI calculé pour {len(tiles)} tuiles → dossier '{OUT_DIR}'")
