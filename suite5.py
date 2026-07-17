import rasterio
import numpy as np
import os
import csv
from rasterio.transform import from_origin

# -------------------------------
# PARAMÈTRES
# -------------------------------
orthophoto_path = "C:/Users/paul/Downloads/tiff_bandes_utiles.tif"
output_dir = "C:/Users/paul/Downloads/tiles_CNN_TIFF"
csv_path = os.path.join(output_dir, "tiles_summary.csv")
tile_size = 256
overlap = 64  # chevauchement en px

os.makedirs(output_dir, exist_ok=True)

# Noms des bandes
band_names = {
    1: "Blue",
    2: "Green",
    3: "Red",
    4: "RedEdge1",
    5: "RedEdge2",
    6: "NIR1",
    7: "NIR2"
}

# -------------------------------
# LIRE L'ORTHOPHOTO ET CALCULER NDVI/NDRE
# -------------------------------
with rasterio.open(orthophoto_path) as src:
    bands = [src.read(i).astype('float32') for i in range(1, src.count+1)]
    Red = bands[2]
    NIR = bands[5]
    RedEdge = bands[3]

    ndvi = (NIR - Red) / (NIR + Red + 1e-6)
    ndre = (NIR - RedEdge) / (NIR + RedEdge + 1e-6)

    bands.append(ndvi)
    bands.append(ndre)
    all_band_names = list(band_names.values()) + ["NDVI", "NDRE"]

    # Normalisation
    bands_norm = []
    for b in bands:
        b_min, b_max = np.min(b), np.max(b)
        bands_norm.append((b - b_min) / (b_max - b_min + 1e-6))
    bands_norm = np.stack(bands_norm)  # shape = (nb_bandes, H, W)

    H, W = bands_norm.shape[1], bands_norm.shape[2]
    step = tile_size - overlap
    tile_id = 0

    # Préparer le CSV
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["tile_name", "min_x", "min_y", "max_x", "max_y", "mean_NDVI", "mean_NDRE"])

    for i in range(0, H, step):
        for j in range(0, W, step):
            i_end = min(i + tile_size, H)
            j_end = min(j + tile_size, W)
            i_start = max(i_end - tile_size, 0)
            j_start = max(j_end - tile_size, 0)

            tile = bands_norm[:, i_start:i_end, j_start:j_end]

            # Coordonnées géographiques
            x_min, y_max = src.xy(i_start, j_start)
            x_max, y_min = src.xy(i_end-1, j_end-1)

            # Moyenne NDVI et NDRE
            mean_ndvi = np.mean(tile[-2])
            mean_ndre = np.mean(tile[-1])

            # Nom du fichier TIFF
            tile_name = f"tile_{tile_id:05d}.tif"
            tile_path = os.path.join(output_dir, tile_name)

            # Métadonnées avec noms des bandes
            transform = from_origin(
                src.bounds.left + j_start * src.res[0],
                src.bounds.top - i_start * src.res[1],
                src.res[0],
                src.res[1]
            )
            meta = {
                'driver': 'GTiff',
                'height': tile.shape[1],
                'width': tile.shape[2],
                'count': tile.shape[0],
                'dtype': 'float32',
                'crs': src.crs,
                'transform': transform,
                'descriptions': tuple(all_band_names)  # noms des bandes
            }

            # Sauvegarder TIFF
            with rasterio.open(tile_path, 'w', **meta) as dst:
                for b in range(tile.shape[0]):
                    dst.write(tile[b], b+1)

            # Écrire résumé CSV
            csv_writer.writerow([tile_name, x_min, y_min, x_max, y_max, mean_ndvi, mean_ndre])
            tile_id += 1

csv_file.close()
print(f"✅ Découpage terminé : {tile_id} tuiles créées")
print(f"📄 CSV récapitulatif créé : {csv_path}")
