import rasterio
import numpy as np
import os

# -------------------------------
# PARAMÈTRES
# -------------------------------
orthophoto_path = "C:/Users/paul/Downloads/tiff_bandes_utiles.tif"
output_dir = "C:/Users/paul/Downloads/tiles_CNN"
tile_size = 256  # taille des tuiles (256x256 px)
overlap = 0      # chevauchement (0 = pas de chevauchement)

# Créer le dossier de sortie si nécessaire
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
    # Lire toutes les bandes utiles
    bands = [src.read(i).astype('float32') for i in range(1, src.count+1)]

    # Attribuer des variables pour indices
    Red = bands[2]       # bande 3
    NIR = bands[5]       # bande 6
    RedEdge = bands[3]   # bande 4

    # Calcul NDVI et NDRE
    ndvi = (NIR - Red) / (NIR + Red + 1e-6)
    ndre = (NIR - RedEdge) / (NIR + RedEdge + 1e-6)

    # Ajouter NDVI et NDRE comme nouvelles "bandes"
    bands.append(ndvi)
    bands.append(ndre)
    all_band_names = list(band_names.values()) + ["NDVI", "NDRE"]

    # Normaliser toutes les bandes entre 0 et 1
    bands_norm = []
    for b in bands:
        b_min, b_max = np.min(b), np.max(b)
        bands_norm.append((b - b_min) / (b_max - b_min + 1e-6))
    bands_norm = np.stack(bands_norm)  # shape = (nb_bandes, H, W)

# -------------------------------
# DÉCOUPER EN TUILES
# -------------------------------
H, W = bands_norm.shape[1], bands_norm.shape[2]
tile_id = 0

for i in range(0, H - tile_size + 1, tile_size - overlap):
    for j in range(0, W - tile_size + 1, tile_size - overlap):
        tile = bands_norm[:, i:i+tile_size, j:j+tile_size]

        # Sauvegarder chaque tuile en npz (facile pour CNN)
        tile_path = os.path.join(output_dir, f"tile_{tile_id:05d}.npz")
        np.savez_compressed(tile_path, tile=tile, band_names=all_band_names)
        tile_id += 1

print(f"✅ Découpage terminé : {tile_id} tuiles créées dans {output_dir}")
