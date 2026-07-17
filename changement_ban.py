import rasterio
import numpy as np

# Chemin vers ton orthophoto originale
input_path = "C:/Users/paul/Downloads/tiff.tif"

# Chemin pour la nouvelle image avec uniquement les bandes utiles
output_path = "C:/Users/paul/Downloads/tiff_bandes_utiles.tif"

# Noms des bandes utiles
band_names = {
    1: "Blue",
    2: "Green",
    3: "Red",
    4: "RedEdge1",
    5: "RedEdge2",
    6: "NIR1",
    7: "NIR2"
}

with rasterio.open(input_path) as src:
    # Lire uniquement les bandes 1 à 7
    bands_to_keep = [src.read(i) for i in range(1, 8)]

    # Copier les métadonnées
    meta = src.meta
    meta.update(count=len(bands_to_keep))  # maintenant 7 bandes

    # Écrire la nouvelle image
    with rasterio.open(output_path, 'w', **meta) as dst:
        for i, band in enumerate(bands_to_keep, start=1):
            dst.write(band, i)

print("✅ Nouvelle image créée avec uniquement les bandes utiles :", output_path)
