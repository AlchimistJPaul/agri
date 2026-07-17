import rasterio
import numpy as np

# Chemin vers ton orthophoto (avec uniquement les bandes utiles)
orthophoto_path = "C:/Users/paul/Downloads/tiff_bandes_utiles.tif"

# Dictionnaire pour attribuer des noms aux bandes
band_names = {
    1: "Blue",
    2: "Green",
    3: "Red",
    4: "RedEdge1",
    5: "RedEdge2",
    6: "NIR1",
    7: "NIR2"
}

with rasterio.open(orthophoto_path) as src:
    print("📊 Statistiques par bande avec noms attribués\n")

    for i in range(1, src.count + 1):
        band = src.read(i).astype('float32')  # conversion en float32 pour traitement
        name = band_names.get(i, f"Bande {i}")

        print(f"{name} (Bande {i})")
        print(f"  ➤ Min  : {np.min(band)}")
        print(f"  ➤ Max  : {np.max(band)}")
        print(f"  ➤ Moy  : {np.mean(band):.2f}")
        print(f"  ➤ Std  : {np.std(band):.2f}")

        unique_sample = np.unique(band)[:5]
        print(f"  ➤ Valeurs uniques (échantillon) : {unique_sample}")
        print("-" * 40)
