import rasterio
import numpy as np

orthophoto_path = "C:/Users/paul/Downloads/tiff.tif"

with rasterio.open(orthophoto_path) as src:
    print("📊 Statistiques par bande\n")

    for i in range(1, src.count + 1):
        band = src.read(i)

        print(f"Bande {i}")
        print(f"  ➤ Min  : {np.min(band)}")
        print(f"  ➤ Max  : {np.max(band)}")
        print(f"  ➤ Moy  : {np.mean(band):.2f}")
        print(f"  ➤ Std  : {np.std(band):.2f}")

        unique_vals = np.unique(band)
        print(f"  ➤ Valeurs uniques (échantillon) : {unique_vals[:5]}")
        print("-" * 40)

