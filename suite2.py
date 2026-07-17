import rasterio
import numpy as np

# Chemin vers l'image multispectrale (7 bandes)
orthophoto_path = "C:/Users/paul/Downloads/tiff_bandes_utiles.tif"

# Dictionnaire pour nommer les bandes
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
    # Lire les bandes importantes
    Red = src.read(3).astype('float32')
    NIR = src.read(6).astype('float32')
    RedEdge = src.read(4).astype('float32')

    # Calcul NDVI : (NIR - Red) / (NIR + Red)
    ndvi = (NIR - Red) / (NIR + Red + 1e-6)  # 1e-6 pour éviter division par zéro

    # Calcul NDRE : (NIR - RedEdge) / (NIR + RedEdge)
    ndre = (NIR - RedEdge) / (NIR + RedEdge + 1e-6)

    # Afficher quelques statistiques
    print("📊 NDVI")
    print(f"  Min : {np.min(ndvi):.3f}")
    print(f"  Max : {np.max(ndvi):.3f}")
    print(f"  Moy : {np.mean(ndvi):.3f}")
    print(f"  Std : {np.std(ndvi):.3f}")
    print("-" * 40)

    print("📊 NDRE")
    print(f"  Min : {np.min(ndre):.3f}")
    print(f"  Max : {np.max(ndre):.3f}")
    print(f"  Moy : {np.mean(ndre):.3f}")
    print(f"  Std : {np.std(ndre):.3f}")
    print("-" * 40)

    # Optionnel : sauvegarder NDVI et NDRE en GeoTIFF
    meta = src.meta
    meta.update(count=1, dtype='float32')

    with rasterio.open("NDVI.tif", "w", **meta) as dst:
        dst.write(ndvi, 1)

    with rasterio.open("NDRE.tif", "w", **meta) as dst:
        dst.write(ndre, 1)

print("✅ NDVI et NDRE calculés et sauvegardés")
