import rasterio
import numpy as np
import matplotlib.pyplot as plt

# ================================
# 1. Chemin vers l'orthophoto
# ================================
orthophoto_path = "C:/Users/paul/Downloads/tiff.tif"

# ================================
# 2. Lecture des informations générales
# ================================
with rasterio.open(orthophoto_path) as src:

    # Nombre total de bandes
    nb_bandes = src.count

    # Type de données de chaque bande (uint8, uint16, float32, etc.)
    types_bandes = src.dtypes

    # Système de coordonnées (EPSG)
    projection = src.crs

    # Dimensions de l'image
    largeur = src.width
    hauteur = src.height

# ================================
# 3. Affichage des descriptions des bandes
# ================================
with rasterio.open(orthophoto_path) as src:
    print("📑 Descriptions des bandes :")
    for i in range(1, src.count + 1):
        print(f"➡️ Bande {i} :", src.descriptions[i - 1])

# ================================
# 4. Affichage des informations générales
# ================================
print("\n📸 Informations sur l'orthophoto")
print(f"➡️ Nombre de bandes : {nb_bandes}")
print(f"➡️ Type des bandes : {types_bandes}")
print(f"➡️ Projection : {projection}")
print(f"➡️ Taille : {largeur} x {hauteur}")

# ================================
# 5. Visualisation d'une bande
# ================================
"""import rasterio
import matplotlib.pyplot as plt

# ================================
# Chemin vers l'orthophoto
# ================================
orthophoto_path = "C:/Users/paul/Downloads/tiff.tif"

# ================================
# Ouverture du raster
# ================================
with rasterio.open(orthophoto_path) as src:
    nb_bandes = src.count

    print(f"📸 Nombre total de bandes : {nb_bandes}")

    # Boucle sur toutes les bandes
    for i in range(1, nb_bandes + 1):
        band = src.read(i)

        plt.figure(figsize=(5, 6))
        plt.imshow(band, cmap="gray")
        plt.title(f"Bande {i}")
        plt.colorbar(label="Valeur radiométrique")
        plt.axis("off")
        plt.tight_layout()
        plt.show()"""
import rasterio
import numpy as np

orthophoto_path = "C:/Users/paul/Downloads/tiff.tif"

with rasterio.open(orthophoto_path) as src:
    red = src.read(3).astype(float)  # hypothèse : bande 3 = Red
    nb_bandes = src.count

    print("🔍 Test NDVI pour identifier le NIR\n")

    for i in range(1, nb_bandes + 1):
        nir_candidate = src.read(i).astype(float)

        ndvi = (nir_candidate - red) / (nir_candidate + red + 1e-6)

        mean_ndvi = np.nanmean(ndvi)

        print(f"Bande {i} → NDVI moyen = {mean_ndvi:.3f}")
with rasterio.open("C:/Users/paul/Downloads/tiff.tif") as src:
    nir = src.read(2).astype(float)
    red = src.read(3).astype(float)

ndvi = (nir - red) / (nir + red + 1e-6)
