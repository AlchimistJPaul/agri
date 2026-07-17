import rasterio
import numpy as np
import os
import matplotlib.pyplot as plt

path = "orthophoto_finale2.tif"

print("\n==============================")
print("CONTROLE QUALITE ORTHOPHOTO")
print("==============================\n")

with rasterio.open(path) as src:

    print("----- INFORMATIONS GENERALES -----")
    print("Driver :", src.driver)
    print("CRS :", src.crs)
    print("EPSG :", src.crs.to_epsg())
    print("Bounds :", src.bounds)
    print("Width (px) :", src.width)
    print("Height (px) :", src.height)
    print("Resolution (m) :", src.res)
    print("Nombre de bandes :", src.count)
    print("Type de données :", src.dtypes)
    print("Compression :", src.compression)
    print("NoData :", src.nodata)
    print("\nTransform :")
    print(src.transform)

    # Vérification rotation
    print("\n----- VERIFICATION ROTATION -----")
    print("Rotation X (b) :", src.transform.b)
    print("Rotation Y (d) :", src.transform.d)

    if src.transform.b == 0 and src.transform.d == 0:
        print("✅ Pas de rotation (orthophoto correcte)")
    else:
        print("⚠️ Rotation detectee")

    # Dimensions réelles
    width_m = src.width * src.res[0]
    height_m = src.height * src.res[1]
    surface_ha = (width_m * height_m) / 10000

    print("\n----- DIMENSIONS REELLES -----")
    print("Largeur (m) :", round(width_m, 2))
    print("Hauteur (m) :", round(height_m, 2))
    print("Surface (ha) :", round(surface_ha, 2))

    # Coins géographiques
    print("\n----- COORDONNEES DES COINS -----")
    print("Coin sup gauche :", src.xy(0, 0))
    print("Coin inf droit :", src.xy(src.height-1, src.width-1))

    # Lecture des données
    data = src.read()

# Taille fichier
print("\n----- TAILLE FICHIER -----")
print("Taille (MB) :", round(os.path.getsize(path) / (1024*1024), 2))

# ===============================
# ANALYSE RADIOMETRIQUE
# ===============================

print("\n----- STATISTIQUES RADIOMETRIQUES -----")

for i in range(data.shape[0]):
    band = data[i]
    print(f"\nBande {i+1}")
    print(" Min :", band.min())
    print(" Max :", band.max())
    print(" Mean :", round(band.mean(), 2))
    print(" Std :", round(band.std(), 2))

# Vérification pixels noirs
black_pixels = np.sum(np.all(data == 0, axis=0))
total_pixels = data.shape[1] * data.shape[2]

print("\n----- PIXELS NOIRS -----")
print("Pixels noirs :", black_pixels)
print("Pourcentage :", round((black_pixels/total_pixels)*100, 2), "%")

# ===============================
# CORRELATION ENTRE BANDES
# ===============================

print("\n----- CORRELATION ENTRE BANDES -----")

r = data[0].flatten()
g = data[1].flatten()
b = data[2].flatten()

print("Corr(R,G) :", round(np.corrcoef(r, g)[0,1], 3))
print("Corr(R,B) :", round(np.corrcoef(r, b)[0,1], 3))
print("Corr(G,B) :", round(np.corrcoef(g, b)[0,1], 3))

# ===============================
# HISTOGRAMMES
# ===============================

print("\n----- GENERATION HISTOGRAMMES -----")

plt.figure()
plt.hist(r, bins=50)
plt.title("Histogramme Rouge")
plt.show()

plt.figure()
plt.hist(g, bins=50)
plt.title("Histogramme Vert")
plt.show()

plt.figure()
plt.hist(b, bins=50)
plt.title("Histogramme Bleu")
plt.show()

print("\n==============================")
print("FIN DU CONTROLE QUALITE")
print("==============================")