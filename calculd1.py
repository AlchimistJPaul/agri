import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd

# =========================================
# 1. LECTURE DES BANDES
# =========================================
def read_band(image_path, band_index):
    with rasterio.open(image_path) as src:
        band = src.read(band_index).astype('float32')
    return band


# =========================================
# 2. CALCUL NDVI
# =========================================
def calculate_ndvi(nir, red):
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = (nir - red) / (nir + red)
        ndvi[np.isnan(ndvi)] = -9999
        ndvi[np.isinf(ndvi)] = -9999
    return ndvi


# =========================================
# 3. ESTIMATION DU NIVEAU D'AZOTE
# =========================================
def nitrogen_from_ndvi(ndvi):
    """
    0 : Carence sévère
    1 : Carence modérée
    2 : Azote suffisant
    3 : Azote élevé
    """
    nitrogen = np.zeros_like(ndvi, dtype=np.uint8)
    valid = ndvi != -9999

    nitrogen[valid & (ndvi < 0.2)] = 0
    nitrogen[valid & (ndvi >= 0.2) & (ndvi < 0.4)] = 1
    nitrogen[valid & (ndvi >= 0.4) & (ndvi < 0.6)] = 2
    nitrogen[valid & (ndvi >= 0.6)] = 3

    return nitrogen


# =========================================
# 4. STATISTIQUES AZOTE
# =========================================
def nitrogen_statistics(nitrogen_map):
    labels = {
        0: "Carence sévère",
        1: "Carence modérée",
        2: "Azote suffisant",
        3: "Azote élevé"
    }

    total = nitrogen_map.size
    stats = []

    for k, label in labels.items():
        count = np.sum(nitrogen_map == k)
        stats.append({
            "Classe": label,
            "Pixels": int(count),
            "Pourcentage (%)": round((count / total) * 100, 2)
        })

    return pd.DataFrame(stats)


# =========================================
# 5. AFFICHAGE CARTE AZOTE
# =========================================
def plot_nitrogen_map(nitrogen_map):
    cmap = ListedColormap([
        'red',     # Carence sévère
        'orange',  # Carence modérée
        'yellow',  # Suffisant
        'green'    # Élevé
    ])

    plt.figure(figsize=(8, 6))
    plt.imshow(nitrogen_map, cmap=cmap)
    plt.title("Carte du niveau d'azote estimé (à partir du NDVI)", fontsize=14)
    plt.colorbar(
        ticks=[0, 1, 2, 3],
        label="0:Carence sévère | 1:Carence | 2:Suffisant | 3:Élevé"
    )
    plt.axis('off')
    plt.show()


# =========================================
# 6. PROGRAMME PRINCIPAL
# =========================================
if __name__ == "__main__":

    # 🔹 CHEMIN DE L'IMAGE
    image_path = "C:/Users/paul/Downloads/tiff.tif"

    # 🔹 BANDES (À ADAPTER SELON TON CAPTEUR)
    RED_BAND = 3
    NIR_BAND = 4

    print("Lecture des bandes...")
    red = read_band(image_path, RED_BAND)
    nir = read_band(image_path, NIR_BAND)

    print("Calcul du NDVI...")
    ndvi = calculate_ndvi(nir, red)

    print("Estimation du niveau d'azote...")
    nitrogen_map = nitrogen_from_ndvi(ndvi)

    print("Affichage de la carte d'azote...")
    plot_nitrogen_map(nitrogen_map)

    print("Calcul des statistiques...")
    stats_df = nitrogen_statistics(nitrogen_map)
    print(stats_df)

    # Sauvegarde
    stats_df.to_csv("statut_azote_ndvi.csv", index=False, encoding="utf-8-sig")
    print("✓ Fichier sauvegardé : statut_azote_ndvi.csv")
