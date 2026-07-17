import rasterio
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------
# Fonction pour lire une bande
# -------------------------------
def read_band(file_path, band_index):
    """
    Lit une bande spécifique d'une image raster.

    Parameters:
    - file_path: chemin du fichier raster (ex: 'image.tif')
    - band_index: numéro de la bande à lire (1, 2, 3 ...)

    Returns:
    - numpy array de la bande
    """
    with rasterio.open(file_path) as src:
        band = src.read(band_index)
    return band.astype('float32')  # conversion en float pour calculs


# -------------------------------
# Fonctions pour les indices
# -------------------------------
def ndvi(nir, red):
    """
    NDVI = (NIR - RED) / (NIR + RED)
    """
    np.seterr(divide='ignore', invalid='ignore')  # ignore les divisions par zéro
    return (nir - red) / (nir + red)


def savi(nir, red, L=0.5):
    """
    SAVI = ((NIR - RED) / (NIR + RED + L)) * (1 + L)
    L = facteur de correction pour sol, typiquement 0.5
    """
    np.seterr(divide='ignore', invalid='ignore')
    return ((nir - red) / (nir + red + L)) * (1 + L)


def gndvi(nir, green):
    """
    GNDVI = (NIR - GREEN) / (NIR + GREEN)
    """
    np.seterr(divide='ignore', invalid='ignore')
    return (nir - green) / (nir + green)
def ndre(nir,red_edge):
    """ NDRE = (NIR - RED_EDGE) / (NIR + RED_EDGE)"""
    np.seterr(divide='ignore', invalid='ignore')
    return (nir - red_edge) / (nir + red_edge)
# -------------------------------
# Interprétation
# -------------------------------
def interpret_index(index_name, value):
    """
    Retourne l'interprétation d'un indice à partir de sa valeur moyenne
    """
    if index_name == 'NDVI' or index_name == 'SAVI' or index_name == 'GNDVI':
        if value < 0:
            return "Eau ou sol nu"
        elif 0 <= value < 0.2:
            return "Végétation très faible"
        elif 0.2 <= value < 0.5:
            return "Végétation moyenne"
        elif value >= 0.5:
            return "Végétation dense"
    elif index_name == 'NDRE':
        if value < 0:
            return "Stress sévère ou sol nu"
        elif 0 <= value < 0.2:
            return "Vigueur faible"
        elif 0.2 <= value < 0.5:
            return "Vigueur moyenne"
        elif value >= 0.5:
            return "Vigueur élevée"
    return "Valeur hors plage"


# -------------------------------
# Exemple d'utilisation
# -------------------------------
if __name__ == "__main__":
    # Chemin vers ton image multispectrale
    image_path = "C:/Users/paul/Downloads/tiff.tif"

    # Lecture des bandes (à adapter selon ton image)
    red_band = read_band(image_path, 3)  # ex: bande rouge
    green_band = read_band(image_path, 2)  # ex: bande verte
    nir_band = read_band(image_path, 4)  # ex: bande NIR
    red_edge_band = read_band(image_path, 6) # ex bande RED Edge

    # Calcul des indices
    ndvi_img = ndvi(nir_band, red_band)
    savi_img = savi(nir_band, red_band)
    gndvi_img = gndvi(nir_band, green_band)
    ndre_img = ndre(nir_band, red_edge_band)

    # Moyenne pour interprétation
    ndvi_mean = np.nanmean(ndvi_img)
    savi_mean = np.nanmean(savi_img)
    gndvi_mean = np.nanmean(gndvi_img)
    ndre_mean = np.nanmean(ndre_img)

    print("=== Interprétation des indices ===")
    print(f"NDVI moyen: {ndvi_mean:.2f} -> {interpret_index('NDVI', ndvi_mean)}")
    print(f"SAVI moyen: {savi_mean:.2f} -> {interpret_index('SAVI', savi_mean)}")
    print(f"GNDVI moyen: {gndvi_mean:.2f} -> {interpret_index('GNDVI', gndvi_mean)}")
    print(f"NDRE moyen: {ndre_mean:.2f} -> {interpret_index('NDRE', ndre_mean)}")


    # Affichage
    plt.figure(figsize=(20, 5))

    plt.subplot(1, 4, 1)
    plt.title('NDVI')
    plt.imshow(ndvi_img, cmap='RdYlGn')
    plt.colorbar()

    plt.subplot(1, 4, 2)
    plt.title('SAVI')
    plt.imshow(savi_img, cmap='RdYlGn')
    plt.colorbar()

    plt.subplot(1, 4, 3)
    plt.title('GNDVI')
    plt.imshow(gndvi_img, cmap='RdYlGn')
    plt.colorbar()

    plt.subplot(1, 4, 4)
    plt.title('NDRE')
    plt.imshow(ndre_img, cmap='RdYlGn')
    plt.colorbar()

    plt.show()
