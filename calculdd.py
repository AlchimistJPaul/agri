import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import warnings

warnings.filterwarnings('ignore')


# -------------------------------
# Lecture d'une bande
# -------------------------------
def read_band(file_path, band_index):
    """Lecture d'une bande spécifique d'une image raster"""
    with rasterio.open(file_path) as src:
        band = src.read(band_index)
    return band.astype('float32')


# -------------------------------
# Fonctions indices avec gestion des valeurs invalides
# -------------------------------
def ndvi(nir, red):
    """Normalized Difference Vegetation Index"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (nir - red) / (nir + red)
        mask = (nir + red) == 0
        result[mask] = -9999  # Valeur spéciale pour division par zéro
        result = np.where(np.isnan(result), -9999, result)
        result = np.where(np.isinf(result), -9999, result)
    return result


def savi(nir, red, L=0.5):
    """Soil Adjusted Vegetation Index"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = ((nir - red) / (nir + red + L)) * (1 + L)
        mask = (nir + red + L) == 0
        result[mask] = -9999
        result = np.where(np.isnan(result), -9999, result)
        result = np.where(np.isinf(result), -9999, result)
    return result


def gndvi(nir, green):
    """Green Normalized Difference Vegetation Index"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (nir - green) / (nir + green)
        mask = (nir + green) == 0
        result[mask] = -9999
        result = np.where(np.isnan(result), -9999, result)
        result = np.where(np.isinf(result), -9999, result)
    return result


def ndre(nir, red_edge):
    """Normalized Difference Red Edge Index"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (nir - red_edge) / (nir + red_edge)
        mask = (nir + red_edge) == 0
        result[mask] = -9999
        result = np.where(np.isnan(result), -9999, result)
        result = np.where(np.isinf(result), -9999, result)
    return result


# -------------------------------
# Interprétation pixel par pixel avec seuils spécifiques
# -------------------------------
def interpret_pixels(index_name, index_array):
    """
    Classification des indices de végétation selon des seuils standard

    Retourne une matrice avec des valeurs correspondant aux catégories :
    0 : Non-végétation / Eau / Sol nu / Invalide
    1 : Végétation faible / stressée
    2 : Végétation modérée
    3 : Végétation dense / saine
    """
    # Créer un tableau de même forme rempli de 0 (non-végétation)
    interp = np.zeros_like(index_array, dtype=np.uint8)

    # Créer un masque pour les valeurs valides (différent de -9999)
    valid_mask = index_array != -9999

    if index_name == 'NDVI':
        # Seuils NDVI standards
        # Catégorie 0: < 0 (sol nu/eau)
        mask0 = valid_mask & (index_array < 0)
        interp[mask0] = 0

        # Catégorie 1: 0 - 0.2 (végétation stressée)
        mask1 = valid_mask & (index_array >= 0) & (index_array < 0.2)
        interp[mask1] = 1

        # Catégorie 2: 0.2 - 0.5 (végétation modérée)
        mask2 = valid_mask & (index_array >= 0.2) & (index_array < 0.5)
        interp[mask2] = 2

        # Catégorie 3: >= 0.5 (végétation dense)
        mask3 = valid_mask & (index_array >= 0.5)
        interp[mask3] = 3

    elif index_name == 'SAVI':
        # Seuils SAVI (similaires à NDVI mais ajustés pour le sol)
        interp[valid_mask & (index_array < 0)] = 0
        interp[valid_mask & (index_array >= 0) & (index_array < 0.15)] = 1
        interp[valid_mask & (index_array >= 0.15) & (index_array < 0.4)] = 2
        interp[valid_mask & (index_array >= 0.4)] = 3

    elif index_name == 'GNDVI':
        # Seuils GNDVI (sensible à la chlorophylle)
        interp[valid_mask & (index_array < 0)] = 0
        interp[valid_mask & (index_array >= 0) & (index_array < 0.3)] = 1
        interp[valid_mask & (index_array >= 0.3) & (index_array < 0.6)] = 2
        interp[valid_mask & (index_array >= 0.6)] = 3

    elif index_name == 'NDRE':
        # Seuils NDRE (pour détection précoce du stress)
        interp[valid_mask & (index_array < 0)] = 0
        interp[valid_mask & (index_array >= 0) & (index_array < 0.1)] = 1
        interp[valid_mask & (index_array >= 0.1) & (index_array < 0.3)] = 2
        interp[valid_mask & (index_array >= 0.3)] = 3

    return interp


# -------------------------------
# Palettes de couleurs pour chaque indice
# -------------------------------
def get_colormap(index_name):
    """Retourne la palette de couleurs spécifique à chaque indice"""
    if index_name == 'NDVI':
        return ListedColormap(['blue', 'yellow', 'orange', 'green'])
    elif index_name == 'SAVI':
        return ListedColormap(['sienna', 'beige', 'yellowgreen', 'darkgreen'])
    elif index_name == 'GNDVI':
        return ListedColormap(['purple', 'pink', 'lightgreen', 'darkgreen'])
    elif index_name == 'NDRE':
        return ListedColormap(['brown', 'yellow', 'orange', 'lightgreen'])
    else:
        return ListedColormap(['gray', 'yellow', 'orange', 'green'])


def get_legend_labels(index_name):
    """Retourne les étiquettes de légende spécifiques à chaque indice"""
    if index_name == 'NDVI':
        return ['Eau/Sol nu', 'Végétation stressée', 'Végétation modérée', 'Végétation dense']
    elif index_name == 'SAVI':
        return ['Sol nu exposé', 'Peu de végétation', 'Végétation modérée', 'Végétation dense']
    elif index_name == 'GNDVI':
        return ['Non-végétation', 'Faible chlorophylle', 'Chlorophylle modérée', 'Forte chlorophylle']
    elif index_name == 'NDRE':
        return ['Non-végétation', 'Stress sévère', 'Léger stress', 'Végétation saine']
    else:
        return ['Catégorie 0', 'Catégorie 1', 'Catégorie 2', 'Catégorie 3']


# -------------------------------
# Fonction d'affichage simple et efficace
# -------------------------------
def plot_index_interpretation(interp_array, index_name, ax=None):
    """
    Affiche la carte d'interprétation d'un indice avec couleurs correctes
    """
    if ax is None:
        ax = plt.gca()

    # Obtenir la palette de couleurs et les labels
    cmap = get_colormap(index_name)
    labels = get_legend_labels(index_name)

    # Afficher l'image avec la palette de couleurs
    # Les valeurs vont de 0 à 3 (4 catégories)
    im = ax.imshow(interp_array, cmap=cmap, vmin=0, vmax=3)

    # Titre
    ax.set_title(f'{index_name} - Interprétation', fontsize=12, fontweight='bold')
    ax.axis('off')

    return im, labels


# -------------------------------
# Fonction pour afficher la légende
# -------------------------------
def create_legend(ax, labels, colors):
    """Crée une légende pour les catégories"""
    legend_elements = []
    for i, (label, color) in enumerate(zip(labels, colors)):
        legend_elements.append(Patch(facecolor=color, edgecolor='black', label=label))

    ax.legend(handles=legend_elements, loc='center',
              fontsize=8, frameon=True, framealpha=0.9)


# -------------------------------
# Fonction pour afficher les statistiques
# -------------------------------
def print_statistics(index_name, index_array):
    """Affiche les statistiques de l'indice"""
    print(f"\n{'=' * 50}")
    print(f"STATISTIQUES - {index_name}")
    print(f"{'=' * 50}")

    # Filtrer les valeurs valides (différentes de -9999)
    valid_values = index_array[index_array != -9999]
    total_pixels = index_array.size

    if len(valid_values) > 0:
        valid_pixels = len(valid_values)
        invalid_pixels = total_pixels - valid_pixels

        print(f"Pixels totaux: {total_pixels:,}")
        print(f"Pixels valides: {valid_pixels:,} ({valid_pixels / total_pixels * 100:.1f}%)")
        print(f"Pixels invalides: {invalid_pixels:,} ({invalid_pixels / total_pixels * 100:.1f}%)")
        print(f"Minimum: {valid_values.min():.3f}")
        print(f"Maximum: {valid_values.max():.3f}")
        print(f"Moyenne: {valid_values.mean():.3f}")
        print(f"Écart-type: {valid_values.std():.3f}")

        # Distribution des valeurs
        print("\nDistribution des valeurs:")
        if index_name == 'NDVI':
            bins = [-1, 0, 0.2, 0.5, 1]
            bin_labels = ['<0 (sol nu/eau)', '0-0.2 (stressée)', '0.2-0.5 (modérée)', '≥0.5 (dense)']
        elif index_name == 'SAVI':
            bins = [-1, 0, 0.15, 0.4, 1]
            bin_labels = ['<0 (sol nu)', '0-0.15 (faible)', '0.15-0.4 (modérée)', '≥0.4 (dense)']
        elif index_name == 'GNDVI':
            bins = [-1, 0, 0.3, 0.6, 1]
            bin_labels = ['<0 (non-végétation)', '0-0.3 (faible chlorophylle)', '0.3-0.6 (modérée)', '≥0.6 (forte)']
        elif index_name == 'NDRE':
            bins = [-1, 0, 0.1, 0.3, 1]
            bin_labels = ['<0 (non-végétation)', '0-0.1 (stress sévère)', '0.1-0.3 (léger stress)', '≥0.3 (saine)']

        hist, _ = np.histogram(valid_values, bins=bins)
        for i, (count, label) in enumerate(zip(hist, bin_labels)):
            percentage = (count / valid_pixels) * 100
            print(f"  {label}: {count:,} pixels ({percentage:.1f}%)")
    else:
        print("AUCUNE VALEUR VALIDE DANS L'IMAGE")
        print("Vérifiez les bandes d'entrée")


# -------------------------------
# Exemple d'utilisation principal
# -------------------------------
if __name__ == "__main__":
    # Chemin vers l'image (à adapter)
    image_path = "C:/Users/paul/Downloads/tiff.tif"

    try:
        print("=" * 60)
        print("ANALYSE DES INDICES DE VÉGÉTATION")
        print("=" * 60)

        # Lecture des bandes
        print("\n1. LECTURE DES BANDES...")
        print(f"Lecture du fichier: {image_path}")

        # Attention: les indices de bandes peuvent varier selon le capteur
        # Sentinel-2: B2=bleu, B3=vert, B4=rouge, B8=NIR, B5=Red Edge 1
        # Vérifiez votre image avec: rasterio.open(path).descriptions

        red_band = read_band(image_path, 3)  # Bande rouge (généralement bande 3)
        green_band = read_band(image_path, 2)  # Bande verte (généralement bande 2)
        nir_band = read_band(image_path, 4)  # Bande proche infrarouge (généralement bande 4)
        red_edge_band = read_band(image_path, 6)  # Bande red edge (généralement bande 6 ou 5)

        print(f"Dimensions de l'image: {red_band.shape}")

        # Calcul des indices
        print("\n2. CALCUL DES INDICES...")
        ndvi_img = ndvi(nir_band, red_band)
        savi_img = savi(nir_band, red_band, L=0.5)
        gndvi_img = gndvi(nir_band, green_band)
        ndre_img = ndre(nir_band, red_edge_band)

        # Afficher les statistiques brutes
        print_statistics('NDVI', ndvi_img)
        print_statistics('SAVI', savi_img)
        print_statistics('GNDVI', gndvi_img)
        print_statistics('NDRE', ndre_img)

        # Interprétation pixel par pixel
        print("\n3. INTERPRÉTATION DES INDICES...")
        ndvi_interp = interpret_pixels('NDVI', ndvi_img)
        savi_interp = interpret_pixels('SAVI', savi_img)
        gndvi_interp = interpret_pixels('GNDVI', gndvi_img)
        ndre_interp = interpret_pixels('NDRE', ndre_img)

        # Création de la figure avec sous-graphiques
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('ANALYSE DES INDICES DE VÉGÉTATION - INTERPRÉTATION VISUELLE',
                     fontsize=16, fontweight='bold', y=0.98)

        # Ligne 1: Indices bruts
        indices_data = [
            (ndvi_img, 'NDVI Brut', 'RdYlGn'),
            (savi_img, 'SAVI Brut', 'YlOrBr'),
            (gndvi_img, 'GNDVI Brut', 'viridis'),
            (ndre_img, 'NDRE Brut', 'summer')
        ]

        for idx, (data, title, cmap_name) in enumerate(indices_data):
            ax = axes[0, idx]
            # Masquer les valeurs invalides pour l'affichage
            data_display = np.where(data == -9999, np.nan, data)
            im = ax.imshow(data_display, cmap=cmap_name, vmin=-1, vmax=1)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Ligne 2: Interprétations avec couleurs correctes
        interpretations = [
            (ndvi_interp, 'NDVI'),
            (savi_interp, 'SAVI'),
            (gndvi_interp, 'GNDVI'),
            (ndre_interp, 'NDRE')
        ]

        for idx, (interp, name) in enumerate(interpretations):
            ax = axes[1, idx]
            im, labels = plot_index_interpretation(interp, name, ax=ax)

            # Récupérer les couleurs pour la légende
            cmap = get_colormap(name)
            colors = [cmap(i) for i in range(4)]

            # Créer une légende séparée
            legend_elements = []
            for i, (label, color) in enumerate(zip(labels, colors)):
                legend_elements.append(Patch(facecolor=color, edgecolor='black',
                                             label=f'{i}: {label}'))

            ax.legend(handles=legend_elements, loc='lower center',
                      bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8)

        plt.tight_layout()

        # Affichage des statistiques d'interprétation
        print("\n4. STATISTIQUES D'INTERPRÉTATION:")
        print("-" * 40)

        for name, interp in [('NDVI', ndvi_interp), ('SAVI', savi_interp),
                             ('GNDVI', gndvi_interp), ('NDRE', ndre_interp)]:
            total_pixels = interp.size
            print(f"\n{name}:")
            for cat in range(4):
                count = np.sum(interp == cat)
                percentage = (count / total_pixels) * 100
                labels = get_legend_labels(name)
                print(f"  Catégorie {cat} ({labels[cat]}): {count:,} pixels ({percentage:.1f}%)")

        # Résumé final
        print("\n" + "=" * 60)
        print("RÉSUMÉ DE L'ANALYSE")
        print("=" * 60)
        print("NDVI  : Évaluation générale de la biomasse végétale")
        print("SAVI  : Indice ajusté pour les sols nus")
        print("GNDVI : Sensibilité à la chlorophylle (santé des plantes)")
        print("NDRE  : Détection précoce du stress (red edge)")
        print("\nLÉGENDE DES COULEURS:")
        print("Bleu/Marron/Pourpre : Non-végétation/Eau/Sol nu")
        print("Jaune/Beige/Rose   : Végétation faible/stressée")
        print("Orange/Vert clair  : Végétation modérée")
        print("Vert foncé        : Végétation dense/saine")

        plt.show()

    except FileNotFoundError:
        print(f"ERREUR: Fichier non trouvé à l'emplacement {image_path}")
        print("Veuillez vérifier le chemin d'accès.")
    except Exception as e:
        print(f"ERREUR lors du traitement: {str(e)}")
        print("\nConseils de dépannage:")
        print("1. Vérifiez que le chemin du fichier est correct")
        print("2. Vérifiez que le fichier TIFF est valide")
        print("3. Vérifiez les indices de bandes avec la commande suivante:")
        print("   import rasterio")
        print(f"   with rasterio.open('{image_path}') as src:")
        print("       print('Nombre de bandes:', src.count)")
        print("       for i in range(1, src.count + 1):")
        print("           print(f'Bande {i}:', src.descriptions[i-1])")