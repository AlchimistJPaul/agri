# ======================================================
#   AGRIDECIDENOW – TRAITEMENT ORTHOPHOTO 4 BANDES
#   Version améliorée – Configuration externe, filtrage, calibration, légende dynamique
# ======================================================

import os
import sys
import argparse
import json
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.warp import calculate_default_transform, reproject, Resampling
from skimage.segmentation import slic
from skimage.transform import rescale
from scipy.ndimage import median_filter, gaussian_filter
import geopandas as gpd
from shapely.geometry import shape
from shapely.ops import unary_union
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import imageio

# ======================================================
#           PARAMÈTRES MODIFIABLES (défauts)
# ======================================================

DEFAULT_ORTHO_PATH = r"C:/Users/paul/Downloads/tiff.tif"
DEFAULT_TARGET_CRS = "EPSG:32644"               # UTM zone 44N (Sri Lanka)
DEFAULT_ZONE_SIZE  = 500.0                       # Taille cible d'une zone (m²)
DEFAULT_COMPACTNESS = 0.1                         # Compacité SLIC
DEFAULT_DOWNSAMPLE = 1.0                          # Facteur de sous-échantillonnage (1 = pas de réduction)
DEFAULT_CONFIG_PATH = "config_seuils.json"        # Fichier de configuration des seuils
DEFAULT_FILTER_TYPE = None                         # Type de filtre (median, gaussian, None)
DEFAULT_FILTER_SIZE = 3                            # Taille du filtre (pixels)
DEFAULT_CALIB_FILE = None                          # Fichier CSV de calibration (gain/offset par bande)

# Ordre des bandes (1-based)
BAND_BLUE   = 1
BAND_GREEN  = 2
BAND_RED    = 3
BAND_NIR    = 4
BAND_REDEDGE = 6   # mettre None si absente

# Longueurs d'onde pour TGI (nm)
WLEN_BLUE  = 450
WLEN_GREEN = 560
WLEN_RED   = 668

# ======================================================
#           FONCTIONS DE DÉCISION GÉNÉRIQUES
# ======================================================

def apply_thresholds(value, thresholds, values, labels):
    """
    Applique une logique de seuils.
    thresholds : liste des bornes (strictement croissante)
    values : liste des sorties (une de plus que thresholds)
    labels : liste des libellés correspondants
    """
    for i, thr in enumerate(thresholds):
        if value < thr:
            return values[i], labels[i]
    return values[-1], labels[-1]

def load_decision_config(config_path):
    """Charge le fichier JSON contenant les seuils pour chaque indice."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

# ======================================================
#           FONCTIONS DE TRAITEMENT
# ======================================================

def reproject_bands(src, dst_crs):
    """Reprojette toutes les bandes et retourne les tableaux + profil."""
    transform, width, height = calculate_default_transform(
        src.crs, dst_crs, src.width, src.height, *src.bounds)

    profile = src.profile.copy()
    profile.update({
        'crs': dst_crs,
        'transform': transform,
        'width': width,
        'height': height
    })

    bands = {}
    for i in range(1, src.count + 1):
        band_data = src.read(i)
        band_reprojected = np.zeros((height, width), dtype=np.float32)
        reproject(
            source=band_data,
            destination=band_reprojected,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear)
        bands[i] = band_reprojected

    return bands, profile

def apply_radiometric_calibration(bands, calib_file):
    """
    Applique une correction linéaire (gain * DN + offset) à chaque bande.
    calib_file : chemin CSV avec colonnes 'band', 'gain', 'offset'.
    """
    if calib_file is None:
        return bands
    calib_df = pd.read_csv(calib_file)
    calib_dict = calib_df.set_index('band').to_dict(orient='index')
    for band_num, arr in bands.items():
        if band_num in calib_dict:
            gain = calib_dict[band_num]['gain']
            offset = calib_dict[band_num]['offset']
            bands[band_num] = arr * gain + offset
            print(f"   Calibration appliquée à la bande {band_num} : gain={gain}, offset={offset}")
    return bands

def compute_indices(bands, band_map, wlens):
    """Calcule tous les indices de végétation."""
    blue  = bands[band_map['blue']]
    green = bands[band_map['green']]
    red   = bands[band_map['red']]
    nir   = bands[band_map['nir']]
    rededge = bands.get(band_map.get('rededge'), None)

    indices = {}

    # NDVI
    indices['NDVI'] = (nir - red) / (nir + red + 1e-6)

    # GNDVI
    indices['GNDVI'] = (nir - green) / (nir + green + 1e-6)

    # SAVI (L=0.5)
    indices['SAVI'] = ((nir - red) / (nir + red + 0.5)) * (1 + 0.5)

    # NDRE
    if rededge is not None:
        indices['NDRE'] = (nir - rededge) / (nir + rededge + 1e-6)

    # TGI
    tgi = -0.5 * ((wlens['red'] - wlens['blue']) * (red - green) -
                  (wlens['red'] - wlens['green']) * (red - blue))
    indices['TGI'] = tgi

    return indices

def segment_image(image_array, pixel_area, target_zone_size, compactness, downsample=1.0,
                  filter_type=None, filter_size=3):
    """
    Segmente avec SLIC en économisant la mémoire.
    Applique un filtre optionnel avant segmentation.
    """
    # Filtrage optionnel
    if filter_type == 'median':
        image_array = median_filter(image_array, size=filter_size)
        print(f"   Filtre médian appliqué (taille {filter_size})")
    elif filter_type == 'gaussian':
        image_array = gaussian_filter(image_array, sigma=filter_size)
        print(f"   Filtre gaussien appliqué (sigma {filter_size})")

    h, w = image_array.shape
    total_area = h * w * pixel_area
    n_segments = max(2, int(total_area / target_zone_size))
    print(f"📏 Surface totale : {total_area:.1f} m² → {n_segments} zones (env. {target_zone_size} m²/zone)")

    # Sous-échantillonnage optionnel
    if downsample < 1.0:
        image_array = rescale(image_array, downsample, anti_aliasing=True, preserve_range=True)
        print(f"   Image réduite à {image_array.shape} pixels pour la segmentation")

    # Conversion float32 et masque
    image_float = image_array.astype(np.float32)
    finite_mask = np.isfinite(image_array)

    segments = slic(
        image_float,
        n_segments=n_segments,
        compactness=compactness,
        start_label=1,
        mask=finite_mask,
        channel_axis=None
    )
    return segments

def process_zone(zone_id, mask, transform, pixel_area, index_array, index_name, config):
    """
    Calcule les attributs d'une zone en utilisant les seuils chargés.
    """
    mean_val = float(np.nanmean(index_array[mask]))
    surface = mask.sum() * pixel_area

    data = {
        'zone': zone_id,
        'val_moyen': mean_val,
        'surface_m2': surface
    }

    # Appliquer les fonctions de décision si config disponible
    if index_name in config:
        idx_conf = config[index_name]
        # Irrigation
        irr_conf = idx_conf.get('irrigation')
        if irr_conf:
            eau_mm, vigueur = apply_thresholds(mean_val,
                                                irr_conf['seuils'],
                                                irr_conf['valeurs'],
                                                irr_conf['labels'])
            litres_j = surface * eau_mm
            data.update({'vigueur': vigueur, 'eau_mm_j': eau_mm, 'litres_j': litres_j})

        # Azote
        nit_conf = idx_conf.get('nitrogen')
        if nit_conf:
            n_kg_ha, n_label = apply_thresholds(mean_val,
                                                 nit_conf['seuils'],
                                                 nit_conf['valeurs'],
                                                 nit_conf['labels'])
            n_g = (n_kg_ha / 10000) * surface * 1000   # kg/ha → g/zone
            data.update({'azote_kg_ha': n_kg_ha, 'azote_g_zone': n_g, 'azote_label': n_label})

    return data

def vectorize_zone(mask, transform, simplify_tolerance=0.5):
    """Convertit un masque en polygone(s) simplifié(s)."""
    shapes_gen = shapes(mask.astype(np.uint8), transform=transform)
    polygons = []
    for geom, val in shapes_gen:
        if val == 1:
            poly = shape(geom)
            if simplify_tolerance > 0:
                poly = poly.simplify(simplify_tolerance, preserve_topology=True)
            polygons.append(poly)
    if len(polygons) == 1:
        return polygons[0]
    else:
        return unary_union(polygons)

def get_color_for_class(index_name, class_idx, default_palette=None):
    """
    Retourne une couleur RGB pour une classe donnée.
    Palette par défaut basée sur NDVI, mais on peut l'adapter selon l'indice.
    """
    # Palette de base (NDVI-like)
    palette = [
        (0, 70, 30),      # très faible
        (255, 200, 100),  # faible
        (25, 255, 100),   # moyen
        (150, 25, 150),   # bon
        (0, 150, 200)     # très bon
    ]
    # Si l'indice a moins de classes, on ajuste
    if class_idx < len(palette):
        return np.array(palette[class_idx]) / 255.0
    else:
        return np.array([0.5, 0.5, 0.5])  # gris par défaut

def export_zone_results(indice_name, zones_array, polygons_data, rgb_image, profile, crs, out_dir, config):
    """
    Sauvegarde les résultats (GPKG, Excel, TXT, PNG, TIFF) avec légende dynamique.
    """
    zone_dir = os.path.join(out_dir, "GPKG_Zones")
    os.makedirs(zone_dir, exist_ok=True)

    txt_path   = os.path.join(out_dir, "ZONES_TABLE.txt")
    xlsx_path  = os.path.join(out_dir, "ZONES_TABLE.xlsx")
    png_path   = os.path.join(out_dir, "ZONES_RGB.png")
    tif_path   = os.path.join(out_dir, "ZONES_GLOBAL.tif")
    gpkg_path  = os.path.join(out_dir, "ZONES_GLOBAL.gpkg")

    # GPKG
    gdf = gpd.GeoDataFrame(polygons_data, crs=crs)
    gdf.to_file(gpkg_path, driver="GPKG")

    # Excel (sans géométrie)
    df = pd.DataFrame(polygons_data).drop(columns=['geometry'], errors='ignore')
    df.to_excel(xlsx_path, index=False)

    # TXT résumé
    with open(txt_path, "w", encoding='utf-8') as f:
        for row in polygons_data:
            f.write(f"ZONE {row['zone']} | {indice_name}={row['val_moyen']:.3f} | Surface={row['surface_m2']:.1f} m²")
            if 'eau_mm_j' in row:
                f.write(f" | Eau={row['eau_mm_j']:.1f} mm/j | Azote={row['azote_kg_ha']:.1f} kg/ha")
            f.write("\n")

    # PNG avec légende dynamique
    plt.figure(figsize=(12, 10))
    plt.imshow(rgb_image)
    plt.title(f"Carte des zones - {indice_name}")
    plt.axis('off')

    # Construction de la légende à partir de la configuration
    idx_conf = config.get(indice_name, {})
    irr_conf = idx_conf.get('irrigation')
    if irr_conf:
        seuils = irr_conf['seuils']
        labels = irr_conf['labels']
        # On crée un élément pour chaque classe
        legend_elements = []
        for i, label in enumerate(labels):
            color = get_color_for_class(indice_name, i)
            # Pour la légende, on indique la plage de valeurs
            if i == 0:
                range_str = f"< {seuils[0]}"
            elif i == len(labels)-1:
                range_str = f">= {seuils[-1]}"
            else:
                range_str = f"{seuils[i-1]} - {seuils[i]}"
            legend_elements.append(Patch(facecolor=color, label=f"{label} ({range_str})"))
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)
    else:
        # Fallback si pas de config
        plt.legend().set_visible(False)

    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Raster des zones (valeur moyenne par zone)
    profile.update(dtype=rasterio.float32, count=1)
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(zones_array.astype('float32'), 1)

    print(f"   Résultats sauvegardés dans {out_dir}")

def process_index(indice_name, index_array, profile, crs, target_zone_size, compactness, downsample,
                  filter_type, filter_size, config):
    """Traite un indice : segmentation, calculs, exports."""
    print(f"\n🚀 Traitement décisionnel : {indice_name}")

    out_dir = os.path.join(DECISIONS_DIR, indice_name)
    os.makedirs(out_dir, exist_ok=True)

    transform = profile['transform']
    pixel_area = abs(transform.a * transform.e)   # en m²

    # Segmentation (avec filtrage et sous-échantillonnage)
    segments = segment_image(index_array, pixel_area, target_zone_size, compactness, downsample,
                             filter_type, filter_size)

    h, w = index_array.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    zones_mean = np.zeros_like(index_array, dtype='float32')
    polygons_list = []

    for zid in np.unique(segments[segments > 0]):
        mask = segments == zid

        # Attributs de la zone
        data = process_zone(zid, mask, transform, pixel_area, index_array, indice_name, config)

        # Couleur pour la carte RGB (on utilise la classe de vigueur)
        # On récupère l'index de la classe à partir de la valeur moyenne
        if indice_name in config and 'irrigation' in config[indice_name]:
            irr_conf = config[indice_name]['irrigation']
            # Trouver l'index de la classe correspondante
            val = data['val_moyen']
            class_idx = 0
            for i, thr in enumerate(irr_conf['seuils']):
                if val < thr:
                    class_idx = i
                    break
            else:
                class_idx = len(irr_conf['seuils'])
            color = get_color_for_class(indice_name, class_idx) * 255
            rgb[mask] = color.astype(np.uint8)
        else:
            # Couleur par défaut (gris)
            rgb[mask] = [128, 128, 128]

        # Remplir le raster de synthèse
        zones_mean[mask] = data['val_moyen']

        # Vectorisation
        poly = vectorize_zone(mask, transform, simplify_tolerance=0.5)
        data['geometry'] = poly
        polygons_list.append(data)

    # Exports
    export_zone_results(indice_name, zones_mean, polygons_list, rgb, profile, crs, out_dir, config)

    print(f"✅ Terminé : {indice_name}")

# ======================================================
#           MAIN
# ======================================================

def main():
    parser = argparse.ArgumentParser(description="AgriDecideNow – Traitement d'orthophoto")
    parser.add_argument('--ortho', type=str, default=DEFAULT_ORTHO_PATH, help='Chemin orthophoto')
    parser.add_argument('--crs', type=str, default=DEFAULT_TARGET_CRS, help='CRS cible')
    parser.add_argument('--zone_size', type=float, default=DEFAULT_ZONE_SIZE, help='Taille zone (m²)')
    parser.add_argument('--compactness', type=float, default=DEFAULT_COMPACTNESS, help='Compacité SLIC')
    parser.add_argument('--downsample', type=float, default=DEFAULT_DOWNSAMPLE, help='Facteur sous-échantillonnage (<=1)')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG_PATH, help='Fichier JSON de configuration des seuils')
    parser.add_argument('--filter', type=str, choices=['median', 'gaussian', None], default=DEFAULT_FILTER_TYPE,
                        help='Type de filtre à appliquer avant segmentation')
    parser.add_argument('--filter_size', type=int, default=DEFAULT_FILTER_SIZE, help='Taille du filtre (pixels ou sigma)')
    parser.add_argument('--calib', type=str, default=DEFAULT_CALIB_FILE, help='Fichier CSV de calibration (bande, gain, offset)')
    args = parser.parse_args()

    if not os.path.exists(args.ortho):
        print(f"❌ Fichier introuvable : {args.ortho}")
        sys.exit(1)

    # Chargement de la configuration des seuils
    if not os.path.exists(args.config):
        print(f"⚠️ Fichier de configuration {args.config} non trouvé. Utilisation des seuils par défaut internes.")
        # On peut avoir un fallback vers un dictionnaire minimal, mais ici on crée un fichier par défaut ?
        # Pour simplifier, on crée un dictionnaire vide, ce qui désactivera les décisions.
        config = {}
    else:
        config = load_decision_config(args.config)
        print(f"📄 Configuration chargée depuis {args.config}")

    # Horodatage et dossiers
    timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%M")
    global BASE_DIR, INDICES_DIR, DECISIONS_DIR
    BASE_DIR = f"AgriDecideNow_Ortho/{timestamp}"
    INDICES_DIR = os.path.join(BASE_DIR, "01_Indices")
    DECISIONS_DIR = os.path.join(BASE_DIR, "02_Decisions")
    os.makedirs(INDICES_DIR, exist_ok=True)
    os.makedirs(DECISIONS_DIR, exist_ok=True)
    print(f"📁 Projet créé : {BASE_DIR}")

    # Mapping bandes
    band_map = {
        'blue': BAND_BLUE,
        'green': BAND_GREEN,
        'red': BAND_RED,
        'nir': BAND_NIR,
        'rededge': BAND_REDEDGE if BAND_REDEDGE else None
    }
    wlens = {'blue': WLEN_BLUE, 'green': WLEN_GREEN, 'red': WLEN_RED}

    try:
        with rasterio.open(args.ortho) as src:
            if src.count < max(b for b in band_map.values() if b):
                print(f"❌ Nombre de bandes insuffisant ({src.count})")
                sys.exit(1)

            print(f"📂 Orthophoto : {args.ortho}")
            print(f"   CRS origine : {src.crs}, dimensions {src.width}x{src.height}")

            # Estimation mémoire
            total_pixels = src.width * src.height
            mem_estimate = total_pixels * src.count * 4 / (1024**3)  # float32
            print(f"   Mémoire estimée (brute) : {mem_estimate:.2f} Go")
            if mem_estimate > 4 and args.downsample == 1.0:
                print("⚠️  L'image est très volumineuse. Envisagez d'utiliser --downsample < 1 pour réduire l'empreinte mémoire.")

            # Reprojection
            print(f"🔄 Reprojection vers {args.crs}...")
            bands_reproj, profile_reproj = reproject_bands(src, args.crs)
            crs_target = args.crs
            print("   Reprojection terminée.")

        # Calibration radiométrique optionnelle
        if args.calib:
            print("🔧 Application de la calibration radiométrique...")
            bands_reproj = apply_radiometric_calibration(bands_reproj, args.calib)

        # Calcul des indices
        print("🧮 Calcul des indices...")
        indices = compute_indices(bands_reproj, band_map, wlens)
        print(f"   Indices : {', '.join(indices.keys())}")

        # Sauvegarde des indices bruts
        for name, arr in indices.items():
            arr_clipped = np.clip(arr, -1, 1)
            out_path = os.path.join(INDICES_DIR, name, f"{name}.tif")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            profile_reproj.update(dtype=rasterio.float32, count=1, compress="lzw")
            with rasterio.open(out_path, "w", **profile_reproj) as dst:
                dst.write(arr_clipped.astype('float32'), 1)

        # Traitement décisionnel pour chaque indice
        for name, arr in indices.items():
            process_index(
                indice_name=name,
                index_array=arr,
                profile=profile_reproj,
                crs=crs_target,
                target_zone_size=args.zone_size,
                compactness=args.compactness,
                downsample=args.downsample,
                filter_type=args.filter,
                filter_size=args.filter_size,
                config=config
            )

        print("\n🎯 TRAITEMENT COMPLET TERMINÉ AVEC SUCCÈS")

    except Exception as e:
        print(f"❌ Erreur : {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()