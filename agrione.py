# ======================================================
#   AGRIDECIDENOW – TRAITEMENT ORTHOPHOTO 4 BANDES
#   Auteur : WULEME Komivi Jean-Paul
#   Objectif : Zonage et aide à la décision agricole
# ======================================================

# ======================================================
#                IMPORTATION DES LIBRAIRIES
# ======================================================

import os
import math
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes

from skimage.segmentation import slic
from skimage.util import img_as_float

import geopandas as gpd
from shapely.geometry import shape, Polygon, MultiPolygon

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib import patheffects

from imageio import imwrite

# ======================================================
#            PARAMÈTRES GÉNÉRAUX ET HORODATAGE
# ======================================================

# Horodatage précis (date + heure d’exécution)
timestamp = datetime.now().strftime("%Y-%m-%d_%Hh%M")

# Chemin de l’orthophoto multispectrale (4 bandes)
ORTHO_PATH = r"C:/Users/paul/Downloads/tiff.tif"

# Dossier racine horodaté (traçabilité)
BASE_DIR = f"AgriDecideNow_Ortho/{timestamp}"

# Sous-dossiers structurés
INDICES_DIR   = os.path.join(BASE_DIR, "01_Indices")
DECISIONS_DIR = os.path.join(BASE_DIR, "02_Decisions")

os.makedirs(INDICES_DIR, exist_ok=True)
os.makedirs(DECISIONS_DIR, exist_ok=True)

print(f"📁 Projet créé : {BASE_DIR}")

# ======================================================
#          LECTURE DE L’ORTHOPHOTO MULTISPECTRALE
# ======================================================

with rasterio.open(ORTHO_PATH) as src:
    blue  = src.read(1).astype("float32")
    green = src.read(2).astype("float32")
    red   = src.read(3).astype("float32")
    nir   = src.read(4).astype("float32")


    profile  = src.profile
    transform = src.transform
    crs = src.crs

# ======================================================
#            CALCUL DES INDICES DE VÉGÉTATION
# ======================================================

indices = {
    "NDVI":  (nir - red)   / (nir + red   + 1e-6),
    "GNDVI": (nir - green) / (nir + green + 1e-6),
    # Nouveaux indices :
    "NDRE": (nir - red_edge) / (nir + red_edge + 1e-6),
    "SAVI": ((nir - red) / (nir + red + 0.5)) * (1 + 0.5),  # L = 0.5
}

for name, arr in indices.items():

    print(f"🔢 Calcul de l’indice {name}")

    arr = np.clip(arr, -1, 1)

    out_dir = os.path.join(INDICES_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    profile.update(dtype=rasterio.float32, count=1, compress="lzw")

    out_path = os.path.join(out_dir, f"{name}.tif")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(arr.astype("float32"), 1)

# ======================================================
#     FONCTIONS DE COULEUR ET DE PRESCRIPTION AGRICOLE
# ======================================================

def ndvi_color(val):
    """Retourne une couleur RGB selon la vigueur végétative."""
    if val < 0:   return (0, 70, 30)
    if val < 0.2: return (255, 200, 100)
    if val < 0.4: return (25, 255, 100)
    if val < 0.6: return (150, 25, 150)
    return (0, 150, 200)

def irrigation_need(ndvi):
    """Besoin journalier en eau (mm/jour)."""
    if ndvi < 0:   return 0, "Sol nu / eau"
    if ndvi < 0.2: return 1, "Très faible"
    if ndvi < 0.4: return 2, "Moyenne"
    if ndvi < 0.6: return 3, "Bonne"
    return 4, "Très bonne"

def nitrogen_need(ndvi):
    """Besoin en azote (kg/ha)."""
    if ndvi < 0:   return 0,  "Aucun apport"
    if ndvi < 0.2: return 18, "Déficit sévère"
    if ndvi < 0.4: return 12, "Déficit modéré"
    if ndvi < 0.6: return 7,  "Faible besoin"
    return 3, "Très faible besoin"

# ======================================================
#         FONCTION PRINCIPALE DE TRAITEMENT
# ======================================================

def process_index(indice_name, tiff_path):

    print(f"\n🚀 Traitement décisionnel : {indice_name}")

    out_dir = os.path.join(DECISIONS_DIR, indice_name)
    zone_dir = os.path.join(out_dir, "GPKG_Zones")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(zone_dir, exist_ok=True)

    txt_path   = os.path.join(out_dir, "ZONES_TABLE.txt")
    xlsx_path  = os.path.join(out_dir, "ZONES_TABLE.xlsx")
    png_path   = os.path.join(out_dir, "ZONES_RGB.png")
    plot_path  = os.path.join(out_dir, "ZONES_MAP.png")
    tif_path   = os.path.join(out_dir, "ZONES_GLOBAL.tif")
    gpkg_path  = os.path.join(out_dir, "ZONES_GLOBAL.gpkg")

    with rasterio.open(tiff_path) as src:
        img = src.read(1)
        profile = src.profile
        transform = src.transform

    pixel_area = abs(transform.a * transform.e)
    h, w = img.shape

    xmin, xmax = transform.c, transform.c + transform.a * w
    ymax, ymin = transform.f, transform.f + transform.e * h

    zones = slic(
        img_as_float(img),
        n_segments=80,
        compactness=0.1,
        start_label=1,
        mask=np.isfinite(img),
        channel_axis=None
    )

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    stats = []
    all_polygons = []

    for zid in np.unique(zones[zones > 0]):

        mask = zones == zid
        mean_val = float(np.nanmean(img[mask]))
        surface = mask.sum() * pixel_area

        rgb[mask] = ndvi_color(mean_val)

        eau, vigueur = irrigation_need(mean_val)
        litres_j = surface * eau

        n_kg_ha, n_label = nitrogen_need(mean_val)
        n_g = (n_kg_ha / 10000) * surface * 1000

        shp = shapes(mask.astype(np.uint8), transform=transform)
        polygons = [shape(g) for g, v in shp if v == 1]

        for poly in polygons:
            d = {
                "zone": zid,
                "val_moyen": mean_val,
                "surface_m2": surface,
                "vigueur": vigueur,
                "eau_mm_j": eau,
                "litres_j": litres_j,
                "azote_kg_ha": n_kg_ha,
                "azote_g_zone": n_g,
                "azote_label": n_label,
                "geometry": poly
            }
            stats.append(d)
            all_polygons.append(d)

    # EXPORTS
    gdf = gpd.GeoDataFrame(all_polygons, crs=crs)
    gdf.to_file(gpkg_path, driver="GPKG")

    pd.DataFrame(stats).to_excel(xlsx_path, index=False)

    with open(txt_path, "w") as f:
        for s in stats:
            f.write(f"ZONE {s['zone']} | NDVI={s['val_moyen']:.3f} | Surface={s['surface_m2']:.1f} m²\n")

    imwrite(png_path, rgb)

    profile.update(dtype="float32", count=1)
    zoned = np.zeros_like(img, dtype="float32")
    for s in stats:
        zoned[zones == s["zone"]] = s["val_moyen"]

    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(zoned, 1)

    print(f"✅ Terminé : {indice_name}")

# ======================================================
#               LANCEMENT GLOBAL
# ======================================================

for indice in os.listdir(INDICES_DIR):
    tif = os.path.join(INDICES_DIR, indice, f"{indice}.tif")
    if os.path.exists(tif):
        process_index(indice, tif)

print("\n🎯 TRAITEMENT COMPLET TERMINÉ AVEC SUCCÈS")
