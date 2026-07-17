"""
Extraction des caractéristiques d'un orthophoto
================================================
Extrait par pixel :
  - Valeurs RGB (et NIR si disponible)
  - Indices de stress hydrique (NDWI, WBI, MSI)
  - Indices de stress azoté (NDRE, NDVI, CIre, GNDVI)
  - Coordonnées GPS (longitude, latitude)

Sortie : CSV avec une ligne par pixel (ou par bloc si downsample activé)

Dépendances :
    pip install rasterio numpy pandas tqdm
"""

import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from tqdm import tqdm
import argparse
from pathlib import Path


# ─────────────────────────────────────────────────────────────
#  Mapping des bandes (modifiable selon votre capteur)
# ─────────────────────────────────────────────────────────────
BAND_MAP_DEFAULT = {
    "R":   1,   # Rouge
    "G":   2,   # Vert
    "B":   3,   # Bleu
    "NIR": 4,   # Proche infrarouge  (si dispo)
    "RE":  5,   # Red-Edge           (si dispo)
    "SWIR": 6,  # SWIR               (si dispo)
}


# ─────────────────────────────────────────────────────────────
#  Indices de végétation / stress
# ─────────────────────────────────────────────────────────────

def safe_div(a, b, fill=np.nan):
    """Division sécurisée (évite division par zéro)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(b != 0, a / b, fill)
    return result.astype(np.float32)


def compute_stress_hydrique(bands: dict) -> dict:
    """
    Indices de stress hydrique.
    Retourne un dict {nom_indice: array_2d}.
    """
    indices = {}

    # NDWI (McFeeters) = (G - NIR) / (G + NIR)
    if "G" in bands and "NIR" in bands:
        G, NIR = bands["G"], bands["NIR"]
        indices["NDWI"] = safe_div(G - NIR, G + NIR)

    # WBI (Water Band Index) = R / NIR  (simplifié sans bande 970nm)
    if "R" in bands and "NIR" in bands:
        R, NIR = bands["R"], bands["NIR"]
        indices["WBI"] = safe_div(R, NIR)

    # MSI (Moisture Stress Index) = SWIR / NIR
    if "SWIR" in bands and "NIR" in bands:
        SWIR, NIR = bands["SWIR"], bands["NIR"]
        indices["MSI"] = safe_div(SWIR, NIR)

    # NDMI = (NIR - SWIR) / (NIR + SWIR)
    if "NIR" in bands and "SWIR" in bands:
        NIR, SWIR = bands["NIR"], bands["SWIR"]
        indices["NDMI"] = safe_div(NIR - SWIR, NIR + SWIR)

    return indices


def compute_stress_azote(bands: dict) -> dict:
    """
    Indices de stress azoté (azote / nitrogen stress).
    Retourne un dict {nom_indice: array_2d}.
    """
    indices = {}

    # NDVI = (NIR - R) / (NIR + R)
    if "NIR" in bands and "R" in bands:
        NIR, R = bands["NIR"], bands["R"]
        indices["NDVI"] = safe_div(NIR - R, NIR + R)

    # NDRE = (NIR - RE) / (NIR + RE)
    if "NIR" in bands and "RE" in bands:
        NIR, RE = bands["NIR"], bands["RE"]
        indices["NDRE"] = safe_div(NIR - RE, NIR + RE)

    # CIre (Chlorophyll Index Red-Edge) = NIR / RE - 1
    if "NIR" in bands and "RE" in bands:
        NIR, RE = bands["NIR"], bands["RE"]
        indices["CIre"] = safe_div(NIR, RE) - 1

    # GNDVI = (NIR - G) / (NIR + G)
    if "NIR" in bands and "G" in bands:
        NIR, G = bands["NIR"], bands["G"]
        indices["GNDVI"] = safe_div(NIR - G, NIR + G)

    # RVI (Ratio Vegetation Index) = NIR / R
    if "NIR" in bands and "R" in bands:
        NIR, R = bands["NIR"], bands["R"]
        indices["RVI"] = safe_div(NIR, R)

    # SAVI = 1.5 * (NIR - R) / (NIR + R + 0.5)
    if "NIR" in bands and "R" in bands:
        NIR, R = bands["NIR"], bands["R"]
        indices["SAVI"] = 1.5 * safe_div(NIR - R, NIR + R + 0.5)

    return indices


# ─────────────────────────────────────────────────────────────
#  Lecture et extraction principale
# ─────────────────────────────────────────────────────────────

def read_bands(src: rasterio.DatasetReader, band_map: dict) -> dict:
    """
    Lit les bandes disponibles dans le raster.
    Retourne un dict {nom: array_float32_normalisé}.
    """
    bands = {}
    n_bands = src.count
    for name, idx in band_map.items():
        if idx <= n_bands:
            arr = src.read(idx).astype(np.float32)
            # Normalisation 0-1 si valeurs entières (uint8/uint16)
            dtype = src.dtypes[idx - 1]
            if "uint8" in dtype:
                arr /= 255.0
            elif "uint16" in dtype:
                arr /= 65535.0
            bands[name] = arr
    return bands


def extract_orthophoto(
    raster_path: str,
    output_csv: str,
    band_map: dict = None,
    downsample: int = 1,
    nodata_mask: bool = True,
) -> pd.DataFrame:
    """
    Paramètres
    ----------
    raster_path : chemin vers l'orthophoto (.tif, .img, etc.)
    output_csv  : chemin de sortie du fichier CSV
    band_map    : dict {nom_bande: numéro_bande_raster}
    downsample  : 1 = tous les pixels, N = 1 pixel sur N (réduction)
    nodata_mask : True pour ignorer les pixels nodata

    Retourne
    --------
    DataFrame avec une ligne par pixel
    """
    if band_map is None:
        band_map = BAND_MAP_DEFAULT

    print(f"\n📂  Ouverture : {raster_path}")
    with rasterio.open(raster_path) as src:
        print(f"    Dimensions  : {src.width} × {src.height} pixels")
        print(f"    Bandes      : {src.count}")
        print(f"    CRS         : {src.crs}")
        print(f"    Transform   : {src.transform}")

        # ── Lecture des bandes ──────────────────────────────────
        bands = read_bands(src, band_map)
        print(f"    Bandes lues : {list(bands.keys())}")

        # ── Indices de stress ───────────────────────────────────
        stress_hydrique = compute_stress_hydrique(bands)
        stress_azote    = compute_stress_azote(bands)
        print(f"    Stress hydrique : {list(stress_hydrique.keys())}")
        print(f"    Stress azoté    : {list(stress_azote.keys())}")

        # ── Coordonnées GPS par pixel ───────────────────────────
        rows, cols = np.mgrid[0:src.height:downsample, 0:src.width:downsample]
        rows = rows.ravel()
        cols = cols.ravel()

        # xy() retourne (x_list, y_list) dans le CRS natif
        xs, ys = xy(src.transform, rows, cols, offset="center")
        xs = np.array(xs, dtype=np.float64)
        ys = np.array(ys, dtype=np.float64)

        # Reprojection en WGS84 si nécessaire
        from rasterio.warp import transform as warp_transform
        if src.crs and not src.crs.is_geographic:
            try:
                lons, lats = warp_transform(
                    src.crs, "EPSG:4326", xs, ys
                )
                lons = np.array(lons, dtype=np.float64)
                lats = np.array(lats, dtype=np.float64)
            except Exception as e:
                print(f"    ⚠️  Reprojection échouée ({e}), utilisation des coords natives")
                lons, lats = xs, ys
        else:
            lons, lats = xs, ys

        # ── Construction du DataFrame ───────────────────────────
        print("\n🔄  Construction du tableau...")
        data = {
            "row":       rows,
            "col":       cols,
            "longitude": lons,
            "latitude":  lats,
        }

        # Valeurs de pixels brutes
        for name, arr in bands.items():
            data[f"pixel_{name}"] = arr[rows, cols]

        # Stress hydrique
        for name, arr in stress_hydrique.items():
            data[f"stress_hydrique_{name}"] = arr[rows, cols]

        # Stress azoté
        for name, arr in stress_azote.items():
            data[f"stress_azote_{name}"] = arr[rows, cols]

        df = pd.DataFrame(data)

        # ── Masque nodata ───────────────────────────────────────
        if nodata_mask and src.nodata is not None:
            nd = src.nodata
            pixel_cols = [c for c in df.columns if c.startswith("pixel_")]
            if pixel_cols:
                mask = (df[pixel_cols] == nd).any(axis=1)
                before = len(df)
                df = df[~mask].reset_index(drop=True)
                print(f"    Pixels nodata supprimés : {mask.sum()} / {before}")

        # ── Sauvegarde ──────────────────────────────────────────
        df.to_csv(output_csv, index=False, float_format="%.6f")
        print(f"\n✅  Extraction terminée : {len(df):,} lignes → {output_csv}")

    return df


# ─────────────────────────────────────────────────────────────
#  Rapport de synthèse
# ─────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame):
    """Affiche des statistiques descriptives par groupe de colonnes."""
    groups = {
        "📍 GPS": [c for c in df.columns if c in ("longitude", "latitude")],
        "🎨 Pixels bruts": [c for c in df.columns if c.startswith("pixel_")],
        "💧 Stress hydrique": [c for c in df.columns if "hydrique" in c],
        "🌿 Stress azoté": [c for c in df.columns if "azote" in c],
    }
    print("\n" + "="*60)
    print("           RÉSUMÉ STATISTIQUE")
    print("="*60)
    for title, cols in groups.items():
        if cols:
            print(f"\n{title}")
            print(df[cols].describe().round(4).to_string())


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extraction des caractéristiques d'un orthophoto en CSV"
    )
    parser.add_argument(
        "raster",
        help="Chemin vers l'orthophoto (.tif, .img, .jp2, ...)"
    )
    parser.add_argument(
        "-o", "--output",
        default="orthophoto_caracteristiques.csv",
        help="Fichier CSV de sortie (défaut: orthophoto_caracteristiques.csv)"
    )
    parser.add_argument(
        "-d", "--downsample",
        type=int, default=1,
        help="Échantillonnage : 1=tous les pixels, N=1 sur N (défaut: 1)"
    )
    parser.add_argument(
        "--no-nodata-mask",
        action="store_true",
        help="Conserver les pixels nodata"
    )
    parser.add_argument(
        "--bands",
        nargs="*",
        metavar="NOM:INDEX",
        help="Mapping des bandes, ex: R:1 G:2 B:3 NIR:4 RE:5"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Mapping des bandes personnalisé
    band_map = dict(BAND_MAP_DEFAULT)
    if args.bands:
        band_map = {}
        for item in args.bands:
            name, idx = item.split(":")
            band_map[name.upper()] = int(idx)

    df = extract_orthophoto(
        raster_path=args.raster,
        output_csv=args.output,
        band_map=band_map,
        downsample=args.downsample,
        nodata_mask=not args.no_nodata_mask,
    )

    print_summary(df)
    print(f"\n📄  Colonnes du CSV :\n  {list(df.columns)}\n")


if __name__ == "__main__":
    main()