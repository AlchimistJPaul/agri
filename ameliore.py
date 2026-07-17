import os
import glob
import shutil
import math
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import rasterio
import cv2
import exifread
from exiftool import ExifToolHelper
from rasterio.transform import Affine
from rasterio.crs import CRS
from sklearn.decomposition import PCA
from osgeo import gdal
from skimage.segmentation import slic
from skimage.util import img_as_float
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape, Polygon, MultiPolygon
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib import patheffects
from imageio import imwrite

warnings.filterwarnings("ignore")


# ============================================================================
# CLASSE PRINCIPALE DE CONFIGURATION
# ============================================================================

class AgriConfig:
    """Configuration centrale pour l'application AgriDecideNow"""

    # Paramètres caméra DJI Mavic 3M
    FOCAL_LENGTH_MM = 5.5
    PIXEL_SIZE_M = 0.00000375  # 3.75 µm
    IMAGE_WIDTH_PX = 1280
    IMAGE_HEIGHT_PX = 960

    # Couleurs pour la visualisation NDVI
    NDVI_COLORS = {
        (-np.inf, 0): (0, 70, 30),
        (0, 0.2): (255, 200, 100),
        (0.2, 0.4): (25, 255, 100),
        (0.4, 0.6): (150, 25, 150),
        (0.6, np.inf): (0, 150, 200)
    }

    # Prescriptions d'irrigation (mm/jour)
    IRRIGATION_PRESCRIPTIONS = {
        (-np.inf, 0): (0.0, "Sol/eau"),
        (0, 0.2): (1.0, "Très faible"),
        (0.2, 0.4): (2.0, "Moyenne"),
        (0.4, 0.6): (3.0, "Bonne"),
        (0.6, np.inf): (4.0, "Très bonne")
    }

    # Prescriptions d'azote (kg/ha)
    NITROGEN_PRESCRIPTIONS = {
        (-np.inf, 0): (0, "Aucun apport"),
        (0, 0.2): (18, "Déficit sévère"),
        (0.2, 0.4): (12, "Déficit modéré"),
        (0.4, 0.6): (7, "Faible besoin"),
        (0.6, np.inf): (3, "Très faible besoin")
    }

    def __init__(self, source_dir="E:/io"):
        self.source_dir = Path(source_dir)
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self.output_dir = Path(f"AgriDecideNow/{self.timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_color_for_ndvi(cls, ndvi_value):
        """Retourne la couleur RGB pour une valeur NDVI donnée"""
        for (min_val, max_val), color in cls.NDVI_COLORS.items():
            if min_val <= ndvi_value < max_val:
                return color
        return (0, 0, 0)

    @classmethod
    def get_irrigation_prescription(cls, ndvi_value):
        """Retourne la prescription d'irrigation pour une valeur NDVI"""
        for (min_val, max_val), prescription in cls.IRRIGATION_PRESCRIPTIONS.items():
            if min_val <= ndvi_value < max_val:
                return prescription
        return (0.0, "Inconnu")

    @classmethod
    def get_nitrogen_prescription(cls, ndvi_value):
        """Retourne la prescription d'azote pour une valeur NDVI"""
        for (min_val, max_val), prescription in cls.NITROGEN_PRESCRIPTIONS.items():
            if min_val <= ndvi_value < max_val:
                return prescription
        return (0, "Inconnu")


# ============================================================================
# CLASSE DE TRI ET ORGANISATION DES IMAGES
# ============================================================================

class ImageOrganizer:
    """Gère le tri et l'organisation des images brutes"""

    def __init__(self, config):
        self.config = config
        self.groupes = {}

    @staticmethod
    def parse_time(dt_str):
        """Convertit une chaîne EXIF (YYYY:MM:DD HH:MM:SS) en datetime"""
        try:
            return datetime.strptime(dt_str, "%Y:%m:%d %H:%M:%S")
        except Exception:
            return None

    @staticmethod
    def detect_band_from_filename(filename, model):
        """Détecte la bande spectrale basée sur le nom de fichier et le modèle"""
        name = filename.lower()
        model_lower = model.lower()

        # DJI Mavic 3M
        if "m3m" in model_lower or "dji" in model_lower:
            if "_nir" in name or "nir" in name:
                return "NIR"
            if "re" in name or "rededge" in name or "_re" in name:
                return "RedEdge"
            if "_r" in name and not "_re" in name:
                return "Red"
            if "_g" in name:
                return "Green"
            if "_b" in name:
                return "Blue"
            if "visible" in name or "rgb" in name:
                return "RGB"

            # Cas par défaut DJI
            if name.endswith("_1.tif"): return "Blue"
            if name.endswith("_2.tif"): return "Green"
            if name.endswith("_3.tif"): return "Red"
            if name.endswith("_4.tif"): return "RedEdge"
            if name.endswith("_5.tif"): return "NIR"

            return "Inconnue"

        # Fallback pour anciens capteurs
        mapping = {"_1": "Blue", "_2": "Green", "_3": "Red", "_4": "RedEdge", "_5": "NIR"}
        for key, band in mapping.items():
            if key in filename:
                return band

        return "Inconnue"

    def read_metadata_and_group(self):
        """Lit les métadonnées EXIF et groupe les fichiers par (capteur, bande)"""
        print("📖 Lecture des métadonnées EXIF...")

        with ExifToolHelper() as et:
            for tif_file in glob.glob(str(self.config.source_dir / "*.tif")):
                try:
                    meta = et.get_metadata(tif_file)[0]
                except Exception:
                    continue

                model = meta.get("EXIF:Model", "Inconnu").replace(" ", "_")
                band = self.detect_band_from_filename(tif_file, model)
                key = (model, band)

                self.groupes.setdefault(key, []).append(tif_file)

        print(f"✅ {sum(len(f) for f in self.groupes.values())} fichiers groupés en {len(self.groupes)} catégories")
        return self.groupes

    def organize_and_copy(self):
        """Copie et trie chronologiquement les fichiers"""
        print("\n📂 Organisation des fichiers...")

        for (model, band), fichiers in self.groupes.items():
            dest_dir = self.config.output_dir / model / "Bandes" / band
            dest_dir.mkdir(parents=True, exist_ok=True)

            # Associer chaque fichier à sa date
            fichiers_dates = []
            with ExifToolHelper() as et:
                for f in fichiers:
                    try:
                        meta = et.get_metadata(f)[0]
                        dt_str = meta.get("EXIF:DateTimeOriginal") or meta.get("EXIF:CreateDate")
                        dt = self.parse_time(dt_str) if dt_str else None
                    except Exception:
                        dt = None
                    fichiers_dates.append((f, dt))

            # Trier par date
            fichiers_triees = sorted(fichiers_dates, key=lambda x: (x[1] or datetime.max))

            # Copier et renommer
            for i, (f, dt) in enumerate(fichiers_triees, start=1):
                new_name = f"{i}.tif"
                shutil.copy2(f, dest_dir / new_name)

            print(f"  ✅ {len(fichiers)} fichiers → {model}/Bandes/{band}/")

        print(f"\n🎯 Tri terminé dans : {self.config.output_dir}")
        return self.config.output_dir


# ============================================================================
# CLASSE DE TRAITEMENT EXIF ET GÉOMÉTRIE
# ============================================================================

class ExifProcessor:
    """Traite les métadonnées EXIF et les informations géospatiales"""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def get_exif_tags(tif_path):
        """Extrait les tags EXIF d'une image TIFF"""
        with open(tif_path, "rb") as f:
            return exifread.process_file(f, details=False)

    @staticmethod
    def get_gps_from_exif(tif_path):
        """Extrait les coordonnées GPS depuis les métadonnées EXIF"""
        tags = ExifProcessor.get_exif_tags(tif_path)

        lat = tags.get("GPS GPSLatitude")
        lon = tags.get("GPS GPSLongitude")
        lat_ref = tags.get("GPS GPSLatitudeRef")
        lon_ref = tags.get("GPS GPSLongitudeRef")

        if not all([lat, lon, lat_ref, lon_ref]):
            return None, None

        def to_deg(vals):
            d = float(vals.values[0].num) / vals.values[0].den
            m = float(vals.values[1].num) / vals.values[1].den
            s = float(vals.values[2].num) / vals.values[2].den
            return d + m / 60 + s / 3600

        lat_d = to_deg(lat)
        lon_d = to_deg(lon)

        if lat_ref.values != "N":
            lat_d = -lat_d
        if lon_ref.values != "E":
            lon_d = -lon_d

        return lon_d, lat_d

    @staticmethod
    def get_altitude_from_exif(tif_path):
        """Extrait l'altitude depuis les métadonnées EXIF"""
        tags = ExifProcessor.get_exif_tags(tif_path)
        alt_tag = tags.get("GPS GPSAltitude")

        if alt_tag:
            val = alt_tag.values[0]
            return abs(float(val.num) / val.den)
        return 100.0  # Valeur par défaut

    @staticmethod
    def get_roll_pitch_yaw_from_exif(tif_path):
        """Extrait l'orientation du drone (roll, pitch, yaw)"""
        tags = ExifProcessor.get_exif_tags(tif_path)
        yaw_tag = tags.get("Image Tag 0xBB95")

        if yaw_tag and len(yaw_tag.values) >= 3:
            roll_deg = float(yaw_tag.values[0][0])
            pitch_deg = 0.0  # Valeur par défaut
            yaw_deg = float(yaw_tag.values[1][0])
            return math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)

        return 0.0, 0.0, 0.0

    def get_gsd_from_altitude(self, altitude_m):
        """Calcule la Ground Sampling Distance (GSD)"""
        return (altitude_m * self.config.PIXEL_SIZE_M) / (self.config.FOCAL_LENGTH_MM / 1000.0)

    @staticmethod
    def meters_to_degrees(latitude, dx_meters, dy_meters):
        """Convertit des mètres en degrés de latitude/longitude"""
        m_per_deg_lat = 111320
        m_per_deg_lon = 111320 * math.cos(math.radians(latitude))
        return dx_meters / m_per_deg_lon, dy_meters / m_per_deg_lat


# ============================================================================
# CLASSE DE RECTIFICATION D'IMAGES
# ============================================================================

class ImageRectifier:
    """Applique des corrections géométriques aux images"""

    def __init__(self, config):
        self.config = config

    def rectify_image(self, band_array, roll_rad, pitch_rad, yaw_rad):
        """Rectifie la perspective d'une image basée sur l'orientation du drone"""
        # Ajustement fin du yaw (peut être paramétré)
        YAW_FINE_ADJUST_DEG = 0
        yaw_rad_corrected = yaw_rad + math.radians(43.3 + YAW_FINE_ADJUST_DEG)

        # Matrice de calibration caméra
        f_px = self.config.FOCAL_LENGTH_MM / (self.config.PIXEL_SIZE_M * 1000)
        K = np.array([
            [f_px, 0, self.config.IMAGE_WIDTH_PX / 2],
            [0, f_px, self.config.IMAGE_HEIGHT_PX / 2],
            [0, 0, 1]
        ], dtype=np.float32)

        # Matrices de rotation
        R_yaw = np.array([
            [np.cos(yaw_rad_corrected), -np.sin(yaw_rad_corrected), 0],
            [np.sin(yaw_rad_corrected), np.cos(yaw_rad_corrected), 0],
            [0, 0, 1]
        ], dtype=np.float32)

        R_pitch = np.array([
            [np.cos(pitch_rad), 0, np.sin(pitch_rad)],
            [0, 1, 0],
            [-np.sin(pitch_rad), 0, np.cos(pitch_rad)]
        ], dtype=np.float32)

        R_roll = np.array([
            [1, 0, 0],
            [0, np.cos(roll_rad), -np.sin(roll_rad)],
            [0, np.sin(roll_rad), np.cos(roll_rad)]
        ], dtype=np.float32)

        # Matrice homographique composite
        R = R_yaw @ R_pitch @ R_roll
        H = K @ R @ np.linalg.inv(K)
        H /= H[2, 2]

        # Application de la transformation
        rectified = cv2.warpPerspective(
            band_array, H, (self.config.IMAGE_WIDTH_PX, self.config.IMAGE_HEIGHT_PX),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

        return rectified


# ============================================================================
# CLASSE DE CALCUL DES INDICES
# ============================================================================

class IndexCalculator:
    """Calcule les indices de végétation à partir des bandes spectrales"""

    def __init__(self, config, base_dir, formulas_path="indicesFormules1.xlsx"):
        self.config = config
        self.base_dir = Path(base_dir)
        self.formulas_path = formulas_path
        self.output_dir = self.base_dir / "Indices"
        self.output_dir.mkdir(exist_ok=True)

        # Chargement des formules
        try:
            self.formulas_df = pd.read_excel(formulas_path)
        except FileNotFoundError:
            print(f"❌ Fichier {formulas_path} introuvable.")
            self.formulas_df = None

        self.exif_processor = ExifProcessor(config)
        self.rectifier = ImageRectifier(config)

    def load_image_data(self):
        """Charge les données GPS et d'orientation pour toutes les images"""
        ref_band = "Red"
        band_dir = self.base_dir / "Bandes" / ref_band

        if not band_dir.exists():
            print(f"❌ Dossier de bandes non trouvé: {band_dir}")
            return None

        images = sorted([f for f in os.listdir(band_dir) if f.endswith(".tif")])
        print(f"🧩 {len(images)} images détectées")

        data = []
        for img in images:
            img_path = band_dir / img

            lon, lat = self.exif_processor.get_gps_from_exif(img_path)
            alt = self.exif_processor.get_altitude_from_exif(img_path)
            roll, pitch, yaw = self.exif_processor.get_roll_pitch_yaw_from_exif(img_path)
            gsd = self.exif_processor.get_gsd_from_altitude(alt)

            if lon and lat:
                data.append({
                    "image": img,
                    "lon": lon,
                    "lat": lat,
                    "gsd": gsd,
                    "roll": roll,
                    "pitch": pitch,
                    "yaw": yaw,
                    "alt": alt,
                    "path": img_path
                })

        return pd.DataFrame(data, columns=["image", "lon", "lat", "gsd", "roll", "pitch", "yaw", "alt", "path"])

    def calculate_indices(self):
        """Calcule tous les indices définis dans le fichier Excel"""
        if self.formulas_df is None:
            return False

        gps_df = self.load_image_data()
        if gps_df is None or gps_df.empty:
            return False

        print("\n🧮 Calcul des indices de végétation...")

        for _, row in self.formulas_df.iterrows():
            indice = row["Indice"]
            formule = row["Formule"]
            bands = [b.strip() for b in row["Bandes"].split(",")]

            indice_dir = self.output_dir / indice
            indice_dir.mkdir(exist_ok=True)

            print(f"\n📊 Indice : {indice}")

            for _, gps_row in gps_df.iterrows():
                self._process_single_image(indice, formule, bands, gps_row, indice_dir)

        print("\n✅ Tous les indices calculés avec succès")
        return True

    def _process_single_image(self, indice_name, formula, bands, gps_row, output_dir):
        """Traite une image individuelle pour un indice spécifique"""
        img_name = gps_row["image"]

        try:
            # Chargement et rectification des bandes
            data_bands = {}
            for band in bands:
                band_path = self.base_dir / "Bandes" / band / img_name

                with rasterio.open(band_path) as src:
                    arr = src.read(1).astype("float32")
                    profile = src.profile

                arr = self.rectifier.rectify_image(
                    arr, gps_row["roll"], gps_row["pitch"], gps_row["yaw"]
                )
                data_bands[band] = arr

            # Calcul de l'indice
            result = np.clip(eval(formula, {}, data_bands), -1, 1)

            # Géoréférencement
            h, w = result.shape
            width_m, height_m = w * gps_row["gsd"], h * gps_row["gsd"]

            dlon_half, dlat_half = self.exif_processor.meters_to_degrees(
                gps_row["lat"], width_m / 2, height_m / 2
            )

            px_lon, px_lat = self.exif_processor.meters_to_degrees(
                gps_row["lat"], gps_row["gsd"], gps_row["gsd"]
            )

            # Transformation affine
            a, b, d, e = px_lon, 0, 0, -px_lat
            west = gps_row["lon"] - dlon_half
            north = gps_row["lat"] + dlat_half
            transform = Affine(a, b, west, d, e, north)

            # Sauvegarde
            profile.update(
                dtype=rasterio.float32,
                count=1,
                transform=transform,
                crs=CRS.from_epsg(4326)
            )

            out_path = output_dir / img_name
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(result.astype("float32"), 1)

            print(f"  ✅ {img_name} | Alt={gps_row['alt']:.1f}m | GSD={gps_row['gsd']:.3f}m")

        except Exception as e:
            print(f"  ❌ {img_name} : Erreur -> {e}")


# ============================================================================
# CLASSE DE GÉNÉRATION DE MOSAÏQUES
# ============================================================================

class MosaicGenerator:
    """Génère des mosaïques à partir d'images individuelles"""

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.indices_dir = self.base_dir / "Indices"
        self.mosaics_dir = self.base_dir / "Mosaiques"
        self.mosaics_dir.mkdir(exist_ok=True)

    def generate_mosaics(self):
        """Génère des mosaïques pour tous les indices disponibles"""
        print("\n===== 🧩 Génération des mosaïques =====")

        # Recherche des indices disponibles
        indices = sorted([
            d for d in os.listdir(self.indices_dir)
            if (self.indices_dir / d).is_dir()
        ])

        if not indices:
            print("❌ Aucun indice détecté")
            return []

        print(f"Indices trouvés : {', '.join(indices)}")

        for indice in indices:
            self._generate_single_mosaic(indice)

        print("\n✅ Toutes les mosaïques générées")
        return indices

    def _generate_single_mosaic(self, indice_name):
        """Génère une mosaïque pour un indice spécifique"""
        print(f"\n🟩 Traitement de l'indice : {indice_name}")

        input_dir = self.indices_dir / indice_name
        output_path = self.mosaics_dir / f"{indice_name}.tif"

        tif_files = sorted(glob.glob(str(input_dir / "*.tif")))

        if not tif_files:
            print(f"⚠️ Aucun TIFF trouvé pour {indice_name}")
            return

        print(f"  📁 {len(tif_files)} tuiles trouvées")

        # Création du VRT temporaire
        vrt_path = self.mosaics_dir / f"{indice_name}_temp.vrt"
        gdal.BuildVRT(
            str(vrt_path),
            tif_files,
            options=gdal.BuildVRTOptions(resolution='average')
        )

        # Options de reprojection
        warp_options = gdal.WarpOptions(
            format='GTiff',
            dstSRS='EPSG:4326',
            resampleAlg='bilinear',
            srcNodata=0,
            dstNodata=0,
            multithread=True,
            creationOptions=['COMPRESS=LZW']
        )

        # Génération de la mosaïque
        print(f"  🚀 Génération de la mosaïque...")
        gdal.Warp(
            destNameOrDestDS=str(output_path),
            srcDSOrSrcDSTab=str(vrt_path),
            options=warp_options
        )

        # Nettoyage du VRT temporaire
        try:
            os.remove(vrt_path)
        except:
            pass

        print(f"  ✅ Mosaïque créée : {output_path}")


# ============================================================================
# CLASSE DE ZONAGE ET PRESCRIPTION
# ============================================================================

class ZoneProcessor:
    """Effectue le zonage et génère des prescriptions agricoles"""

    def __init__(self, config, base_dir):
        self.config = config
        self.base_dir = Path(base_dir)
        self.mosaics_dir = self.base_dir / "Mosaiques"
        self.decisions_dir = self.base_dir / "Decisions"
        self.decisions_dir.mkdir(exist_ok=True)

    def process_all_mosaics(self):
        """Traite toutes les mosaïques disponibles"""
        print("\n===== 🗺️ Zonage et prescriptions =====")

        tif_files = [
            f for f in os.listdir(self.mosaics_dir)
            if f.lower().endswith(".tif")
        ]

        print(f"🔎 {len(tif_files)} mosaïques à traiter")

        for tif_file in tif_files:
            indice_name = os.path.splitext(tif_file)[0]
            tiff_path = self.mosaics_dir / tif_file
            self.process_single_mosaic(indice_name, tiff_path)

        print("\n🎯 Tous les indices traités avec succès !")

    def process_single_mosaic(self, indice_name, tiff_path):
        """Traite une mosaïque individuelle"""
        print(f"\n🚀 Traitement de l'indice : {indice_name}")
        print(f"   📍 Fichier : {tiff_path}")

        # Création des dossiers de sortie
        out_dir = self.decisions_dir / indice_name
        out_dir.mkdir(exist_ok=True)

        zone_gpkg_dir = out_dir / "GPKG_Zones"
        zone_gpkg_dir.mkdir(exist_ok=True)

        # Chemins des fichiers de sortie
        output_files = {
            "txt": out_dir / "ZONES_TABLE.txt",
            "excel": out_dir / "ZONES_TABLE.xlsx",
            "png_rgb": out_dir / "ZONES_RGB.png",
            "plot": out_dir / "ZONES_PLOT.png",
            "tif": out_dir / "ZONES_GLOBAL.tif",
            "gpkg": out_dir / "ZONES_GLOBAL.gpkg"
        }

        # Lecture et prétraitement de l'image
        with rasterio.open(tiff_path) as src:
            img = src.read(1).astype("float32")
            profile = src.profile
            transform = src.transform

        # Remplacement des NaN
        img = np.where(np.isfinite(img), img, np.nan)
        pixel_area = abs(transform.a * transform.e)

        # Dimensions géographiques
        h, w = img.shape
        xmin, xmax = transform.c, transform.c + transform.a * w
        ymax, ymin = transform.f, transform.f + transform.e * h

        # Segmentation SLIC
        print("   🎯 Segmentation en zones...")
        zones = slic(
            img_as_float(img),
            n_segments=80,
            compactness=0.1,
            start_label=1,
            mask=np.isfinite(img),
            channel_axis=None
        )

        zone_ids = np.unique(zones[zones > 0])

        # Traitement par zone
        rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
        stats = []
        all_polygons = []

        for zone_id in zone_ids:
            zone_mask = zones == zone_id
            mean_val = float(np.nanmean(img[zone_mask]))
            surface_m2 = int(zone_mask.sum()) * pixel_area

            # Application des prescriptions
            color = self.config.get_color_for_ndvi(mean_val)
            rgb_image[zone_mask] = color

            eau_mm, vigor = self.config.get_irrigation_prescription(mean_val)
            litres_j = surface_m2 * eau_mm

            n_kg_ha, n_label = self.config.get_nitrogen_prescription(mean_val)
            n_g_zone = (n_kg_ha / 10000) * surface_m2 * 1000

            # Extraction des polygones
            shp_gen = shapes(zone_mask.astype(np.uint8), transform=transform)
            polygons = [shape(geom) for geom, val in shp_gen if val == 1]

            for poly in polygons:
                zone_data = {
                    "zone": zone_id,
                    "val_moyen": mean_val,
                    "surface_m2": surface_m2,
                    "vigueur": vigor,
                    "eau_mm_j": eau_mm,
                    "litres_j": litres_j,
                    "azote_kg_ha": n_kg_ha,
                    "azote_g_zone": n_g_zone,
                    "azote_label": n_label,
                    "geometry": poly
                }
                all_polygons.append(zone_data)
                stats.append(zone_data)

            # Sauvegarde individuelle par zone
            if polygons:
                multi = MultiPolygon(polygons) if len(polygons) > 1 else polygons[0]
                gdf_zone = gpd.GeoDataFrame([{
                    "zone": zone_id,
                    "val_moyen": mean_val,
                    "surface_m2": surface_m2,
                    "vigueur": vigor,
                    "eau_mm_j": eau_mm,
                    "litres_j": litres_j,
                    "azote_kg_ha": n_kg_ha,
                    "azote_g_zone": n_g_zone,
                    "azote_label": n_label,
                    "geometry": multi
                }], crs="EPSG:4326")

                gdf_zone.to_file(
                    zone_gpkg_dir / f"ZONE_{zone_id}.gpkg",
                    driver="GPKG"
                )

        # Sauvegarde globale
        self._save_outputs(
            indice_name, output_files, all_polygons, stats,
            rgb_image, profile, zones, img,
            xmin, xmax, ymin, ymax
        )

        print(f"   ✅ Terminé : {out_dir}")

    def _save_outputs(self, indice_name, output_files, all_polygons, stats,
                      rgb_image, profile, zones, img,
                      xmin, xmax, ymin, ymax):
        """Sauvegarde tous les fichiers de sortie"""

        # 1. Fichier GeoPackage global
        gdf_global = gpd.GeoDataFrame(all_polygons, crs="EPSG:4326")
        gdf_global.to_file(output_files["gpkg"], driver="GPKG")

        # 2. Fichier Excel
        df_excel = pd.DataFrame(stats)
        df_excel.to_excel(output_files["excel"], index=False)

        # 3. Fichier texte
        with open(output_files["txt"], "w") as f:
            for s in stats:
                f.write(f"--- ZONE {s['zone']} ---\n")
                f.write(f"Valeur moyenne  : {s['val_moyen']:.4f}\n")
                f.write(f"Surface         : {s['surface_m2']:.2f} m²\n")
                f.write(f"Eau mm/j        : {s['eau_mm_j']:.2f}\n")
                f.write(f"Volume L/j      : {s['litres_j']:.2f}\n")
                f.write(f"N kg/ha         : {s['azote_kg_ha']} ({s['azote_label']})\n")
                f.write(f"N zone (g)      : {s['azote_g_zone']:.2f}\n")
                f.write("---------------------------------------------\n\n")

        # 4. Image RGB
        imwrite(output_files["png_rgb"], rgb_image)

        # 5. Raster des valeurs moyennes par zone
        zoned = np.zeros_like(img, dtype="float32")
        for s in stats:
            zoned[zones == s["zone"]] = s["val_moyen"]

        profile_upd = profile.copy()
        profile_upd.update(dtype="float32", count=1, compress="lzw")

        with rasterio.open(output_files["tif"], "w", **profile_upd) as dst:
            dst.write(zoned, 1)

        # 6. Figure de visualisation
        self._create_visualization(
            indice_name, rgb_image, gdf_global, stats,
            xmin, xmax, ymin, ymax, output_files["plot"]
        )

    def _create_visualization(self, indice_name, rgb_image, gdf_global, stats,
                              xmin, xmax, ymin, ymax, plot_path):
        """Crée une visualisation complète avec légende et échelle"""
        fig, ax = plt.subplots(figsize=(14, 14))

        # Affichage de l'image RGB
        ax.imshow(rgb_image, extent=(xmin, xmax, ymin, ymax), origin="upper")
        ax.set_title(
            f"Zonage – {indice_name}\n(moyennes par zone + prescriptions)",
            fontsize=16
        )

        # Contours des zones
        for geom in gdf_global.geometry:
            if isinstance(geom, Polygon):
                xs, ys = geom.exterior.xy
                ax.plot(xs, ys, color="white", linewidth=1)
            elif isinstance(geom, MultiPolygon):
                for p in geom:
                    xs, ys = p.exterior.xy
                    ax.plot(xs, ys, color="white", linewidth=1)

        # Étiquettes des valeurs
        for s in stats:
            c = s["geometry"].centroid
            txt = ax.text(
                c.x, c.y, f"{s['val_moyen']:.2f}",
                color="white", fontsize=9,
                ha="center", va="center"
            )
            txt.set_path_effects([
                patheffects.Stroke(linewidth=1.5, foreground="black"),
                patheffects.Normal()
            ])

        # Légende
        legend_items = [
            Patch(color=np.array([0, 70, 30]) / 255,
                  label="NDVI < 0    | Eau=0 mm/j | N=0"),
            Patch(color=np.array([255, 200, 100]) / 255,
                  label="0–0.2       | Eau=1 mm/j | N=18"),
            Patch(color=np.array([25, 255, 100]) / 255,
                  label="0.2–0.4     | Eau=2 mm/j | N=12"),
            Patch(color=np.array([150, 25, 150]) / 255,
                  label="0.4–0.6     | Eau=3 mm/j | N=7"),
            Patch(color=np.array([0, 150, 200]) / 255,
                  label="> 0.6       | Eau=4 mm/j | N=3"),
        ]

        ax.legend(
            handles=legend_items,
            loc="lower left",
            title="Légende NDVI + prescriptions",
            framealpha=0.85,
            fontsize=10
        ).get_title().set_fontsize(11)

        # Flèche du Nord
        ax.annotate('N',
                    xy=(0.08, 0.92), xytext=(0.08, 0.80),
                    xycoords='axes fraction',
                    arrowprops=dict(
                        facecolor='white',
                        edgecolor='black',
                        shrink=0.05,
                        width=3,
                        headwidth=12
                    ),
                    ha='center', va='center',
                    color='white', fontsize=14,
                    path_effects=[
                        patheffects.Stroke(linewidth=2, foreground='black'),
                        patheffects.Normal()
                    ])

        # Échelle
        lat0 = (ymin + ymax) / 2
        m_per_deg_lon = 111320 * math.cos(math.radians(lat0))
        scale_len_deg = 10.0 / m_per_deg_lon

        bar_y = ymin + 0.03 * (ymax - ymin)
        bar_x_start = xmax - 0.05 * (xmax - xmin) - scale_len_deg
        bar_height = (ymax - ymin) * 0.005

        rect = Rectangle(
            (bar_x_start, bar_y),
            scale_len_deg, bar_height,
            linewidth=1, edgecolor='white', facecolor='white'
        )
        ax.add_patch(rect)

        ax.text(
            bar_x_start + scale_len_deg / 2,
            bar_y + bar_height * 2,
            "10 m",
            color="white", fontsize=9,
            ha="center", va="bottom",
            path_effects=[
                patheffects.Stroke(linewidth=1.5, foreground='black'),
                patheffects.Normal()
            ]
        )

        # Labels d'axes
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(False)

        # Sauvegarde
        plt.savefig(plot_path, dpi=220, bbox_inches='tight')
        plt.close()


# ============================================================================
# CLASSE PRINCIPALE - COORDINATRICE
# ============================================================================

class AgriDecideNow:
    """Classe principale qui orchestre l'ensemble du pipeline"""

    def __init__(self, source_dir="E:/io", formulas_path="indicesFormules1.xlsx"):
        self.config = AgriConfig(source_dir)
        self.formulas_path = formulas_path

        # Initialisation des composants
        self.organizer = ImageOrganizer(self.config)
        self.index_calculator = None
        self.mosaic_generator = None
        self.zone_processor = None

    def run_full_pipeline(self):
        """Exécute le pipeline complet de traitement"""
        print("=" * 60)
        print("🚀 AgriDecideNow - Démarrage du traitement")
        print("=" * 60)

        # Étape 1: Organisation des images
        print("\n📁 ÉTAPE 1: Organisation des images")
        print("-" * 40)
        self.organizer.read_metadata_and_group()
        classedir = self.organizer.organize_and_copy()

        # Étape 2: Calcul des indices
        print("\n🧮 ÉTAPE 2: Calcul des indices de végétation")
        print("-" * 40)
        base_dir = classedir / "M3M"

        self.index_calculator = IndexCalculator(
            self.config,
            base_dir,
            self.formulas_path
        )
        self.index_calculator.calculate_indices()

        # Étape 3: Génération des mosaïques
        print("\n🧩 ÉTAPE 3: Génération des mosaïques")
        print("-" * 40)
        self.mosaic_generator = MosaicGenerator(base_dir)
        self.mosaic_generator.generate_mosaics()

        # Étape 4: Zonage et prescriptions
        print("\n🗺️ ÉTAPE 4: Zonage et prescriptions agricoles")
        print("-" * 40)
        self.zone_processor = ZoneProcessor(self.config, base_dir)
        self.zone_processor.process_all_mosaics()

        print("\n" + "=" * 60)
        print("✅ TRAITEMENT TERMINÉ AVEC SUCCÈS !")
        print("=" * 60)
        print(f"📂 Résultats disponibles dans : {classedir}")

    def run_specific_step(self, step_name):
        """Exécute une étape spécifique du pipeline"""
        if step_name == "organize":
            self.organizer.read_metadata_and_group()
            self.organizer.organize_and_copy()
        elif step_name == "calculate":
            base_dir = self.config.output_dir / "M3M"
            self.index_calculator = IndexCalculator(
                self.config, base_dir, self.formulas_path
            )
            self.index_calculator.calculate_indices()
        elif step_name == "mosaic":
            base_dir = self.config.output_dir / "M3M"
            self.mosaic_generator = MosaicGenerator(base_dir)
            self.mosaic_generator.generate_mosaics()
        elif step_name == "zone":
            base_dir = self.config.output_dir / "M3M"
            self.zone_processor = ZoneProcessor(self.config, base_dir)
            self.zone_processor.process_all_mosaics()
        else:
            print(f"❌ Étape inconnue: {step_name}")


# ============================================================================
# POINT D'ENTRÉE PRINCIPAL
# ============================================================================

if __name__ == "__main__":
    # Exemple d'utilisation
    app = AgriDecideNow(
        source_dir="E:/Multispectral",
        formulas_path="indicesFormules1.xlsx"
    )

    # Exécution complète du pipeline
    #app.run_full_pipeline()

    # Alternative: exécution étape par étape
    #app.run_specific_step("organize")
    app.run_specific_step("calculate")
    # app.run_specific_step("mosaic")
    # app.run_specific_step("zone")