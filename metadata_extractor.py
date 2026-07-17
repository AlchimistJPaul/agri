# metadata_extractor.py
import pandas as pd
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS
import exifread
from typing import Dict
from fractions import Fraction


class MetadataExtractor:
    """
    Classe pour extraire les métadonnées EXIF des images drone
    """

    def __init__(self):
        self.required_columns = [
            'chemin', 'filename', 'latitude', 'longitude', 'altitude', 'status', 'timestamp',
            'ResolutionUnit', 'ExifOffset', 'Make', 'Model', 'Software', 'Orientation',
            'CameraSerialNumber', 'UniqueCameraModel', 'XResolution', 'YResolution',
            'ApertureValue', 'DateTimeOriginal', 'ExposureBiasValue', 'MaxApertureValue',
            'SubjectDistance', 'ExifImageWidth', 'ExifImageHeight', 'WhiteBalance',
            'FocalLength', 'FocalLengthIn35mmFilm', 'FocalPlaneXResolution',
            'FocalPlaneYResolution', 'LensModel', 'FocalPlaneResolutionUnit',
            'SubsecTimeOriginal', 'ExposureTime', 'FNumber', 'ExposureProgram',
            'ISOSpeedRatings', 'BodySerialNumber', 'MakerNote'
        ]

    def extract_exif_pil(self, image_path: Path) -> Dict:
        """Extrait les métadonnées EXIF avec PIL"""
        exif_data = {}
        try:
            with Image.open(image_path) as img:
                exif = img._getexif()
                if exif:
                    for tag_id, value in exif.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        # Conversion des valeurs pour éviter les problèmes de sérialisation
                        if isinstance(value, (bytes, Fraction)):
                            exif_data[tag_name] = str(value)
                        else:
                            exif_data[tag_name] = value
        except Exception as e:
            print(f"❌ Erreur EXIF PIL pour {image_path}: {e}")

        return exif_data

    def extract_exif_exifread(self, image_path: Path) -> Dict:
        """Extrait les métadonnées EXIF avec exifread (plus complet)"""
        exif_data = {}
        try:
            with open(image_path, 'rb') as f:
                tags = exifread.process_file(f, details=False)
                for tag, value in tags.items():
                    exif_data[tag] = str(value)
        except Exception as e:
            print(f"❌ Erreur EXIF exifread pour {image_path}: {e}")

        return exif_data

    def _convert_to_degrees(self, value):
        """Convertit une valeur EXIF GPS en degrés décimaux"""
        try:
            if isinstance(value, tuple) and len(value) == 3:
                d, m, s = value
                d = float(d) if not isinstance(d, Fraction) else d.numerator / d.denominator
                m = float(m) if not isinstance(m, Fraction) else m.numerator / m.denominator
                s = float(s) if not isinstance(s, Fraction) else s.numerator / s.denominator
                return d + (m / 60.0) + (s / 3600.0)
            elif isinstance(value, list) and len(value) == 3:
                d, m, s = [float(x.num) / float(x.den) if hasattr(x, 'num') else float(x) for x in value]
                return d + (m / 60.0) + (s / 3600.0)
            else:
                return float(value)
        except Exception as e:
            print(f"❌ Erreur conversion GPS: {value} - {e}")
            return None

    def extract_gps_info(self, exif_data: Dict) -> Dict:
        """Extrait les informations GPS des métadonnées EXIF (via PIL)"""
        gps_info = {'latitude': None, 'longitude': None, 'altitude': None}

        try:
            if 'GPSInfo' in exif_data:
                gps_data = exif_data['GPSInfo']

                # Debug
                print(f"  Clés GPS disponibles: {list(gps_data.keys()) if gps_data else 'Aucune'}")

                # Latitude
                if 1 in gps_data and 2 in gps_data:
                    lat_ref = gps_data[1]
                    lat_value = self._convert_to_degrees(gps_data[2])
                    if lat_value is not None:
                        if lat_ref in ['S', 's']:
                            lat_value = -lat_value
                        gps_info['latitude'] = lat_value
                        print(f"  Latitude extraite: {lat_value} {lat_ref}")

                # Longitude
                if 3 in gps_data and 4 in gps_data:
                    lon_ref = gps_data[3]
                    lon_value = self._convert_to_degrees(gps_data[4])
                    if lon_value is not None:
                        if lon_ref in ['W', 'w']:
                            lon_value = -lon_value
                        gps_info['longitude'] = lon_value
                        print(f"  Longitude extraite: {lon_value} {lon_ref}")

                # Altitude
                if 6 in gps_data:
                    alt_value = gps_data[6]
                    try:
                        if isinstance(alt_value, tuple):
                            alt_value = alt_value[0]
                        gps_info['altitude'] = float(alt_value)
                        print(f"  Altitude extraite: {gps_info['altitude']}")
                    except Exception as e:
                        print(f"  ❌ Erreur conversion altitude: {alt_value} - {e}")

        except Exception as e:
            print(f"❌ Erreur extraction GPS: {e}")

        return gps_info

    def extract_gps_exifread(self, image_path: Path) -> Dict:
        """Extrait les infos GPS avec exifread (méthode alternative)"""
        gps_info = {'latitude': None, 'longitude': None, 'altitude': None}

        try:
            with open(image_path, 'rb') as f:
                tags = exifread.process_file(f)

                if 'GPS GPSLatitude' in tags and 'GPS GPSLatitudeRef' in tags:
                    lat = tags['GPS GPSLatitude']
                    lat_ref = tags['GPS GPSLatitudeRef']
                    lat_value = self._convert_dms_to_decimal(lat.values, str(lat_ref))
                    gps_info['latitude'] = lat_value

                if 'GPS GPSLongitude' in tags and 'GPS GPSLongitudeRef' in tags:
                    lon = tags['GPS GPSLongitude']
                    lon_ref = tags['GPS GPSLongitudeRef']
                    lon_value = self._convert_dms_to_decimal(lon.values, str(lon_ref))
                    gps_info['longitude'] = lon_value

                if 'GPS GPSAltitude' in tags:
                    alt = tags['GPS GPSAltitude']
                    gps_info['altitude'] = float(alt.values[0])

        except Exception as e:
            print(f"❌ Erreur GPS exifread: {e}")

        return gps_info

    def _convert_dms_to_decimal(self, dms, ref):
        """Convertit DMS (Degrés, Minutes, Secondes) en décimal"""
        try:
            degrees = dms[0].num / dms[0].den
            minutes = dms[1].num / dms[1].den
            seconds = dms[2].num / dms[2].den

            decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)

            if ref in ['S', 'W']:
                decimal = -decimal

            return decimal
        except Exception as e:
            print(f"❌ Erreur conversion DMS: {e}")
            return None

    def process_single_image(self, image_path: Path) -> Dict:
        """Traite une seule image et extrait toutes les métadonnées"""
        metadata = {col: None for col in self.required_columns}
        metadata['chemin'] = str(image_path)
        metadata['filename'] = image_path.name

        print(f"  Traitement de {image_path.name}...")

        exif_pil = self.extract_exif_pil(image_path)
        exif_exifread = self.extract_exif_exifread(image_path)

        all_exif = {**exif_pil, **exif_exifread}

        gps_info = self.extract_gps_info(exif_pil)
        if gps_info['latitude'] is None:
            gps_info = self.extract_gps_exifread(image_path)

        metadata.update(gps_info)

        mapping = {
            'Make': 'Image Make',
            'Model': 'Image Model',
            'Software': 'Image Software',
            'DateTimeOriginal': 'EXIF DateTimeOriginal',
            'FocalLength': 'EXIF FocalLength',
            'FNumber': 'EXIF FNumber',
            'ExposureTime': 'EXIF ExposureTime',
            'ISOSpeedRatings': 'EXIF ISOSpeedRatings',
            'WhiteBalance': 'EXIF WhiteBalance',
            'ExifImageWidth': 'EXIF ExifImageWidth',
            'ExifImageHeight': 'EXIF ExifImageHeight',
            'LensModel': 'EXIF LensModel',
            'Orientation': 'Orientation'
        }

        for df_col, exif_field in mapping.items():
            if exif_field in all_exif:
                value = all_exif[exif_field]
                if isinstance(value, Fraction):
                    metadata[df_col] = float(value)
                else:
                    metadata[df_col] = value

        metadata['status'] = 'success' if gps_info['latitude'] is not None else 'no_gps'
        metadata['timestamp'] = metadata.get('DateTimeOriginal')

        print(f"  ✅ {image_path.name} - GPS: {gps_info['latitude'] is not None}")

        return metadata

    def process_image_folder(self, image_dir: str, output_csv: str = "metadata_images.csv") -> pd.DataFrame:
        """Traite tous les images d'un dossier et génère un CSV"""
        image_path = Path(image_dir)

        images = []
        for ext in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
            images.extend(image_path.glob(ext))

        images = list(set(images))

        print(f"📸 Traitement de {len(images)} images...")

        all_metadata = []
        for i, img_path in enumerate(images):
            print(f"🔄 {i + 1}/{len(images)}")
            try:
                metadata = self.process_single_image(img_path)
                all_metadata.append(metadata)
            except Exception as e:
                print(f"❌ Erreur traitement {img_path.name}: {e}")
                error_metadata = {col: None for col in self.required_columns}
                error_metadata['chemin'] = str(img_path)
                error_metadata['filename'] = img_path.name
                error_metadata['status'] = 'error'
                all_metadata.append(error_metadata)

        df = pd.DataFrame(all_metadata, columns=self.required_columns)

        df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"✅ Métadonnées sauvegardées dans: {output_csv}")

        gps_count = df['latitude'].notna().sum()
        success_count = (df['status'] == 'success').sum()
        print(f"📊 Statistiques:")
        print(f"   - Images avec GPS: {gps_count}/{len(df)}")
        print(f"   - Traitement réussi: {success_count}/{len(df)}")

        return df
# metadata_extractor.py (Vérifiez que cette méthode est présente dans la classe MetadataExtractor)

    def process_images_in_dir(self, image_dir: Path, output_csv: Path) -> pd.DataFrame:
        """Traite tous les images d'un dossier et génère un CSV"""
        image_path = Path(image_dir)

        images = []
        for ext in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
            images.extend(image_path.glob(ext))

        images = list(set(images))

        print(f"📸 Traitement de {len(images)} images...")

        all_metadata = []
        for i, img_path in enumerate(images):
            print(f"🔄 {i + 1}/{len(images)}")
            try:
                metadata = self.process_single_image(img_path)
                all_metadata.append(metadata)
            except Exception as e:
                print(f"❌ Erreur traitement {img_path.name}: {e}")
                error_metadata = {col: None for col in self.required_columns}
                error_metadata['chemin'] = str(img_path)
                error_metadata['filename'] = img_path.name
                error_metadata['status'] = 'error'
                all_metadata.append(error_metadata)

        df = pd.DataFrame(all_metadata, columns=self.required_columns)

        df.to_csv(output_csv, index=False, encoding='utf-8')
        print(f"✅ Métadonnées sauvegardées dans: {output_csv}")

        gps_count = df['latitude'].notna().sum()
        success_count = df[df['status'] == 'success'].shape[0]
        print(f"Statistiques : {success_count} images traitées, {gps_count} images avec GPS.")

        return df
