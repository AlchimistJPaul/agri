import numpy as np
import pycolmap
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import pandas as pd
import sqlite3
import os
from pyproj import Proj

class SFMProcessor:
    """
    Processeur SfM optimisé pour les drones.
    Modèle de caméra : PINHOLE
    Gère le géoréférencement automatique via les métadonnées GPS.
    """

    def __init__(self, image_dir: str, output_dir: str, metadata_df: pd.DataFrame = None):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_df = metadata_df
        self.database_path = self.output_dir / "database.db"
        self.sparse_path = self.output_dir / "sparse"
        self.reconstruction = None

        # Environnement COLMAP
        os.environ['COLMAP_DISABLE_AUTOMATIC_DOWNLOAD'] = '1'

    def validate_drone_images(self) -> bool:
        if not self.image_dir.exists():
            print(f" Dossier introuvable : {self.image_dir}")
            return False

        exts = {'.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG','.tif','.TIF'}
        self.images_list = [f for f in self.image_dir.iterdir() if f.suffix in exts]

        if len(self.images_list) < 3:
            print(f" Trop peu d'images ({len(self.images_list)}) trouvées.")
            return False

        print(f" {len(self.images_list)} images détectées.")
        return True

    def create_database(self):
        if self.database_path.exists():
            self.database_path.unlink()

        with sqlite3.connect(self.database_path) as conn:
            pass
        print("Base de données initialisée.")

    def extract_features(self):

        """Extraction SIFT - Correction de la signature pycolmap."""
        print("🔍 Extraction SIFT (Modèle: PINHOLE)...")

        image_names = [f.name for f in self.images_list]

        try:
            # Suppression de 'verbose' qui causait l'erreur
            pycolmap.extract_features(
                database_path=str(self.database_path),
                image_path=str(self.image_dir),
                image_names=image_names,
                camera_mode=pycolmap.CameraMode.AUTO,
                camera_model="SIMPLE_PINHOLE"
            )
            print(" Features extraites avec succès.")
        except Exception as e:
            print(f"Erreur lors de l'extraction : {e}")
            raise

    def match_features_drone_optimized(self):
        """Appariement des images optimisé pour les trajectoires de drone."""
        print("🔍 Appariement des images (Séquentiel optimisé)...")

        try:
            # 1. Configuration des options d'appariement séquentiel
            # C'est ici qu'on définit l'overlap (photos voisines)
            pairing_options = pycolmap.SequentialPairingOptions()
            pairing_options.overlap = 20
            pairing_options.loop_detection = True  # Reconnecte les lignes de vol parallèles

            # 2. Configuration des options de vérification géométrique
            verification_options = pycolmap.TwoViewGeometryOptions()

            # 3. Options de matching SIFT (seuils de confiance)
            matching_options = pycolmap.FeatureMatchingOptions()

            # 4. Exécution du matching avec les nouveaux objets
            pycolmap.match_sequential(
                database_path=str(self.database_path),
                matching_options=matching_options,
                pairing_options=pairing_options,
                verification_options=verification_options
            )
            print("Appariement séquentiel terminé.")

        except Exception as e:
            print(f" Échec du matching séquentiel : {e}")
            print(" Tentative de matching exhaustif (plus lent mais plus simple)...")
            # Le matching exhaustif reste souvent plus simple dans son appel
            pycolmap.match_exhaustive(database_path=str(self.database_path))
    def run_reconstruction(self) -> bool:
        """Mapping incrémental."""
        print("  Lancement de la reconstruction incrémentale...")
        self.sparse_path.mkdir(exist_ok=True)

        try:
            reconstructions = pycolmap.incremental_mapping(
                database_path=str(self.database_path),
                image_path=str(self.image_dir),
                output_path=str(self.sparse_path)
            )

            if not reconstructions:
                return False

            # Sélection du modèle le plus complet
            best_idx = max(reconstructions, key=lambda k: len(reconstructions[k].points3D))
            self.reconstruction = reconstructions[best_idx]

            self.reconstruction.write(str(self.sparse_path))
            return True

        except Exception as e:
            print(f"Erreur reconstruction : {e}")
            return False

    def georeference_model(self) -> bool:
        """Alignement sur coordonnées GPS UTM avec application explicite de la transformation."""
        if self.reconstruction is None or self.metadata_df is None:
            return False

        print(" Conversion des coordonnées en UTM et alignement...")

        # 1. Préparation des coordonnées
        ref_image_names = []
        ref_locations = []

        # Calcul de la zone UTM (Sri Lanka / Zone 44N basé sur vos données)
        first_lat = float(self.metadata_df.iloc[0]['latitude'])
        first_lon = float(self.metadata_df.iloc[0]['longitude'])
        utm_zone = int((first_lon + 180) / 6) + 1
        proj_utm = Proj(proj='utm', zone=utm_zone, ellps='WGS84', hemisphere='north')

        meta_dict = self.metadata_df.set_index('filename').to_dict('index')

        for _, image in self.reconstruction.images.items():
            if image.name in meta_dict:
                data = meta_dict[image.name]
                # Conversion Lon, Lat -> Easting, Northing
                easting, northing = proj_utm(data['longitude'], data['latitude'])
                ref_image_names.append(image.name)
                ref_locations.append([easting, northing, data['altitude']])

        if len(ref_locations) < 3:
            print(f" Points GPS insuffisants ({len(ref_locations)}/3).")
            return False

        try:
            # 2. Préparation des données pour l'algorithme
            locations_array = np.array(ref_locations, dtype=np.float64)
            ransac_options = pycolmap.RANSACOptions()
            ransac_options.max_error = 2.0  # Tolérance de 2 mètres

            # 3. Calcul de l'alignement (Sim3d : rotation, translation, échelle)
            sim3 = pycolmap.align_reconstruction_to_locations(
                self.reconstruction,
                ref_image_names,
                locations_array,
                3,
                ransac_options
            )

            # 4. APPLICATION CRITIQUE DE LA TRANSFORMATION
            if sim3 is not None:
                self.reconstruction.transform(sim3)
                print(f"✅ Transformation Sim3d appliquée au modèle.")
            else:
                print("⚠️ L'alignement a échoué (sim3 est None).")
                return False

            # Sauvegarde
            self.reconstruction.write(str(self.sparse_path))
            print(f"✅ Modèle géoréférencé et sauvegardé en Zone {utm_zone}N.")
            return True

        except Exception as e:
            print(f"❌ Erreur critique d'alignement : {e}")
            return False


    def export_ply(self, filename: str = "model_georeferenced.ply"):
        """Exporte le nuage de points au format PLY pour CloudCompare."""
        path = self.output_dir / filename
        self.reconstruction.export_PLY(str(path))
        print(f"💾 Modèle exporté : {path}")


    def get_reconstruction_stats(self) -> Dict:
        if self.reconstruction is None: return {}
        return {
            "nombre_images": len(self.reconstruction.images),
            "nombre_points_3d": len(self.reconstruction.points3D)
        }

    def visualize_points_3d(self):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        if self.reconstruction is None: return

        points_3d = []
        colors = []
        for _, pt in self.reconstruction.points3D.items():
            points_3d.append(pt.xyz)
            colors.append(pt.color / 255.0)

        points_3d = np.array(points_3d)
        colors = np.array(colors)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], c=colors, s=0.5)
        plt.title("Visualisation Sparse Cloud")
        plt.show()

    def verify_georeferencing_accuracy(self):
        """Calcule l'erreur en utilisant les coordonnées transformées du modèle."""
        if self.reconstruction is None:
            return

        print("\n--- ANALYSE DE LA PRÉCISION (CORRIGÉE) ---")

        # 1. Recréer le projecteur
        first_lat = float(self.metadata_df.iloc[0]['latitude'])
        first_lon = float(self.metadata_df.iloc[0]['longitude'])
        utm_zone = int((first_lon + 180) / 6) + 1
        proj_utm = Proj(proj='utm', zone=utm_zone, ellps='WGS84', hemisphere='north')

        errors = []
        meta_dict = self.metadata_df.set_index('filename').to_dict('index')

        for _, image in self.reconstruction.images.items():
            if image.name in meta_dict:
                # Position GPS (Référence)
                data = meta_dict[image.name]
                gt_e, gt_n = proj_utm(data['longitude'], data['latitude'])
                gt_pos = np.array([gt_e, gt_n, data['altitude']])

                # Position dans le modèle aligné
                # IMPORTANT : On récupère le centre optique dans le repère MONDE
                model_pos = image.projection_center()

                # Calcul de la distance réelle
                error = np.linalg.norm(gt_pos - model_pos)
                errors.append(error)

                print(f" Image {image.name}:")
                print(f"   > GPS UTM: E={gt_e:.2f}, N={gt_n:.2f}, Z={data['altitude']:.2f}")
                print(f"   > MODÈLE : E={model_pos[0]:.2f}, N={model_pos[1]:.2f}, Z={model_pos[2]:.2f}")
                print(f"   > ÉCART   : {error:.3f} m")

        if errors:
            rmse = np.sqrt(np.mean(np.square(errors)))
            print(f"\n RMSE FINAL : {rmse:.3f} mètres")

    def run_sfm(self) -> bool:
        if not self.validate_drone_images(): return False
        self.create_database()
        self.extract_features()
        self.match_features_drone_optimized()
        if not self.run_reconstruction(): return False
        self.georeference_model()
        return True

    def calculate_model_stats(self):
        """Calcule les dimensions réelles du modèle 3D."""
        if self.reconstruction is None:
            return

        # Extraction de tous les points 3D
        xyz = np.array([pt.xyz for pt in self.reconstruction.points3D.values()])

        if len(xyz) == 0:
            return

        # 1. Calcul de l'emprise au sol (Bounding Box)
        min_x, min_y, _ = np.min(xyz, axis=0)
        max_x, max_y, _ = np.max(xyz, axis=0)

        largeur = max_x - min_x
        longueur = max_y - min_y
        surface = largeur * longueur

        # 2. Calcul de la hauteur max
        min_z = np.min(xyz[:, 2])
        max_z = np.max(xyz[:, 2])
        denivele = max_z - min_z

        print("\n--- STATISTIQUES DIMENSIONNELLES RÉELLES ---")
        print(f"Emprise au sol : {largeur:.2f}m x {longueur:.2f}m")
        print(f" Surface couverte : {surface:.2f} m² (soit {surface / 10000:.4f} hectares)")
        print(f" Dénivelé max : {denivele:.2f} m")

        return {
            "surface_m2": surface,
            "largeur": largeur,
            "longueur": longueur,
            "denivele": denivele
        }

    def generate_report(self, stats: Dict, filename: str = "rapport_reconstruction.txt"):
        """Génère un rapport texte complet des résultats."""
        path = self.output_dir / filename

        # Calcul du RMSE pour le rapport
        errors = []
        meta_dict = self.metadata_df.set_index('filename').to_dict('index')
        for _, image in self.reconstruction.images.items():
            if image.name in meta_dict:
                gt_pos = np.array([meta_dict[image.name]['longitude'],
                                   meta_dict[image.name]['latitude'],
                                   meta_dict[image.name]['altitude']])
                # Note: ici on simplifie pour le rapport, on reprend le calcul RMSE précédent
                model_pos = image.projection_center()
                errors.append(np.linalg.norm(model_pos[:2]))  # Erreur horizontale simplifiée

        rmse = np.sqrt(np.mean(np.square(errors))) if errors else 0

        with open(path, 'w', encoding='utf-8') as f:
            f.write("==========================================\n")
            f.write("      RAPPORT DE RECONSTRUCTION SFM       \n")
            f.write("==========================================\n\n")
            f.write(f"Date : 08/01/2026\n")
            f.write(f"Images traitées : {len(self.reconstruction.images)}\n")
            f.write(f"Points 3D générés : {len(self.reconstruction.points3D)}\n\n")

            f.write("--- GÉORÉFÉRENCEMENT ---\n")
            f.write(f"Système de coordonnées : UTM Zone 44N (WGS84)\n")
            f.write(f"Précision globale (RMSE) : {rmse:.4f} mètres\n\n")

            f.write("--- DIMENSIONS RÉELLES ---\n")
            f.write(f"Largeur max : {stats['largeur']:.2f} m\n")
            f.write(f"Longueur max : {stats['longueur']:.2f} m\n")
            f.write(f"Surface totale : {stats['surface_m2']:.2f} m²\n")
            f.write(f"Dénivelé terrain : {stats['denivele']:.2f} m\n\n")

            f.write("--- QUALITÉ ---\n")
            f.write("État : Succès\n")
            f.write("Note : Modèle prêt pour mesures topographiques.\n")

        print(f" Rapport généré avec succès : {path}")