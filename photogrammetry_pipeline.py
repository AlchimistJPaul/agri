# photogrammetry_pipeline.py
import logging
from pathlib import Path
import numpy as np
import open3d as o3d

from sfm_processor import SFMProcessor
from mvs_processor import OpenMVSProcessor
from ortho_generator import OrthoGenerator

# --------------------------------------------------
# Logger
# --------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("PIPELINE")


class PhotogrammetryPipeline:
    """
    Pipeline complet :
    SfM (COLMAP) → MVS (OpenMVS CPU) → Orthophoto & DEM
    """

    def __init__(self, image_dir: str, output_base_dir: str):
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_base_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.sfm_processor = None

    # --------------------------------------------------
    # PIPELINE PRINCIPAL
    # --------------------------------------------------
    def run_full_pipeline_drone(
        self,
        ortho_res: float = 0.05,
        dem_res: float = 0.10,
        crs: str = "EPSG:32631"
    ) -> bool:

        try:
            # --------------------------------------------------
            # 1️⃣ SfM – COLMAP
            # --------------------------------------------------
            logger.info("🚀 ÉTAPE 1 : Reconstruction SfM (COLMAP)")
            sfm_dir = self.output_dir / "sfm_drone"

            self.sfm_processor = SFMProcessor(
                image_dir=str(self.image_dir),
                output_dir=str(sfm_dir)
            )

            if not self.sfm_processor.run_sfm():
                raise RuntimeError("SfM échoué")

            sparse_0 = sfm_dir / "sparse" / "0"
            if not sparse_0.exists():
                raise FileNotFoundError("Modèle SfM sparse/0 introuvable")

            # --------------------------------------------------
            # 2️⃣ MVS – OpenMVS (CPU)
            # --------------------------------------------------
            logger.info("🚀 ÉTAPE 2 : Densification MVS (OpenMVS CPU)")
            openmvs_dir = self.output_dir / "openmvs"

            openmvs = OpenMVSProcessor(
                sfm_sparse_dir=sparse_0,
                output_dir=openmvs_dir,
                max_threads=8
            )

            dense_ply = openmvs.run()

            # --------------------------------------------------
            # 3️⃣ Chargement du nuage dense
            # --------------------------------------------------
            logger.info("📦 Chargement du nuage dense OpenMVS")

            pcd = o3d.io.read_point_cloud(str(dense_ply))
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors)

            if points.size == 0:
                raise RuntimeError("Nuage dense vide")

            logger.info(f"✅ Nuage dense chargé : {len(points)} points")

            # --------------------------------------------------
            # 4️⃣ Orthophoto & DEM
            # --------------------------------------------------
            logger.info("🚀 ÉTAPE 3 : Génération Orthophoto & DEM")

            ortho = OrthoGenerator(
                points_3d=points,
                colors=colors,
                sfm_processor=self.sfm_processor,
                output_dir=str(self.output_dir / "ortho"),
                crs=crs
            )

            ortho_path, dem_path = ortho.generate_products(
                ortho_res=ortho_res,
                dem_res=dem_res
            )

            if not ortho_path and not dem_path:
                raise RuntimeError("Aucun produit raster généré")

            logger.info("🎉 PIPELINE TERMINÉ AVEC SUCCÈS")
            return True

        except Exception as e:
            logger.error(f"❌ ERREUR CRITIQUE PIPELINE : {e}")
            return False
