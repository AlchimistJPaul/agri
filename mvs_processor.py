# openmvs_processor.py
from pathlib import Path
import subprocess
import logging
import shutil
import sys


class OpenMVSProcessor:
    """
    Pipeline OpenMVS CPU robuste (Windows / Linux)
    Entrée  : COLMAP sparse/0
    Sortie  : scene_dense.ply
    """

    def __init__(
        self,
        sfm_sparse_dir: Path,
        output_dir: Path,
        max_threads: int = 8
    ):
        self.sfm_sparse_dir = Path(sfm_sparse_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.scene_mvs = self.output_dir / "scene.mvs"
        self.dense_mvs = self.output_dir / "scene_dense.mvs"
        self.dense_ply = self.output_dir / "scene_dense.ply"

        self.max_threads = max_threads

    # ------------------------------------------------------------------
    # UTILITAIRES
    # ------------------------------------------------------------------
    def _check_executable(self, exe_name: str):
        if shutil.which(exe_name) is None:
            raise EnvironmentError(
                f"❌ Exécutable introuvable: {exe_name}\n"
                f"➡ Vérifie qu'il est bien installé et présent dans le PATH."
            )

    def _check_sfm_model(self):
        required = ["cameras.bin", "images.bin", "points3D.bin"]
        missing = [f for f in required if not (self.sfm_sparse_dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"❌ Modèle SfM invalide.\n"
                f"Dossier: {self.sfm_sparse_dir}\n"
                f"Fichiers manquants: {missing}"
            )

    def _run_command(self, cmd: list, step_name: str):
        logging.info(f"▶ {step_name}")
        logging.debug("Commande: " + " ".join(cmd))

        process = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            shell=False
        )

        if process.returncode != 0:
            raise RuntimeError(
                f"❌ Échec OpenMVS ({step_name})\n"
                f"Commande: {' '.join(cmd)}\n"
                f"Sortie:\n{process.stdout}"
            )

        logging.debug(process.stdout)

    # ------------------------------------------------------------------
    # PIPELINE PRINCIPAL
    # ------------------------------------------------------------------
    def run(self) -> Path:
        logging.info("🚀 Démarrage pipeline OpenMVS (CPU)")

        # 1️⃣ Vérifications environnement
        self._check_executable("colmap")
        self._check_executable("DensifyPointCloud")

        self._check_sfm_model()

        # 2️⃣ Conversion COLMAP → OpenMVS
        self._run_command(
            [
                "colmap", "model_converter",
                "--input_path", str(self.sfm_sparse_dir),
                "--output_path", str(self.scene_mvs),
                "--output_type", "MVS"
            ],
            "Conversion COLMAP → OpenMVS"
        )

        if not self.scene_mvs.exists():
            raise RuntimeError("❌ scene.mvs non généré")

        # 3️⃣ Densification CPU OpenMVS
        self._run_command(
            [
                "DensifyPointCloud",
                str(self.scene_mvs),
                "--resolution-level", "1",
                "--number-views", "5",
                "--min-resolution", "640",
                "--max-threads", str(self.max_threads)
            ],
            "Densification nuage dense (CPU)"
        )

        # 4️⃣ Vérification sortie
        if not self.dense_ply.exists():
            raise RuntimeError(
                "❌ Nuage dense non généré (scene_dense.ply absent)"
            )

        logging.info(
            f"✅ OpenMVS terminé avec succès — "
            f"{self.dense_ply.name}"
        )

        return self.dense_ply
