# ortho_generator.py
# Génération Orthophoto + DEM depuis un nuage dense COLMAP
# Version STABLE – Drone / Agriculture / CPU

from pathlib import Path
import numpy as np
import math
import logging
import traceback
from typing import Optional, Tuple, Dict, Any

from scipy import ndimage

import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS

# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ORTHO")


# ---------------------------------------------------------------------
# CLASSE PRINCIPALE
# ---------------------------------------------------------------------
class OrthoGenerator:
    """
    Génère une orthophoto et un DEM à partir d'un nuage dense (COLMAP fused.ply)
    Implémentation robuste Rasterio (sans GDAL direct).
    """

    def __init__(
        self,
        points_3d: np.ndarray,
        colors: np.ndarray,
        output_dir: str,
        crs: str = "EPSG:32631"
    ):
        self.points_3d = points_3d.astype(np.float32)

        if colors is not None and colors.size > 0:
            if colors.max() <= 1.0:
                self.colors = (colors * 255).astype(np.uint8)
            else:
                self.colors = colors.astype(np.uint8)
        else:
            self.colors = None

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.crs = CRS.from_string(crs)

    # -----------------------------------------------------------------
    # BOUNDS
    # -----------------------------------------------------------------
    def _get_bounds(self, pts: np.ndarray) -> Dict[str, float]:
        return {
            "min_x": float(np.min(pts[:, 0])),
            "max_x": float(np.max(pts[:, 0])),
            "min_y": float(np.min(pts[:, 1])),
            "max_y": float(np.max(pts[:, 1])),
            "min_z": float(np.min(pts[:, 2])),
            "max_z": float(np.max(pts[:, 2])),
        }

    # -----------------------------------------------------------------
    # TRANSFORM
    # -----------------------------------------------------------------
    def _compute_transform(self, bounds: Dict[str, float], res: float):
        width = int(np.ceil((bounds["max_x"] - bounds["min_x"]) / res))
        height = int(np.ceil((bounds["max_y"] - bounds["min_y"]) / res))
        transform = from_origin(
            bounds["min_x"],
            bounds["max_y"],
            res,
            res
        )
        return transform, width, height

    # -----------------------------------------------------------------
    # RASTERISATION
    # -----------------------------------------------------------------
    def _rasterize(
        self,
        bounds: Dict[str, float],
        width: int,
        height: int,
        res: float
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:

        if self.points_3d is None or self.points_3d.size == 0:
            logger.error("❌ Nuage de points vide")
            return None, None

        ortho_sum = np.zeros((height, width, 3), dtype=np.float32)
        count = np.zeros((height, width), dtype=np.uint16)
        dem = np.full((height, width), np.nan, dtype=np.float32)

        xs = ((self.points_3d[:, 0] - bounds["min_x"]) / res).astype(np.int32)
        ys = ((bounds["max_y"] - self.points_3d[:, 1]) / res).astype(np.int32)
        zs = self.points_3d[:, 2]

        valid = (
            (xs >= 0) & (xs < width) &
            (ys >= 0) & (ys < height)
        )

        xs = xs[valid]
        ys = ys[valid]
        zs = zs[valid]
        cols = self.colors[valid] if self.colors is not None else None

        if xs.size == 0:
            logger.error("❌ Aucun point valide pour rasterisation")
            return None, None

        if cols is not None:
            np.add.at(ortho_sum, (ys, xs), cols)
            np.add.at(count, (ys, xs), 1)

        for x, y, z in zip(xs, ys, zs):
            if np.isnan(dem[y, x]) or z > dem[y, x]:
                dem[y, x] = z

        # ORTHO
        ortho = None
        if cols is not None:
            ortho = np.full((height, width, 3), 255, dtype=np.uint8)
            mask = count > 0
            ortho[mask] = (ortho_sum[mask] / count[mask, None]).astype(np.uint8)

        # DEM – nettoyage sécurisé
        if not np.isnan(dem).all():
            dem = ndimage.generic_filter(
                dem,
                function=np.nanmean,
                size=3,
                mode="nearest"
            )
        else:
            dem = None

        return ortho, dem

    # -----------------------------------------------------------------
    # SAUVEGARDE GEOTIFF
    # -----------------------------------------------------------------
    def _save_geotiff(
        self,
        data: np.ndarray,
        transform,
        path: Path,
        nodata: Optional[float] = None
    ) -> bool:

        try:
            if data.ndim == 3:
                data = data.transpose(2, 0, 1)
                count = data.shape[0]
            else:
                data = data[np.newaxis, :, :]
                count = 1

            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=data.shape[1],
                width=data.shape[2],
                count=count,
                dtype=data.dtype,
                crs=self.crs,
                transform=transform,
                nodata=nodata,
                compress="lzw"
            ) as dst:
                dst.write(data)

            logger.info(f"✅ GeoTIFF écrit : {path.name}")
            return True

        except Exception as e:
            logger.error(f"❌ Erreur GeoTIFF : {e}")
            logger.error(traceback.format_exc())
            return False

    # -----------------------------------------------------------------
    # PIPELINE PRINCIPAL
    # -----------------------------------------------------------------
    def generate_products(
        self,
        ortho_res: float,
        dem_res: float
    ) -> Tuple[Optional[Path], Optional[Path]]:

        if self.points_3d is None or self.points_3d.size == 0:
            logger.error("❌ Aucun point 3D – arrêt")
            return None, None

        bounds = self._get_bounds(self.points_3d)

        ortho_transform, w, h = self._compute_transform(bounds, ortho_res)
        dem_transform, _, _ = self._compute_transform(bounds, dem_res)

        ortho_img, dem_img = self._rasterize(bounds, w, h, ortho_res)

        ortho_path = None
        dem_path = None

        if ortho_img is not None:
            ortho_path = self.output_dir / "orthophoto.tif"
            self._save_geotiff(ortho_img, ortho_transform, ortho_path)

        if dem_img is not None and not np.isnan(dem_img).all():
            dem_path = self.output_dir / "dem.tif"
            self._save_geotiff(
                dem_img.astype(np.float32),
                dem_transform,
                dem_path,
                nodata=np.nan
            )
        else:
            logger.warning("⚠️ DEM non généré")

        return ortho_path, dem_path
