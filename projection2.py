import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
import os

# =========================
# PARAMÈTRES
# =========================
INPUT_DENSE = "//wsl.localhost/Ubuntu/home/paul/projet_1/scene_dense.ply"
OUTPUT_TIF = "orthophoto_scientifique.tif"
RESOLUTION = 0.05  # m/pixel (5 cm)

# ⚠️ Adapter si nécessaire (UTM 31N = Lomé, Togo)
CRS = "EPSG:32631"  # WGS84 / UTM zone 31N

# =========================
# GÉNÉRATION ORTHOPHOTO SCIENTIFIQUE
# =========================
def generate_scientific_orthophoto(pcd_path, output_tif, resolution):

    print(f"\nChargement du nuage dense : {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)

    if not pcd.has_colors():
        raise ValueError("Le nuage de points doit contenir des couleurs RGB")

    # Downsample léger pour accélérer
    pcd = pcd.voxel_down_sample(voxel_size=resolution / 2)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors).astype(np.float32)  # 0–1

    print(f"Nombre de points après downsample : {len(points):,}")

    # =========================
    # FILTRAGE OUTLIERS ALTITUDE
    # =========================
    z_values = points[:, 2]
    z_mean = np.mean(z_values)
    z_std = np.std(z_values)

    mask = np.abs(z_values - z_mean) < 3 * z_std
    points = points[mask]
    colors = colors[mask]

    print(f"Points après filtrage Z : {len(points):,}")

    # =========================
    # COORDONNÉES
    # =========================
    x = points[:, 0]
    y = points[:, 1]

    r = colors[:, 0]
    g = colors[:, 1]
    b = colors[:, 2]

    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    print(f"Dimensions : {width} x {height} pixels")

    # =========================
    # INITIALISATION GRILLES
    # =========================
    grid_r = np.zeros((height, width), dtype=np.float32)
    grid_g = np.zeros((height, width), dtype=np.float32)
    grid_b = np.zeros((height, width), dtype=np.float32)
    grid_count = np.zeros((height, width), dtype=np.int32)

    # Conversion coordonnées → pixels
    xi = ((x - xmin) / resolution).astype(np.int32)
    yi = ((ymax - y) / resolution).astype(np.int32)

    valid = (
        (xi >= 0) & (xi < width) &
        (yi >= 0) & (yi < height)
    )

    xi = xi[valid]
    yi = yi[valid]
    r = r[valid]
    g = g[valid]
    b = b[valid]

    # =========================
    # ACCUMULATION VECTORIZÉE (TRÈS RAPIDE)
    # =========================
    np.add.at(grid_r, (yi, xi), r)
    np.add.at(grid_g, (yi, xi), g)
    np.add.at(grid_b, (yi, xi), b)
    np.add.at(grid_count, (yi, xi), 1)

    # =========================
    # MOYENNE RADIOMÉTRIQUE
    # =========================
    mask_pixels = grid_count > 0

    grid_r[mask_pixels] /= grid_count[mask_pixels]
    grid_g[mask_pixels] /= grid_count[mask_pixels]
    grid_b[mask_pixels] /= grid_count[mask_pixels]

    # =========================
    # STACK FINAL FLOAT32
    # =========================
    orthophoto = np.stack([grid_r, grid_g, grid_b], axis=0).astype(np.float32)

    # =========================
    # TRANSFORM GEO
    # =========================
    transform = from_origin(xmin, ymax, resolution, resolution)

    # =========================
    # SAUVEGARDE SCIENTIFIQUE
    # =========================
    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype=rasterio.float32,
        crs=CRS,
        transform=transform,
    ) as dst:
        dst.write(orthophoto)

    print("\n✅ Orthophoto scientifique générée avec succès")
    print(f"Fichier : {output_tif}")
    print(f"Résolution : {resolution} m/pixel")
    print("Format : float32 (valeurs 0–1 conservées)")
    print("Aucun filtre ni modification radiométrique appliqué")

    return orthophoto


# =========================
# MAIN
# =========================
def main():

    if not os.path.exists(INPUT_DENSE):
        raise FileNotFoundError("Fichier scene_dense.ply introuvable")

    generate_scientific_orthophoto(
        INPUT_DENSE,
        OUTPUT_TIF,
        RESOLUTION
    )


if __name__ == "__main__":
    main()