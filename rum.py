import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
import cv2
import os

# =========================
# PARAMÈTRES GLOBAUX
# =========================
INPUT_PCD = "mvs/scene_dense.ply"
OUTPUT_TIF = "prod.tif"

RESOLUTION = 0.02  # m/pixel (5 cm)
CRS_UTM = "EPSG:32631"  # À adapter selon la zone
def generate_orthophoto_from_pointcloud(pcd_path, output_tif, resolution, crs):
    """
    Génération d'une orthophoto géoréférencée
    à partir d'un nuage de points dense coloré.
    Méthode: projection orthogonale + z-buffer.
    """

    print("📥 Chargement du nuage de points...")
    pcd = o3d.io.read_point_cloud(pcd_path)

    if not pcd.has_colors():
        raise ValueError("Le nuage doit contenir des couleurs RGB")

    # Downsampling contrôlé (lié à la résolution cible)
    pcd = pcd.voxel_down_sample(voxel_size=resolution / 2)

    points = np.asarray(pcd.points)
    colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)

    # Filtrage des outliers en altitude
    z = points[:, 2]
    mask = np.abs(z - np.mean(z)) < 3 * np.std(z)
    points = points[mask]
    colors = colors[mask]

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r, g, b = colors[:, 0], colors[:, 1], colors[:, 2]

    # Étendue spatiale
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    print(f"🖼️ Dimensions orthophoto: {width} x {height}")

    # Buffers
    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    ortho_r = np.zeros((height, width), dtype=np.uint8)
    ortho_g = np.zeros((height, width), dtype=np.uint8)
    ortho_b = np.zeros((height, width), dtype=np.uint8)

    # Projection orthogonale
    xi = ((x - xmin) / resolution).astype(int)
    yi = ((ymax - y) / resolution).astype(int)

    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)

    for x_idx, y_idx, zi, ri, gi, bi in zip(
        xi[valid], yi[valid], z[valid],
        r[valid], g[valid], b[valid]
    ):
        if zi > depth_buffer[y_idx, x_idx]:
            depth_buffer[y_idx, x_idx] = zi
            ortho_r[y_idx, x_idx] = ri
            ortho_g[y_idx, x_idx] = gi
            ortho_b[y_idx, x_idx] = bi

    orthophoto = np.stack([ortho_r, ortho_g, ortho_b], axis=0)

    # Géoréférencement
    transform = from_origin(xmin, ymax, resolution, resolution)

    print("💾 Écriture du GeoTIFF...")
    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype=np.uint8,
        crs=crs,
        transform=transform,
        compress="lzw"
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto générée : {output_tif}")
def postprocess_orthophoto(tif_path):
    with rasterio.open(tif_path) as src:
        data = src.read()
        meta = src.meta

    for i in range(3):
        data[i] = cv2.medianBlur(data[i], 3)

    with rasterio.open(tif_path, "w", **meta) as dst:
        dst.write(data)

    print("✨ Post-traitement appliqué")
def main():
    if not os.path.exists(INPUT_PCD):
        raise FileNotFoundError("Nuage de points introuvable")

    generate_orthophoto_from_pointcloud(
        INPUT_PCD,
        OUTPUT_TIF,
        RESOLUTION,
        CRS_UTM
    )

    postprocess_orthophoto(OUTPUT_TIF)

    # Preview JPG
    with rasterio.open(OUTPUT_TIF) as src:
        img = np.transpose(src.read(), (1, 2, 0))
        cv2.imwrite(
            OUTPUT_TIF.replace(".tif", "_preview.jpg"),
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        )

    print("🎉 Pipeline terminé avec succès")


if __name__ == "__main__":
    main()
