import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
import cv2
import os

# =========================
# PARAMÈTRES
# =========================
INPUT_MESH  = "//wsl.localhost/Ubuntu/home/paul/Multispectralmission/scene_dense_texture.ply"
INPUT_DENSE = "//wsl.localhost/Ubuntu/home/paul/Multispectralmission/scene_dense.ply"
OUTPUT_TIF  = "orthophoto_finale7.tif"

RESOLUTION = 0.02          # m/pixel (2 cm)
UTM_ZONE   = 31
UTM_NORTH  = True


# =========================
# UTILITAIRE — CRS dynamique
# =========================
def build_crs(zone: int, north: bool) -> str:
    hemisphere = "north" if north else "south"
    return (
        f"+proj=utm +zone={zone} +{'datum=WGS84' if north else 'south'} "
        f"+ellps=WGS84 +units=m +no_defs"
    )


# =========================
# UTILITAIRE — Masque de bord propre
# FIX : Génère un masque convexe érodé pour éviter les artefacts de bord
# lors de l'inpainting. Les pixels hors zone sont mis à NoData (0).
# =========================
def build_clean_mask(valid_mask: np.ndarray, erode_px: int = 20) -> np.ndarray:
    """
    À partir du masque binaire des pixels valides (1 = données, 0 = trou),
    retourne un masque érodé et fermé morphologiquement qui délimite
    proprement la zone de vol — sans les franges de bord instables.
    """
    m = (valid_mask * 255).astype(np.uint8)

    # Fermeture pour boucher les petits trous internes
    kernel_close = np.ones((15, 15), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # Érosion pour reculer le bord (élimine les pixels de périphérie mal échantillonnés)
    kernel_erode = np.ones((erode_px, erode_px), np.uint8)
    m = cv2.erode(m, kernel_erode, iterations=2)

    return (m > 0).astype(np.uint8)


# =========================
# OPTION 1 : ORTHOPHOTO À PARTIR DU NUAGE DENSE
# CORRECTIONS :
#   [1] zbuffer séparé (depth_buffer float, indépendant du comptage)
#   [2] projection vectorisée NumPy (suppression de la boucle Python)
#   [3] inpainting via cv2.inpaint() TELEA — uniquement dans la ROI interne
#   [4] masque de bord érodé : les zones de périphérie instables sont
#       exclues de l'inpainting ET mises à 0 (NoData) dans le résultat final
#   [5] nodata=0 déclaré dans le GeoTIFF → bords transparents dans QGIS
# =========================
def generate_ortho_from_pointcloud(pcd_path: str, output_tif: str, resolution: float) -> np.ndarray:
    print(f"Chargement du nuage dense : {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)

    if not pcd.has_colors():
        raise ValueError("Le nuage de points n'est pas coloré (RGB requis).")

    pcd = pcd.voxel_down_sample(voxel_size=resolution / 2)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # ── Filtrage outliers Z (±3σ) ──────────────────────────────────────────
    z_vals = points[:, 2]
    mask_z = np.abs(z_vals - z_vals.mean()) < 3 * z_vals.std()
    points = points[mask_z]
    colors = colors[mask_z]

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = (colors[:, 0] * 255).astype(np.uint8)
    g = (colors[:, 1] * 255).astype(np.uint8)
    b = (colors[:, 2] * 255).astype(np.uint8)

    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    width  = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1
    print(f"Dimensions raster : {width} × {height} pixels")

    xi = ((x - xmin) / resolution).astype(np.int32)
    yi = ((ymax - y) / resolution).astype(np.int32)

    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    xi, yi, r, g, b, z = xi[valid], yi[valid], r[valid], g[valid], b[valid], z[valid]

    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    grid_r = np.zeros((height, width), dtype=np.float32)
    grid_g = np.zeros((height, width), dtype=np.float32)
    grid_b = np.zeros((height, width), dtype=np.float32)

    order = np.argsort(z)
    xi, yi = xi[order], yi[order]
    r, g, b, z = r[order], g[order], b[order], z[order]

    np.maximum.at(depth_buffer, (yi, xi), z)

    winner = depth_buffer[yi, xi] == z
    xi_w, yi_w = xi[winner], yi[winner]
    np.add.at(grid_r, (yi_w, xi_w), r[winner].astype(np.float32))
    np.add.at(grid_g, (yi_w, xi_w), g[winner].astype(np.float32))
    np.add.at(grid_b, (yi_w, xi_w), b[winner].astype(np.float32))

    # ── Masque brut des pixels ayant reçu des données ─────────────────────
    valid_mask = np.isfinite(depth_buffer).astype(np.uint8)   # 1 = rempli

    # ── FIX [4] : masque propre érodé — exclut les bords instables ────────
    clean_mask = build_clean_mask(valid_mask, erode_px=20)

    # L'inpainting ne doit combler que les trous INTERNES à la zone propre,
    # pas propager les couleurs vers l'extérieur des bords.
    # inpaint_mask = 1 là où il faut remplir (trou interne à clean_mask)
    inpaint_mask = ((1 - valid_mask) & clean_mask).astype(np.uint8)

    def inpaint_channel(arr: np.ndarray) -> np.ndarray:
        img = np.clip(arr, 0, 255).astype(np.uint8)
        result = cv2.inpaint(img, inpaint_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
        # FIX [4] : forcer à 0 tout pixel hors zone propre → NoData propre
        result[clean_mask == 0] = 0
        return result

    ch_r = inpaint_channel(grid_r)
    ch_g = inpaint_channel(grid_g)
    ch_b = inpaint_channel(grid_b)

    orthophoto = np.stack([ch_r, ch_g, ch_b], axis=0)   # (3, H, W)

    crs_str   = build_crs(UTM_ZONE, UTM_NORTH)
    transform = from_origin(xmin, ymax, resolution, resolution)

    # FIX [5] : nodata=0 → les bords noirs sont transparents dans QGIS/ArcGIS
    with rasterio.open(
        output_tif, "w",
        driver="GTiff",
        height=height, width=width,
        count=3, dtype=np.uint8,
        crs=crs_str,
        transform=transform,
        compress="lzw",
        nodata=0,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto générée : {output_tif}")
    return orthophoto


# =========================
# OPTION 2 : ORTHOPHOTO À PARTIR DU MAILLAGE TEXTURÉ
# =========================
def generate_ortho_from_mesh(mesh_path: str, output_tif: str, resolution: float) -> np.ndarray:
    print(f"Chargement du maillage : {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.compute_vertex_normals()

    if mesh.has_vertex_colors():
        print("Utilisation des couleurs de vertex.")
        pcd = mesh.sample_points_uniformly(number_of_points=2_000_000)
        return generate_ortho_from_pointcloud.__wrapped__(pcd, output_tif, resolution)

    print("⚠️  Aucune couleur de vertex ni texture UV lue. "
          "Utilisez le nuage dense pour une orthophoto colorée.")

    vertices  = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    xmin, xmax = vertices[:, 0].min(), vertices[:, 0].max()
    ymin, ymax = vertices[:, 1].min(), vertices[:, 1].max()

    width  = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1
    print(f"Dimensions raster (maillage sans couleur) : {width} × {height}")

    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    color_buffer = np.zeros((height, width, 3), dtype=np.uint8)

    max_tri = min(100_000, len(triangles))
    print(f"Projection de {max_tri} triangles (sur {len(triangles)})…")

    for tri in triangles[:max_tri]:
        A, B, C = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        pts = np.array([
            [(A[0] - xmin) / resolution, (ymax - A[1]) / resolution],
            [(B[0] - xmin) / resolution, (ymax - B[1]) / resolution],
            [(C[0] - xmin) / resolution, (ymax - C[1]) / resolution],
        ])
        z_vals = [A[2], B[2], C[2]]

        min_x = max(0, int(pts[:, 0].min()))
        max_x = min(width - 1, int(pts[:, 0].max()))
        min_y = max(0, int(pts[:, 1].min()))
        max_y = min(height - 1, int(pts[:, 1].max()))

        for py in range(min_y, max_y + 1):
            for px in range(min_x, max_x + 1):
                v0 = pts[1] - pts[0]
                v1 = pts[2] - pts[0]
                v2 = np.array([px, py], dtype=float) - pts[0]
                d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
                d20, d21 = v2 @ v0, v2 @ v1
                denom = d00 * d11 - d01 * d01
                if abs(denom) < 1e-10:
                    continue
                u = (d11 * d20 - d01 * d21) / denom
                v = (d00 * d21 - d01 * d20) / denom
                if u >= 0 and v >= 0 and (u + v) <= 1:
                    w = 1 - u - v
                    z_interp = w * z_vals[0] + u * z_vals[1] + v * z_vals[2]
                    if z_interp > depth_buffer[py, px]:
                        depth_buffer[py, px] = z_interp
                        color_buffer[py, px] = 128

    # FIX [4] appliqué aussi au maillage
    valid_mask = np.isfinite(depth_buffer).astype(np.uint8)
    clean_mask = build_clean_mask(valid_mask, erode_px=20)
    for i in range(3):
        color_buffer[:, :, i][clean_mask == 0] = 0

    orthophoto = np.transpose(color_buffer, (2, 0, 1))
    crs_str   = build_crs(UTM_ZONE, UTM_NORTH)
    transform = from_origin(xmin, ymax, resolution, resolution)

    with rasterio.open(
        output_tif, "w",
        driver="GTiff",
        height=height, width=width,
        count=3, dtype=np.uint8,
        crs=crs_str,
        transform=transform,
        compress="lzw",
        nodata=0,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto (maillage sans texture) : {output_tif}")
    return orthophoto


# Décorateur pour permettre l'appel interne depuis generate_ortho_from_mesh
def _wrap(fn):
    def inner(pcd_or_path, output_tif, resolution):
        if isinstance(pcd_or_path, str):
            return fn(pcd_or_path, output_tif, resolution)
        points = np.asarray(pcd_or_path.points)
        colors = np.asarray(pcd_or_path.colors)
        return _process_arrays(points, colors, output_tif, resolution)
    inner.__wrapped__ = fn
    return inner

generate_ortho_from_pointcloud = _wrap(generate_ortho_from_pointcloud)


def _process_arrays(points: np.ndarray, colors: np.ndarray,
                    output_tif: str, resolution: float) -> np.ndarray:
    """Cœur de generate_ortho_from_pointcloud, opère sur des arrays NumPy."""
    z_vals = points[:, 2]
    mask_z = np.abs(z_vals - z_vals.mean()) < 3 * z_vals.std()
    points, colors = points[mask_z], colors[mask_z]

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = (colors[:, 0] * 255).astype(np.uint8)
    g = (colors[:, 1] * 255).astype(np.uint8)
    b = (colors[:, 2] * 255).astype(np.uint8)

    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    width  = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    xi = ((x - xmin) / resolution).astype(np.int32)
    yi = ((ymax - y) / resolution).astype(np.int32)
    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    xi, yi, r, g, b, z = xi[valid], yi[valid], r[valid], g[valid], b[valid], z[valid]

    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    grid_r = np.zeros((height, width), dtype=np.float32)
    grid_g = np.zeros((height, width), dtype=np.float32)
    grid_b = np.zeros((height, width), dtype=np.float32)

    order = np.argsort(z)
    xi, yi, r, g, b, z = xi[order], yi[order], r[order], g[order], b[order], z[order]
    np.maximum.at(depth_buffer, (yi, xi), z)
    winner = depth_buffer[yi, xi] == z
    np.add.at(grid_r, (yi[winner], xi[winner]), r[winner].astype(np.float32))
    np.add.at(grid_g, (yi[winner], xi[winner]), g[winner].astype(np.float32))
    np.add.at(grid_b, (yi[winner], xi[winner]), b[winner].astype(np.float32))

    valid_mask  = np.isfinite(depth_buffer).astype(np.uint8)
    clean_mask  = build_clean_mask(valid_mask, erode_px=20)
    inpaint_mask = ((1 - valid_mask) & clean_mask).astype(np.uint8)

    def inpaint_ch(arr):
        result = cv2.inpaint(np.clip(arr, 0, 255).astype(np.uint8),
                             inpaint_mask, 5, cv2.INPAINT_TELEA)
        result[clean_mask == 0] = 0
        return result

    orthophoto = np.stack([inpaint_ch(grid_r), inpaint_ch(grid_g), inpaint_ch(grid_b)], axis=0)
    transform  = from_origin(xmin, ymax, resolution, resolution)
    crs_str    = build_crs(UTM_ZONE, UTM_NORTH)

    with rasterio.open(output_tif, "w", driver="GTiff",
                       height=height, width=width, count=3, dtype=np.uint8,
                       crs=crs_str, transform=transform, compress="lzw",
                       nodata=0) as dst:
        dst.write(orthophoto)
    return orthophoto


# =========================
# FONCTION PRINCIPALE
# =========================
def main():
    files = {
        "dense.ply":        INPUT_DENSE,
        "mesh_texture.ply": INPUT_MESH,
    }

    for name, path in files.items():
        status = "✓" if os.path.exists(path) else "✗"
        print(f"{status} {name} — {path}")

    available = [(name, path) for name, path in files.items() if os.path.exists(path)]
    if not available:
        raise FileNotFoundError("Aucun fichier d'entrée trouvé.")

    use_dense = any("dense.ply" == name for name, _ in available)
    if use_dense:
        print("\nSource choisie : nuage dense (recommandé)")
        ortho = generate_ortho_from_pointcloud(INPUT_DENSE, OUTPUT_TIF, RESOLUTION)
    else:
        print("\nSource choisie : maillage texturé")
        ortho = generate_ortho_from_mesh(INPUT_MESH, OUTPUT_TIF, RESOLUTION)

    # ── Post-traitement final ──────────────────────────────────────────────
    print("\nPost-traitement (medianBlur)…")
    with rasterio.open(OUTPUT_TIF) as src:
        data      = src.read()
        transform = src.transform
        crs       = src.crs

    # FIX [4] : reconstruire clean_mask depuis les pixels non-NoData pour
    # s'assurer que le medianBlur ne propage pas de valeurs aux bords noirs
    gray = data[0]
    _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    kernel = np.ones((10, 10), np.uint8)
    final_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    final_mask = cv2.erode(final_mask, np.ones((5, 5), np.uint8), iterations=1)

    smoothed = np.stack(
        [cv2.medianBlur(data[i], 3) for i in range(3)],
        axis=0
    )
    # Réappliquer le masque après lissage pour ne pas lisser vers les bords
    for i in range(3):
        smoothed[i][final_mask == 0] = 0

    with rasterio.open(
        OUTPUT_TIF, "w",
        driver="GTiff",
        height=smoothed.shape[1], width=smoothed.shape[2],
        count=3, dtype=np.uint8,
        crs=crs, transform=transform,
        compress="lzw",
        nodata=0,
    ) as dst:
        dst.write(smoothed)

    print(f"\n✅ Orthophoto finale : {OUTPUT_TIF}")
    print(f"   Résolution : {RESOLUTION} m/pixel")
    print(f"   Dimensions : {smoothed.shape[2]} × {smoothed.shape[1]} pixels")
    print(f"   CRS        : UTM zone {UTM_ZONE}{'N' if UTM_NORTH else 'S'}")
    print(f"   NoData     : 0 (bords transparents dans QGIS)")

    # Preview JPG
    preview = OUTPUT_TIF.replace(".tif", "_preview.jpg")
    rgb = np.transpose(smoothed, (1, 2, 0))
    cv2.imwrite(preview, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    print(f"   Preview    : {preview}")


# =========================
# EXÉCUTION
# =========================
if __name__ == "__main__":
    main()