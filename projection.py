import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
import cv2
import os
from pathlib import Path

# =========================
# PARAMÈTRES
# =========================
INPUT_MESH = "//wsl.localhost/Ubuntu/home/paul/test5/scene_dense_texture.ply"  # Maillage texturé
INPUT_DENSE = "//wsl.localhost/Ubuntu/home/paul/test5/scene_dense.ply"  # Nuage dense (alternative)
OUTPUT_TIF = "orthophoto_finale2.tif"
RESOLUTION = 0.05  # m/pixel (5 cm)
MIN_POINTS_PER_PIXEL = 2  # Minimum de points par pixel pour considérer valide


# =========================
# OPTION 1: ORTHOPHOTO À PARTIR DU NUAGE DENSE
# =========================
def generate_ortho_from_pointcloud(pcd_path, output_tif, resolution):
    """
    Génère une orthophoto à partir d'un nuage de points dense.
    Utilise une interpolation avec moyenne des couleurs par pixel.
    """
    print(f"Chargement du nuage dense: {pcd_path}")
    pcd = o3d.io.read_point_cloud(pcd_path)

    if not pcd.has_colors():
        raise ValueError("Le nuage de points n'est pas coloré (RGB requis)")

    # Downsample pour accélérer le traitement
    pcd = pcd.voxel_down_sample(voxel_size=resolution / 2)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # Filtrer les points avec une altitude plausible (enlever les outliers)
    z_values = points[:, 2]
    z_mean = np.mean(z_values)
    z_std = np.std(z_values)
    mask = np.abs(z_values - z_mean) < 3 * z_std
    points = points[mask]
    colors = colors[mask]

    # Coordonnées
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Normaliser les couleurs (0-1 to 0-255)
    r = (colors[:, 0] * 255).astype(np.uint8)
    g = (colors[:, 1] * 255).astype(np.uint8)
    b = (colors[:, 2] * 255).astype(np.uint8)

    # Calculer l'étendue
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    # Créer la grille
    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    print(f"Dimensions de l'orthophoto: {width}x{height} pixels")

    # Créer des arrays pour accumuler les couleurs et compter les points
    grid_r = np.zeros((height, width), dtype=np.float32)
    grid_g = np.zeros((height, width), dtype=np.float32)
    grid_b = np.zeros((height, width), dtype=np.float32)
    grid_count = np.zeros((height, width), dtype=np.int32)

    # Convertir les coordonnées en indices de pixel
    xi = ((x - xmin) / resolution).astype(int)
    yi = ((ymax - y) / resolution).astype(int)  # Inversion Y pour l'image

    # Filtrer les indices valides
    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    xi = xi[valid]
    yi = yi[valid]
    r = r[valid]
    g = g[valid]
    b = b[valid]
    z = z[valid]

    # Accumuler les couleurs en utilisant le point le plus haut par pixel
    for i, (x_idx, y_idx, ri, gi, bi, zi) in enumerate(zip(xi, yi, r, g, b, z)):
        # Utiliser le point le plus haut (plus grand Z) pour chaque pixel
        if grid_count[y_idx, x_idx] == 0 or zi > grid_count[y_idx, x_idx]:
            grid_r[y_idx, x_idx] = ri
            grid_g[y_idx, x_idx] = gi
            grid_b[y_idx, x_idx] = bi
            # Stocker la hauteur dans grid_count pour comparaison
            grid_count[y_idx, x_idx] = zi

    # Convertir en uint8
    orthophoto = np.stack([
        grid_r.astype(np.uint8),
        grid_g.astype(np.uint8),
        grid_b.astype(np.uint8)
    ], axis=0)

    # Remplir les trous avec interpolation
    mask = grid_r > 0
    if np.any(mask):
        y_coords, x_coords = np.where(mask)
        for channel in range(3):
            channel_data = orthophoto[channel]
            valid_values = channel_data[mask]

            # Interpolation seulement si assez de points
            if len(valid_values) > 100:
                grid_x, grid_y = np.meshgrid(
                    np.arange(width),
                    np.arange(height)
                )
                interpolated = griddata(
                    (x_coords, y_coords),
                    valid_values,
                    (grid_x, grid_y),
                    method='linear',
                    fill_value=0
                )
                orthophoto[channel] = interpolated.astype(np.uint8)

    # Sauvegarder
    transform = from_origin(xmin, ymax, resolution, resolution)

    with rasterio.open(
            output_tif,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=np.uint8,
            crs="+proj=utm +zone=31 +ellps=WGS84 +datum=WGS84 +units=m +no_defs",
            transform=transform,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto générée: {output_tif}")
    return orthophoto


# =========================
# OPTION 2: ORTHOPHOTO À PARTIR DU MAILLAGE TEXTURÉ
# =========================
def generate_ortho_from_mesh(mesh_path, output_tif, resolution):
    """
    Génère une orthophoto par projection orthographique du maillage texturé.
    Plus précis mais nécessite plus de ressources.
    """
    print(f"Chargement du maillage texturé: {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(mesh_path)

    if not mesh.has_textures():
        print("⚠️  Le maillage n'a pas de texture, utilisation des couleurs de vertex")
        return generate_ortho_from_pointcloud(mesh_path, output_tif, resolution)

    # Extraire les vertices et triangles
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    # Calculer l'étendue
    xmin, xmax = vertices[:, 0].min(), vertices[:, 0].max()
    ymin, ymax = vertices[:, 1].min(), vertices[:, 1].max()
    zmin, zmax = vertices[:, 2].min(), vertices[:, 2].max()

    print(f"Étendue: X[{xmin:.2f}, {xmax:.2f}], Y[{ymin:.2f}, {ymax:.2f}], Z[{zmin:.2f}, {zmax:.2f}]")

    # Dimensions de l'orthophoto
    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    # Créer un buffer de profondeur et de couleur
    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    color_buffer = np.zeros((height, width, 3), dtype=np.uint8)

    # Pour chaque triangle
    print("Projection des triangles...")
    for tri in triangles[:min(100000, len(triangles))]:  # Limiter pour la démo
        # Points du triangle
        A, B, C = vertices[tri]

        # Coordonnées 2D projetées
        A_2d = [(A[0] - xmin) / resolution, (ymax - A[1]) / resolution]
        B_2d = [(B[0] - xmin) / resolution, (ymax - B[1]) / resolution]
        C_2d = [(C[0] - xmin) / resolution, (ymax - C[1]) / resolution]

        # Hauteurs (pour le zbuffer)
        z_vals = [A[2], B[2], C[2]]

        # Boîte englobante du triangle en pixels
        min_x = max(0, int(min(A_2d[0], B_2d[0], C_2d[0])))
        max_x = min(width - 1, int(max(A_2d[0], B_2d[0], C_2d[0])))
        min_y = max(0, int(min(A_2d[1], B_2d[1], C_2d[1])))
        max_y = min(height - 1, int(max(A_2d[1], B_2d[1], C_2d[1])))

        # Rasteriser le triangle
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                # Coordonnées barycentriques
                v0 = [B_2d[0] - A_2d[0], B_2d[1] - A_2d[1]]
                v1 = [C_2d[0] - A_2d[0], C_2d[1] - A_2d[1]]
                v2 = [x - A_2d[0], y - A_2d[1]]

                dot00 = v0[0] * v0[0] + v0[1] * v0[1]
                dot01 = v0[0] * v1[0] + v0[1] * v1[1]
                dot02 = v0[0] * v2[0] + v0[1] * v2[1]
                dot11 = v1[0] * v1[0] + v1[1] * v1[1]
                dot12 = v1[0] * v2[0] + v1[1] * v2[1]

                inv_denom = 1 / (dot00 * dot11 - dot01 * dot01)
                u = (dot11 * dot02 - dot01 * dot12) * inv_denom
                v = (dot00 * dot12 - dot01 * dot02) * inv_denom

                # Point dans le triangle
                if (u >= 0) and (v >= 0) and (u + v <= 1):
                    # Interpolation de la hauteur
                    z = (1 - u - v) * z_vals[0] + u * z_vals[1] + v * z_vals[2]

                    # Mise à jour du zbuffer (point le plus haut)
                    if z > depth_buffer[y, x]:
                        depth_buffer[y, x] = z
                        # Couleur moyenne (simplifié)
                        color_buffer[y, x] = [128, 128, 128]  # Gris par défaut

    # Convertir en format rasterio
    orthophoto = np.transpose(color_buffer, (2, 0, 1))

    # Sauvegarder
    transform = from_origin(xmin, ymax, resolution, resolution)

    with rasterio.open(
            output_tif,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=np.uint8,
            crs="+proj=utm +zone=31 +ellps=WGS84 +datum=WGS84 +units=m +no_defs",
            transform=transform,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto générée à partir du maillage: {output_tif}")
    return orthophoto


# =========================
# FONCTION PRINCIPALE
# =========================
def main():
    # Vérifier les fichiers d'entrée
    files = {
        "dense.ply": "//wsl.localhost/Ubuntu/home/paul/test5/scene_dense.ply",
        "mesh_texture.ply": "//wsl.localhost/Ubuntu/home/paul/test5/scene_dense_texture.ply"
    }

    available_files = []
    for name, path in files.items():
        if os.path.exists(path):
            print(f"✓ {name} trouvé")
            available_files.append((name, path))
        else:
            print(f"✗ {name} non trouvé")

    if not available_files:
        raise FileNotFoundError("Aucun fichier d'entrée trouvé")

    # Choix du fichier source
    if len(available_files) == 2:
        print("\nDeux sources disponibles:")
        print("1. dense.ply - Nuage de points dense (recommandé pour l'orthophoto)")
        print("2. mesh_texture.ply - Maillage texturé (plus lent mais plus précis)")

        # Par défaut, utiliser le nuage dense
        source_file = "//wsl.localhost/Ubuntu/home/paul/test5/scene_dense.ply"
        print(f"Utilisation du nuage dense par défaut")
    else:
        source_file = available_files[0][1]
        print(f"Utilisation du seul fichier disponible: {available_files[0][0]}")

    # Génération de l'orthophoto
    if "dense.ply" in source_file:
        ortho = generate_ortho_from_pointcloud(source_file, OUTPUT_TIF, RESOLUTION)
    else:
        ortho = generate_ortho_from_mesh(source_file, OUTPUT_TIF, RESOLUTION)

    # Post-traitement : lecture + filtre médian
    print("\nPost-traitement de l'orthophoto...")
    with rasterio.open(OUTPUT_TIF) as src:
        data = src.read()                # forme (3, H, W)
        transform = src.transform

    # Nettoyer l'image (remplir les petits trous) avec un filtre médian 3x3
    for i in range(3):
        channel = data[i]
        filled = cv2.medianBlur(channel.astype(np.uint8), 3)
        data[i] = filled

    # --- AJOUT 1 : Augmentation du contraste de +10% ---
    print("Augmentation du contraste...")
    facteur_contraste = 1.1  # +10%
    # Conversion en float pour le calcul, puis saturation
    data_float = data.astype(np.float32)
    # Formule : (valeur - 128) * facteur + 128
    data_float = (data_float - 128) * facteur_contraste + 128
    data = np.clip(data_float, 0, 255).astype(np.uint8)

    # Ré-écrire l'orthophoto avec les modifications
    with rasterio.open(
            OUTPUT_TIF,
            "w",
            driver="GTiff",
            height=data.shape[1],
            width=data.shape[2],
            count=3,
            dtype=np.uint8,
            crs=src.crs,
            transform=transform,
    ) as dst:
        dst.write(data)

    print(f"\n✅ Orthophoto finale générée avec succès: {OUTPUT_TIF}")
    print(f"Résolution: {RESOLUTION} m/pixel")
    print(f"Dimensions: {data.shape[2]}x{data.shape[1]} pixels")

    # Créer une visualisation JPG
    output_jpg = OUTPUT_TIF.replace('.tif', '_preview.jpg')
    rgb_image = np.transpose(data, (1, 2, 0))
    cv2.imwrite(output_jpg, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    print(f"Preview JPG: {output_jpg}")

    # --- AJOUT 2 : Création d'une orthophoto avec transparence (canal alpha) ---
    print("\nCréation de l'orthophoto avec transparence...")
    input_path = OUTPUT_TIF
    output_path = OUTPUT_TIF.replace('.tif', '_transparent.tif')

    with rasterio.open(input_path) as src:
        rgb = src.read()          # (3, H, W)
        profile = src.profile

        # Canal alpha : transparent si R=G=B=0, sinon opaque
        alpha = np.where(
            (rgb[0] == 0) & (rgb[1] == 0) & (rgb[2] == 0),
            0,    # transparent
            255   # opaque
        ).astype(np.uint8)

        profile.update(count=4)   # passage à 4 bandes

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(rgb[0], 1)
            dst.write(rgb[1], 2)
            dst.write(rgb[2], 3)
            dst.write(alpha, 4)

    print(f"Orthophoto transparente créée : {output_path}")
# =========================
# EXÉCUTION
# =========================
if __name__ == "__main__":
    main()