import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
import cv2
from pathlib import Path
from tqdm import tqdm

# =========================
# PARAMÈTRES (modifiables)
# =========================
# Chemins d'entrée (à adapter à votre projet)
INPUT_MESH = Path("E:/mission/mission/scene_dense_texture.ply")  # Maillage texturé
INPUT_DENSE = Path("E:/mission/scene_dense.ply")                # Nuage dense (recommandé)

# Chemin de sortie
OUTPUT_TIF = Path("orthophoto_final1.tif")
OUTPUT_PREVIEW = OUTPUT_TIF.with_suffix(".preview.jpg")

# Paramètres de l'orthophoto
RESOLUTION = 0.05                     # m/pixel (ici 5 cm)
MIN_POINTS_PER_PIXEL = 2             # Minimum de points par pixel pour considérer le pixel valide
OUTPUT_CRS = "+proj=utm +zone=31 +ellps=WGS84 +datum=WGS84 +units=m +no_defs"

# Options de traitement
DOWNSAMPLE_VOXEL_SIZE = RESOLUTION / 2  # Taille du voxel pour sous-échantillonnage (0 = pas de downsampling)
Z_OUTLIER_STD = 3.0                     # Écart-type pour filtrage des outliers de hauteur


# =========================
# OPTION 1 : ORTHOPHOTO À PARTIR DU NUAGE DENSE
# =========================
def generate_ortho_from_pointcloud(pcd_path, output_tif, resolution,
                                   min_points=MIN_POINTS_PER_PIXEL,
                                   downsample_voxel=None,
                                   z_std=Z_OUTLIER_STD):
    """
    Génère une orthophoto par projection verticale des points d'un nuage dense.
    Pour chaque pixel, on conserve le point le plus haut (Z max) et sa couleur.
    Les zones sans point sont interpolées proprement.
    """
    print(f"Chargement du nuage dense : {pcd_path}")
    pcd = o3d.io.read_point_cloud(str(pcd_path))

    if not pcd.has_colors():
        raise ValueError("Le nuage de points ne possède pas de couleurs (RGB requis)")

    # Sous-échantillonnage optionnel pour accélérer
    if downsample_voxel and downsample_voxel > 0:
        pcd = pcd.voxel_down_sample(voxel_size=downsample_voxel)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # Filtrage des outliers de hauteur (Z)
    z_values = points[:, 2]
    z_mean = np.mean(z_values)
    z_std_val = np.std(z_values)
    mask = np.abs(z_values - z_mean) < z_std * z_std_val
    points = points[mask]
    colors = colors[mask]

    # Coordonnées
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    # Couleurs de 0..1 vers 0..255
    r = (colors[:, 0] * 255).astype(np.uint8)
    g = (colors[:, 1] * 255).astype(np.uint8)
    b = (colors[:, 2] * 255).astype(np.uint8)

    # Calcul de l'étendue
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()

    # Dimensions de la grille
    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1
    print(f"Dimensions de l'orthophoto : {width} x {height} pixels")

    # Tableaux pour accumuler la meilleure couleur (point le plus haut)
    color_r = np.zeros((height, width), dtype=np.uint8)
    color_g = np.zeros((height, width), dtype=np.uint8)
    color_b = np.zeros((height, width), dtype=np.uint8)
    height_buffer = np.full((height, width), -np.inf, dtype=np.float32)  # pour mémoriser le Z max
    point_count = np.zeros((height, width), dtype=np.int32)              # nombre de points reçus

    # Conversion coordonnées -> indices de pixel
    xi = ((x - xmin) / resolution).astype(int)
    yi = ((ymax - y) / resolution).astype(int)   # inversion Y pour l'image

    # Filtrage des indices hors grille
    valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
    xi = xi[valid]
    yi = yi[valid]
    r, g, b, z = r[valid], g[valid], b[valid], z[valid]

    # Remplissage des buffers : on garde le point le plus haut par pixel
    print("Projection des points...")
    for x_idx, y_idx, ri, gi, bi, zi in tqdm(zip(xi, yi, r, g, b, z), total=len(xi), desc="Remplissage"):
        point_count[y_idx, x_idx] += 1
        if zi > height_buffer[y_idx, x_idx]:
            height_buffer[y_idx, x_idx] = zi
            color_r[y_idx, x_idx] = ri
            color_g[y_idx, x_idx] = gi
            color_b[y_idx, x_idx] = bi

    # Construction de l'image brute (pixels non remplis = 0)
    orthophoto = np.stack([color_r, color_g, color_b], axis=0)  # (3, H, W)

    # Masque des pixels valides (présence de points ET suffisamment de points)
    valid_mask = (point_count >= min_points)

    # Interpolation des zones sans données avec inpainting (rapide et efficace)
    if not np.all(valid_mask):
        print("Interpolation des zones vides...")
        # Créer un masque d'inpainting (0 = pixel valide, 255 = à remplir)
        inpaint_mask = (~valid_mask).astype(np.uint8) * 255

        # Appliquer l'inpainting canal par canal
        for ch in range(3):
            orthophoto[ch] = cv2.inpaint(
                orthophoto[ch],
                inpaint_mask,
                inpaintRadius=5,
                flags=cv2.INPAINT_TELEA
            )

    # Écriture du GeoTIFF
    transform = from_origin(xmin, ymax, resolution, resolution)
    with rasterio.open(
            str(output_tif),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=np.uint8,
            crs=OUTPUT_CRS,
            transform=transform,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto enregistrée : {output_tif}")
    return orthophoto, (xmin, ymax, xmax, ymin)


# =========================
# OPTION 2 : ORTHOPHOTO À PARTIR DU MAILLAGE TEXTURÉ (version simplifiée)
# =========================
def generate_ortho_from_mesh(mesh_path, output_tif, resolution):
    """
    Génère une orthophoto par projection orthographique d'un maillage texturé.
    ATTENTION : l'implémentation actuelle n'exploite pas la texture UV ;
    elle se contente d'afficher un gris uniforme. À utiliser uniquement si la
    version nuage de points est indisponible.
    """
    print(f"Chargement du maillage : {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    if not mesh.has_textures():
        print("⚠️  Pas de texture, on bascule sur le nuage de points (si disponible).")
        # On peut tenter d'utiliser le nuage dense à la place
        alt_path = INPUT_DENSE
        if alt_path.exists():
            return generate_ortho_from_pointcloud(alt_path, output_tif, resolution)
        else:
            raise FileNotFoundError("Ni texture ni nuage dense trouvé.")

    print("⚠️  La projection de texture n'est pas implémentée complètement. " 
          "L'orthophoto sera uniformément grise. Préférez l'option nuage de points.")

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    xmin, xmax = vertices[:, 0].min(), vertices[:, 0].max()
    ymin, ymax = vertices[:, 1].min(), vertices[:, 1].max()

    width = int((xmax - xmin) / resolution) + 1
    height = int((ymax - ymin) / resolution) + 1

    depth_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    color_buffer = np.full((height, width, 3), 128, dtype=np.uint8)  # gris par défaut

    # Limitation pour démonstration (100 000 premiers triangles)
    max_tri = min(100_000, len(triangles))
    print(f"Projection de {max_tri} triangles (sur {len(triangles)})...")

    for tri in tqdm(triangles[:max_tri], desc="Projection triangles"):
        A, B, C = vertices[tri]

        # Projection 2D
        def proj(pt):
            return [(pt[0] - xmin) / resolution, (ymax - pt[1]) / resolution]
        A2, B2, C2 = proj(A), proj(B), proj(C)
        z_vals = [A[2], B[2], C[2]]

        # Boîte englobante
        min_x = max(0, int(min(A2[0], B2[0], C2[0])))
        max_x = min(width - 1, int(max(A2[0], B2[0], C2[0])))
        min_y = max(0, int(min(A2[1], B2[1], C2[1])))
        max_y = min(height - 1, int(max(A2[1], B2[1], C2[1])))

        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                v0 = [B2[0] - A2[0], B2[1] - A2[1]]
                v1 = [C2[0] - A2[0], C2[1] - A2[1]]
                v2 = [x - A2[0], y - A2[1]]

                dot00 = v0[0]*v0[0] + v0[1]*v0[1]
                dot01 = v0[0]*v1[0] + v0[1]*v1[1]
                dot02 = v0[0]*v2[0] + v0[1]*v2[1]
                dot11 = v1[0]*v1[0] + v1[1]*v1[1]
                dot12 = v1[0]*v2[0] + v1[1]*v2[1]

                denom = dot00 * dot11 - dot01 * dot01
                if denom == 0:
                    continue
                inv_denom = 1 / denom
                u = (dot11 * dot02 - dot01 * dot12) * inv_denom
                v = (dot00 * dot12 - dot01 * dot02) * inv_denom

                if u >= 0 and v >= 0 and (u + v) <= 1:
                    z = (1 - u - v) * z_vals[0] + u * z_vals[1] + v * z_vals[2]
                    if z > depth_buffer[y, x]:
                        depth_buffer[y, x] = z
                        # Ici on pourrait lire la texture si elle était chargée
                        color_buffer[y, x] = [128, 128, 128]  # gris

    orthophoto = np.transpose(color_buffer, (2, 0, 1))
    transform = from_origin(xmin, ymax, resolution, resolution)

    with rasterio.open(
            str(output_tif),
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=3,
            dtype=np.uint8,
            crs=OUTPUT_CRS,
            transform=transform,
    ) as dst:
        dst.write(orthophoto)

    print(f"✅ Orthophoto (maillage) enregistrée : {output_tif}")
    return orthophoto, (xmin, ymax, xmax, ymin)


# =========================
# FONCTION PRINCIPALE
# =========================
def main():
    # Vérification des fichiers d'entrée
    files = {
        "dense.ply": INPUT_DENSE,
        "mesh_texture.ply": INPUT_MESH
    }
    available = []
    for name, path in files.items():
        if path.exists():
            print(f"✓ {name} trouvé")
            available.append((name, path))
        else:
            print(f"✗ {name} introuvable")

    if not available:
        raise FileNotFoundError("Aucun fichier source trouvé.")

    # Choix automatique : on privilégie le nuage dense s'il existe
    if ("dense.ply", INPUT_DENSE) in available:
        source_file = INPUT_DENSE
        print("Utilisation du nuage dense (recommandé).")
        ortho, bounds = generate_ortho_from_pointcloud(
            source_file, OUTPUT_TIF, RESOLUTION,
            min_points=MIN_POINTS_PER_PIXEL,
            downsample_voxel=DOWNSAMPLE_VOXEL_SIZE,
            z_std=Z_OUTLIER_STD
        )
    else:
        source_file = INPUT_MESH
        print("Utilisation du maillage texturé (fonctionnalité limitée).")
        ortho, bounds = generate_ortho_from_mesh(
            source_file, OUTPUT_TIF, RESOLUTION
        )

    # Sauvegarde d'une prévisualisation JPG
    if ortho is not None:
        # ortho est (3, H, W) -> (H, W, 3) pour OpenCV (BGR)
        rgb = np.transpose(ortho, (1, 2, 0))
        cv2.imwrite(str(OUTPUT_PREVIEW), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"Preview JPG : {OUTPUT_PREVIEW}")

    print(f"\nOrthophoto finale : {OUTPUT_TIF}")
    print(f"Résolution : {RESOLUTION} m/pixel")
    print(f"Dimensions : {ortho.shape[2]} x {ortho.shape[1]} pixels")


if __name__ == "__main__":
    main()