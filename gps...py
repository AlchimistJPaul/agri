"""
Génération d'orthophoto multispectrale à partir d'un nuage de points 3D
Améliorations : gestion des erreurs, interpolation, métadonnées enrichies
"""

import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
from pathlib import Path
from scipy import ndimage
import time
from typing import Tuple, Optional


# =========================
# CONFIGURATION
# =========================
class OrthophotoConfig:
    """Configuration de la génération d'orthophoto"""

    def __init__(self):
        self.input_ply = "mvs/scene_dense.ply"
        self.output_tif = "orthophoto_multispectral_utm.tif"
        self.resolution = 0.005  # m/pixel (5 cm)
        self.utm_epsg = 32631  # EPSG code (ex: 32631 pour WGS84/UTM zone 31N)
        self.interpolate_holes = True  # Interpolation des trous
        self.fill_value = 2  # Valeur pour les pixels vides
        self.compression = "DEFLATE"
        self.quality = 10  # Qualité de compression
        self.downsample_method = "voxel"  # "voxel" ou "statistical"


# =========================
# FONCTIONS UTILITAIRES
# =========================
def validate_point_cloud(pcd: o3d.geometry.PointCloud) -> Tuple[np.ndarray, np.ndarray]:
    """Valide et prépare le nuage de points"""
    if not pcd.has_points():
        raise ValueError("Le nuage de points est vide")

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    if points.shape[1] != 3:
        raise ValueError(f"Format de points invalide. Attendu (N,3), obtenu {points.shape}")

    return points, colors


def normalize_colors(colors: np.ndarray) -> np.ndarray:
    """Normalise les couleurs dans la plage 0-255"""
    if colors is None:
        return None

    if colors.max() <= 1.0 and colors.min() >= 0:
        colors = (colors * 255).astype(np.uint8)
    else:
        colors = np.clip(colors, 0, 255).astype(np.uint8)

    return colors


def simulate_nir_channel(rgb: np.ndarray) -> np.ndarray:
    """
    Simule une bande NIR à partir des bandes RGB
    Méthodes alternatives disponibles
    """
    if rgb is None:
        return None

    # Méthode 1: Maximum de R et G (bon pour la végétation)
    nir = np.maximum(rgb[:, 0], rgb[:, 1])

    # Méthode alternative: NDVI-like simulation
    # r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    # nir = np.clip(2 * g - r, 0, 255)  # Simulation basique

    return nir.astype(np.uint8)


def downsample_point_cloud(pcd: o3d.geometry.PointCloud,
                           voxel_size: float,
                           method: str = "voxel") -> o3d.geometry.PointCloud:
    """Réduction du nuage de points avec différentes méthodes"""
    if method == "voxel":
        return pcd.voxel_down_sample(voxel_size=voxel_size)
    elif method == "statistical":
        # Suppression des outliers statistiques
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        return cl
    else:
        raise ValueError(f"Méthode de décimation inconnue: {method}")


def create_ortho_grid(points: np.ndarray, resolution: float) -> Tuple[np.ndarray, dict]:
    """Crée la grille orthophoto et calcule les indices"""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Calcul des bornes avec une marge de sécurité
    margin = resolution * 2
    xmin, xmax = x.min() - margin, x.max() + margin
    ymin, ymax = y.min() - margin, y.max() + margin

    width = int(np.ceil((xmax - xmin) / resolution))
    height = int(np.ceil((ymax - ymin) / resolution))

    # Indices dans la grille
    xi = ((x - xmin) / resolution).astype(np.int32)
    yi = ((ymax - y) / resolution).astype(np.int32)  # Origine en haut

    # Masque des points valides
    valid_mask = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)

    grid_info = {
        'width': width,
        'height': height,
        'xmin': xmin,
        'xmax': xmax,
        'ymin': ymin,
        'ymax': ymax,
        'valid_mask': valid_mask,
        'xi': xi,
        'yi': yi,
        'z': z
    }

    return grid_info


def apply_z_buffer(points: np.ndarray, colors: np.ndarray,
                   grid_info: dict, fill_value: int = 0) -> np.ndarray:
    """
    Applique un Z-buffer pour sélectionner le point le plus haut par pixel
    Version optimisée avec numpy
    """
    xi = grid_info['xi']
    yi = grid_info['yi']
    z = grid_info['z']
    width = grid_info['width']
    height = grid_info['height']
    valid_mask = grid_info['valid_mask']

    # Appliquer le masque
    xi, yi, z = xi[valid_mask], yi[valid_mask], z[valid_mask]

    # Préparer les couleurs
    if colors is not None:
        colors = colors[valid_mask]
        r = colors[:, 0] if colors.shape[1] > 0 else None
        g = colors[:, 1] if colors.shape[1] > 1 else None
        b = colors[:, 2] if colors.shape[1] > 2 else None
        nir = simulate_nir_channel(colors)
    else:
        r = g = b = nir = None

    # Z-buffer: garder le point avec Z maximum par pixel
    flat_idx = yi * width + xi

    # Créer des tableaux temporaires pour le Z-buffer
    z_buffer = np.full((height, width), -np.inf, dtype=np.float32)
    pixel_count = np.zeros((height, width), dtype=np.int32)

    # Remplir le Z-buffer
    for idx in range(len(z)):
        row, col = yi[idx], xi[idx]
        if z[idx] > z_buffer[row, col]:
            z_buffer[row, col] = z[idx]

    # Initialiser les canaux
    channels = []
    channel_data = [r, g, b, nir] if colors is not None else []

    for data in channel_data:
        if data is not None:
            channel = np.full((height, width), fill_value, dtype=np.uint8)

            # Remplir avec les valeurs valides
            for idx in range(len(z)):
                row, col = yi[idx], xi[idx]
                if z[idx] == z_buffer[row, col]:
                    channel[row, col] = data[idx]

            channels.append(channel)

    return np.stack(channels) if channels else None


def interpolate_holes(data: np.ndarray, max_distance: int = 3) -> np.ndarray:
    """Interpole les trous dans l'image"""
    if data.ndim == 2:
        mask = data > 0
        if mask.any():
            from scipy.ndimage import distance_transform_edt
            distances, indices = distance_transform_edt(~mask, return_indices=True)
            data = data[tuple(indices)]
    elif data.ndim == 3:
        for i in range(data.shape[0]):
            data[i] = interpolate_holes(data[i], max_distance)
    return data


# =========================
# FONCTION PRINCIPALE
# =========================
def generate_orthophoto(config: OrthophotoConfig) -> None:
    """Génère une orthophoto multispectrale à partir d'un nuage de points"""

    print("=" * 50)
    print("GÉNÉRATION D'ORTHOPHOTO MULTISPECTRALE")
    print("=" * 50)

    start_time = time.time()

    # 1. Vérification des fichiers
    input_path = Path(config.input_ply)
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier PLY introuvable: {config.input_ply}")

    # 2. Chargement du nuage de points
    print("▶ Chargement du nuage de points...")
    pcd = o3d.io.read_point_cloud(str(input_path))
    points, colors = validate_point_cloud(pcd)
    print(f"   Points chargés: {len(points):,}")

    # 3. Normalisation des couleurs
    colors = normalize_colors(colors)

    # 4. Décimation du nuage
    print("▶ Décimation du nuage de points...")
    if len(points) > 1000000:  # Seulement si très dense
        print(f"   Décimation avec méthode: {config.downsample_method}")
        pcd = downsample_point_cloud(pcd, config.resolution, config.downsample_method)
        points = np.asarray(pcd.points)
        colors = normalize_colors(np.asarray(pcd.colors)) if pcd.has_colors() else None
        print(f"   Points après décimation: {len(points):,}")

    # 5. Création de la grille orthophoto
    print("▶ Création de la grille orthophoto...")
    grid_info = create_ortho_grid(points, config.resolution)
    print(f"   Dimensions: {grid_info['width']} x {grid_info['height']} pixels")
    print(f"   Résolution: {config.resolution} m/pixel")
    print(f"   Emprise: [{grid_info['xmin']:.2f}, {grid_info['ymin']:.2f}] "
          f"→ [{grid_info['xmax']:.2f}, {grid_info['ymax']:.2f}]")

    # 6. Application du Z-buffer
    print("▶ Application du Z-buffer...")
    ortho = apply_z_buffer(points, colors, grid_info, config.fill_value)

    if ortho is None:
        raise ValueError("Échec de la création de l'orthophoto")

    # 7. Post-traitement
    if config.interpolate_holes and ortho.shape[0] > 0:
        print("▶ Interpolation des trous...")
        ortho = interpolate_holes(ortho)

    # 8. Écriture du GeoTIFF
    print("▶ Écriture du GeoTIFF...")

    # Métadonnées
    metadata = {
        'driver': 'GTiff',
        'height': grid_info['height'],
        'width': grid_info['width'],
        'count': ortho.shape[0],
        'dtype': ortho.dtype,
        'crs': f'EPSG:{config.utm_epsg}',
        'transform': from_origin(grid_info['xmin'], grid_info['ymax'],
                                 config.resolution, config.resolution),
        'compress': config.compression,
        'tiled': True,
        'blockxsize': 256,
        'blockysize': 256,
        'predictor': 2 if config.compression == 'DEFLATE' else 1,
        'nodata': config.fill_value,
        'BIGTIFF': 'IF_SAFER'  # Pour les fichiers > 4GB
    }

    # Description des bandes
    band_descriptions = ['Red', 'Green', 'Blue', 'NIR'][:ortho.shape[0]]

    with rasterio.open(config.output_tif, 'w', **metadata) as dst:
        dst.write(ortho)

        # Ajouter les descriptions de bandes
        for i, desc in enumerate(band_descriptions, 1):
            dst.set_band_description(i, desc)

        # Ajouter des métadonnées supplémentaires
        dst.update_tags(
            AREA_OR_POINT='Area',
            Generated_By='Open3D Orthophoto Generator',
            Source_File=config.input_ply,
            Resolution=f"{config.resolution} meters/pixel",
            Creation_Date=time.strftime("%Y-%m-%d %H:%M:%S")
        )

    # 9. Statistiques finales
    elapsed_time = time.time() - start_time
    print("\n" + "=" * 50)
    print("✅ ORTHOPHOTO GÉNÉRÉE AVEC SUCCÈS")
    print("=" * 50)
    print(f"📊 Statistiques:")
    print(f"   • Fichier d'entrée: {config.input_ply}")
    print(f"   • Fichier de sortie: {config.output_tif}")
    print(f"   • Dimensions: {grid_info['width']} × {grid_info['height']} pixels")
    print(f"   • Nombre de bandes: {ortho.shape[0]}")
    print(f"   • Système de coordonnées: EPSG:{config.utm_epsg}")
    print(f"   • Temps d'exécution: {elapsed_time:.1f} secondes")
    print(f"   • Taille estimée: {(grid_info['width'] * grid_info['height'] * ortho.shape[0]) / 1e6:.1f} MB")

    # Vérification
    output_path = Path(config.output_tif)
    if output_path.exists():
        print(f"   • Taille du fichier: {output_path.stat().st_size / (1024 * 1024):.1f} MB")


# =========================
# EXÉCUTION
# =========================
if __name__ == "__main__":
    # Configuration
    config = OrthophotoConfig()

    # Personnalisation (optionnel)
    # config.input_ply = "chemin/vers/votre/fichier.ply"
    # config.resolution = 0.02  # 2 cm/pixel
    # config.utm_epsg = 32632   # Zone UTM différente

    try:
        generate_orthophoto(config)
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback

        traceback.print_exc()