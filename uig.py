"""
Génération d'orthophoto multispectrale à partir d'un nuage de points 3D
Version corrigée avec gestion des permissions Windows
"""

import open3d as o3d
import numpy as np
import rasterio
from rasterio.transform import from_origin
from pathlib import Path
import time
import sys
import os
from typing import Tuple  # <-- IMPORT AJOUTÉ ICI

# =========================
# CONFIGURATION
# =========================
class OrthophotoConfig:
    """Configuration de la génération d'orthophoto"""
    def __init__(self):
        self.input_ply = "mvs/scene_dense.ply"
        self.output_tif = "orthophoto_multispectral_utm.tif"
        self.resolution = 0.002  # m/pixel (5 cm)
        self.utm_epsg = 32631   # EPSG code (ex: 32631 pour WGS84/UTM zone 31N)
        self.interpolate_holes = False  # Désactivé pour performance
        self.fill_value = 0
        self.compression = "DEFLATE"
        self.max_attempts = 5   # Tentatives pour écraser le fichier
        self.wait_time = 2      # Secondes entre tentatives

# =========================
# FONCTIONS UTILITAIRES POUR WINDOWS
# =========================
def is_file_locked(filepath: str) -> bool:
    """Vérifie si un fichier est verrouillé par un autre processus (Windows)"""
    try:
        with open(filepath, 'a'):  # Essaye d'ouvrir en mode append
            return False
    except (PermissionError, IOError):
        return True
    return False

def safe_remove(filepath: str, max_attempts: int = 3) -> bool:
    """Supprime un fichier de manière sécurisée"""
    for attempt in range(max_attempts):
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                return True
        except (PermissionError, IOError) as e:
            if attempt < max_attempts - 1:
                time.sleep(1)  # Attendre 1 seconde
            else:
                print(f"⚠ Impossible de supprimer {filepath}: {e}")
                return False
    return False

def get_unique_filename(filepath: str) -> str:
    """Génère un nom de fichier unique si le fichier existe déjà"""
    path = Path(filepath)
    if not path.exists():
        return filepath

    base = path.stem
    ext = path.suffix
    counter = 1

    while True:
        new_name = f"{base}_{counter}{ext}"
        new_path = path.parent / new_name
        if not new_path.exists():
            return str(new_path)
        counter += 1

# =========================
# FONCTIONS DE TRAITEMENT PRINCIPALES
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

def create_ortho_grid(points: np.ndarray, resolution: float) -> dict:
    """Crée la grille orthophoto et calcule les indices"""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Calcul des bornes avec une marge
    margin = resolution
    xmin, xmax = x.min() - margin, x.max() + margin
    ymin, ymax = y.min() - margin, y.max() + margin

    width = int(np.ceil((xmax - xmin) / resolution))
    height = int(np.ceil((ymax - ymin) / resolution))

    # Indices dans la grille
    xi = ((x - xmin) / resolution).astype(np.int32)
    yi = ((ymax - y) / resolution).astype(np.int32)  # Origine en haut

    # Masque des points valides
    valid_mask = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)

    return {
        'width': width,
        'height': height,
        'xmin': xmin,
        'xmax': xmax,
        'ymin': ymin,
        'ymax': ymax,
        'valid_mask': valid_mask,
        'xi': xi,
        'yi': yi,
        'z': z,
        'x': x,
        'y': y
    }

def z_buffer_orthophoto(points: np.ndarray, colors: np.ndarray, grid_info: dict) -> Tuple[np.ndarray, list]:
    """
    Crée l'orthophoto en utilisant un z-buffer
    Version optimisée pour la mémoire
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

        # Simulation NIR (méthode améliorée)
        if colors.shape[1] >= 3:
            # Pondération pour simuler une réponse NIR
            nir = (0.4 * colors[:, 0] + 0.8 * colors[:, 1] + 0.2 * colors[:, 2]).astype(np.uint8)
        else:
            nir = np.zeros_like(z, dtype=np.uint8)
    else:
        r = g = b = nir = None

    # Créer les canaux de sortie
    channels = []
    channel_names = []

    for channel_data, name in [(r, 'Red'), (g, 'Green'), (b, 'Blue'), (nir, 'NIR')]:
        if channel_data is not None:
            # Initialiser avec des zéros
            channel = np.zeros((height, width), dtype=np.uint8)

            # Créer un tableau pour le z-buffer
            z_buffer = np.full((height, width), -np.inf, dtype=np.float32)

            # Remplir le z-buffer et le canal
            for idx in range(len(z)):
                row, col = yi[idx], xi[idx]
                if z[idx] > z_buffer[row, col]:
                    z_buffer[row, col] = z[idx]
                    channel[row, col] = channel_data[idx]

            channels.append(channel)
            channel_names.append(name)

    if channels:
        return np.stack(channels), channel_names
    else:
        return None, []

def write_geotiff_with_retry(output_path: str, ortho: np.ndarray,
                            grid_info: dict, config: OrthophotoConfig,
                            channel_names: list) -> bool:
    """Écrit le GeoTIFF avec gestion des erreurs de permission"""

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
        'nodata': config.fill_value,
    }

    # Essayer plusieurs fois en cas de problème de permission
    for attempt in range(config.max_attempts):
        try:
            # Essayer de supprimer le fichier existant
            safe_remove(output_path)

            # Écrire le nouveau fichier
            with rasterio.open(output_path, 'w', **metadata) as dst:
                dst.write(ortho)
                for i, name in enumerate(channel_names, 1):
                    dst.set_band_description(i, name)

                dst.update_tags(
                    AREA_OR_POINT='Area',
                    Generated_By='Open3D Orthophoto Generator',
                    Source_File=config.input_ply,
                    Resolution=f"{config.resolution} meters/pixel",
                    Creation_Date=time.strftime("%Y-%m-%d %H:%M:%S")
                )

            print(f"✅ Fichier écrit avec succès: {output_path}")
            return True

        except Exception as e:
            if "Permission denied" in str(e) and attempt < config.max_attempts - 1:
                print(f"⚠ Tentative {attempt + 1}/{config.max_attempts} échouée. Attente...")
                time.sleep(config.wait_time)

                # Proposer un nouveau nom de fichier
                if attempt == 1:  # Après un premier échec
                    new_path = get_unique_filename(output_path)
                    if new_path != output_path:
                        print(f"⚠ Tentative avec un nouveau nom: {new_path}")
                        output_path = new_path
            else:
                raise

    return False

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

    # 4. Décimation du nuage (seulement si très dense)
    if len(points) > 500000:
        print("▶ Décimation du nuage de points...")
        original_count = len(points)
        pcd = pcd.voxel_down_sample(voxel_size=config.resolution)
        points = np.asarray(pcd.points)
        colors = normalize_colors(np.asarray(pcd.colors)) if pcd.has_colors() else None
        print(f"   Points après décimation: {len(points):,} (réduction: {100*(1-len(points)/original_count):.1f}%)")

    # 5. Création de la grille orthophoto
    print("▶ Création de la grille orthophoto...")
    grid_info = create_ortho_grid(points, config.resolution)
    print(f"   Dimensions: {grid_info['width']} x {grid_info['height']} pixels")
    print(f"   Résolution: {config.resolution} m/pixel")
    print(f"   Emprise: [{grid_info['xmin']:.2f}, {grid_info['ymin']:.2f}] "
          f"→ [{grid_info['xmax']:.2f}, {grid_info['ymax']:.2f}]")

    # 6. Génération de l'orthophoto
    print("▶ Génération de l'orthophoto...")
    ortho, channel_names = z_buffer_orthophoto(points, colors, grid_info)

    if ortho is None:
        raise ValueError("Échec de la création de l'orthophoto")

    # 7. Écriture du GeoTIFF avec gestion des erreurs
    print("▶ Écriture du GeoTIFF...")

    # Vérifier si le fichier est verrouillé
    output_path = Path(config.output_tif)
    if output_path.exists() and is_file_locked(str(output_path)):
        print("⚠ ATTENTION: Le fichier de sortie est verrouillé par un autre programme.")
        print("   Fermez les programmes suivants qui pourraient l'utiliser:")
        print("   - QGIS / ArcGIS")
        print("   - Windows Explorer (aperçu)")
        print("   - Visionneuse d'images")

        # Proposer un nouveau nom
        new_path = get_unique_filename(config.output_tif)
        print(f"⚠ Utilisation d'un nouveau nom: {new_path}")
        config.output_tif = new_path

    # Écrire le fichier
    success = write_geotiff_with_retry(config.output_tif, ortho, grid_info, config, channel_names)

    if not success:
        print("❌ Échec de l'écriture après plusieurs tentatives")
        print("   Solutions possibles:")
        print("   1. Fermez tous les programmes qui utilisent le fichier")
        print("   2. Exécutez le script en tant qu'administrateur")
        print("   3. Changez le répertoire de sortie")
        return

    # 8. Statistiques finales
    elapsed_time = time.time() - start_time
    output_size = Path(config.output_tif).stat().st_size if Path(config.output_tif).exists() else 0

    print("\n" + "=" * 50)
    print("✅ ORTHOPHOTO GÉNÉRÉE AVEC SUCCÈS")
    print("=" * 50)
    print(f"📊 Statistiques:")
    print(f"   • Fichier source: {config.input_ply}")
    print(f"   • Fichier de sortie: {config.output_tif}")
    print(f"   • Dimensions: {grid_info['width']} × {grid_info['height']} pixels")
    print(f"   • Canaux: {', '.join(channel_names)}")
    print(f"   • Résolution: {config.resolution} m/pixel")
    print(f"   • EPSG: {config.utm_epsg}")
    print(f"   • Temps d'exécution: {elapsed_time:.1f} secondes")
    print(f"   • Taille du fichier: {output_size / (1024*1024):.1f} MB")

    # Suggestions pour l'utilisateur
    print("\n💡 Suggestions:")
    print("   - Pour visualiser l'orthophoto dans QGIS:")
    print(f"     qgis {config.output_tif}")
    print("   - Pour générer un NDVI:")
    print("     (Band4 - Band1) / (Band4 + Band1)")

# =========================
# POINT D'ENTRÉE
# =========================
if __name__ == "__main__":
    # Configuration
    config = OrthophotoConfig()

    # Vous pouvez personnaliser la configuration ici :
    # config.input_ply = "chemin/vers/votre/fichier.ply"
    # config.output_tif = "chemin/de/sortie/orthophoto.tif"
    # config.resolution = 0.02  # 2 cm/pixel
    # config.utm_epsg = 32632   # Zone UTM différente

    try:
        generate_orthophoto(config)

        # Message final
        print("\n🎉 Traitement terminé avec succès!")
        print(f"📁 Fichier disponible: {config.output_tif}")

    except KeyboardInterrupt:
        print("\n⏹ Traitement interrompu par l'utilisateur")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)