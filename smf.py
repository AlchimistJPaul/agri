import open3d as o3d
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os


def create_orthophoto_from_mesh(mesh_path, texture_path, output_path="orthophoto.png", resolution=0.01):
    """
    Crée une orthophoto à partir d'un maillage 3D texturé.

    Args:
        mesh_path: Chemin vers le fichier .ply du maillage
        texture_path: Chemin vers la texture .png
        output_path: Chemin de sortie pour l'orthophoto
        resolution: Résolution en mètres par pixel
    """
    # Charger le maillage
    print(f"Chargement du maillage: {mesh_path}")
    mesh = o3d.io.read_triangle_mesh(mesh_path)

    if not mesh.has_vertices():
        print("Erreur: Maillage vide ou non valide")
        return

    # Charger la texture manuellement si nécessaire
    if not mesh.has_textures():
        print("Chargement de la texture externe...")
        texture = o3d.io.read_image(texture_path)
        mesh.textures = [texture]

    # Obtenir les limites du maillage
    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.min_bound
    max_bound = bbox.max_bound

    print(f"Limites du maillage:")
    print(f"  X: {min_bound[0]:.2f} à {max_bound[0]:.2f}")
    print(f"  Y: {min_bound[1]:.2f} à {max_bound[1]:.2f}")
    print(f"  Z: {min_bound[2]:.2f} à {max_bound[2]:.2f}")

    # Dimensions de l'orthophoto (plan XY)
    width_m = max_bound[0] - min_bound[0]
    height_m = max_bound[1] - min_bound[1]

    width_px = int(width_m / resolution)
    height_px = int(height_m / resolution)

    print(f"Dimensions de l'orthophoto:")
    print(f"  {width_m:.2f}m x {height_m:.2f}m")
    print(f"  {width_px}px x {height_px}px")

    # Créer une grille de points pour l'orthophoto
    x = np.linspace(min_bound[0], max_bound[0], width_px)
    y = np.linspace(min_bound[1], max_bound[1], height_px)
    X, Y = np.meshgrid(x, y)

    # Pour chaque point, trouver la hauteur (Z) et la couleur
    print("Génération de l'orthophoto...")
    orthophoto = np.zeros((height_px, width_px, 3), dtype=np.uint8)

    # Approche simplifiée: utiliser le nuage de points du maillage
    vertices = np.asarray(mesh.vertices)
    vertex_colors = np.asarray(mesh.vertex_colors)

    if len(vertex_colors) == 0 and mesh.has_textures():
        # Si pas de couleurs de sommets mais texture disponible
        print("Utilisation des textures pour la couleur...")
        # Pour une approche plus précise, il faudrait faire du ray-casting
        # Cette version utilise une projection simple

        # Créer un renderer pour projeter
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=width_px, height=height_px, visible=False)
        vis.add_geometry(mesh)

        # Vue de dessus
        ctr = vis.get_view_control()
        ctr.set_zoom(0.8)
        ctr.set_front([0, 0, -1])  # Regarder vers le bas
        ctr.set_lookat([(min_bound[0] + max_bound[0]) / 2,
                        (min_bound[1] + max_bound[1]) / 2,
                        max_bound[2]])
        ctr.set_up([0, 1, 0])  # Y vers le haut

        # Capturer l'image
        vis.poll_events()
        vis.update_renderer()
        image = vis.capture_screen_float_buffer(do_render=True)
        vis.destroy_window()

        # Convertir en numpy array
        image_np = (np.asarray(image) * 255).astype(np.uint8)

        # Redimensionner si nécessaire
        if image_np.shape[:2] != (height_px, width_px):
            from PIL import Image
            img_pil = Image.fromarray(image_np)
            img_pil = img_pil.resize((width_px, height_px), Image.Resampling.LANCZOS)
            image_np = np.array(img_pil)

        orthophoto = image_np

    else:
        # Approche par interpolation des couleurs des sommets
        print("Utilisation des couleurs des sommets...")

        # Créer un KDTree pour les recherches spatiales
        from scipy.spatial import KDTree
        tree = KDTree(vertices[:, :2])  # Utiliser seulement XY

        # Pour chaque pixel, trouver les sommets proches
        for i in range(height_px):
            for j in range(width_px):
                # Trouver les k plus proches sommets
                dist, idx = tree.query([X[i, j], Y[i, j]], k=3)

                # Moyenne pondérée par l'inverse de la distance
                if np.sum(1 / dist) > 0:
                    weights = 1 / dist / np.sum(1 / dist)
                    color = np.sum(vertex_colors[idx] * weights[:, np.newaxis], axis=0)
                    orthophoto[i, j] = (color * 255).astype(np.uint8)

    # Enregistrer l'orthophoto
    img = Image.fromarray(orthophoto)
    img.save(output_path)
    print(f"Orthophoto sauvegardée: {output_path}")

    # Afficher un aperçu
    plt.figure(figsize=(12, 10))
    plt.imshow(orthophoto)
    plt.title(f"Orthophoto - Résolution: {resolution}m/px")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    return orthophoto


def create_orthophoto_from_depthmaps(depth_folder, output_path="orthophoto_depth.png"):
    """
    Alternative: Créer une orthophoto à partir des depth maps
    """
    import glob

    depth_files = sorted(glob.glob(os.path.join(depth_folder, "depth*.dmap")))

    if not depth_files:
        print("Aucun fichier depth map trouvé")
        return

    print(f"Traitement de {len(depth_files)} depth maps...")

    # Cette partie nécessiterait les poses des caméras et les images originales
    # Pour une reconstruction complète

    print("Cette fonction nécessite une implémentation plus complexe")
    print("Utilisez plutôt la méthode par maillage texturé")


# Chemins des fichiers (à adapter selon votre structure)
if __name__ == "__main__":
    # Méthode 1: Depuis le maillage texturé
    mesh_file = "scene_dense_mesh_texture.ply"
    texture_file = "scene_dense_mesh_texture0.png"

    if os.path.exists(mesh_file) and os.path.exists(texture_file):
        print("=== Méthode 1: Orthophoto depuis maillage texturé ===")
        create_orthophoto_from_mesh(
            mesh_path=mesh_file,
            texture_path=texture_file,
            output_path="orthophoto.png",
            resolution=0.01  # 1cm/pixel
        )

    # Méthode alternative: depuis le nuage de points dense
    elif os.path.exists("scene_dense.ply"):
        print("\n=== Méthode alternative: Depuis nuage de points ===")

        # Charger le nuage de points
        pcd = o3d.io.read_point_cloud("scene_dense.ply")

        if pcd.has_colors():
            # Créer une orthophoto simple par projection
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors)

            # Projection sur le plan XY
            min_xy = points[:, :2].min(axis=0)
            max_xy = points[:, :2].max(axis=0)

            resolution = 0.01
            width = int((max_xy[0] - min_xy[0]) / resolution)
            height = int((max_xy[1] - min_xy[1]) / resolution)

            ortho = np.zeros((height, width, 3), dtype=np.uint8)

            # Rasterisation simple
            for point, color in zip(points, colors):
                x = int((point[0] - min_xy[0]) / resolution)
                y = int((point[1] - min_xy[1]) / resolution)
                if 0 <= x < width and 0 <= y < height:
                    ortho[height - y - 1, x] = (color * 255).astype(np.uint8)

            # Sauvegarder
            Image.fromarray(ortho).save("orthophoto_from_points.png")
            print("Orthophoto créée depuis le nuage de points")

    else:
        print("Fichiers non trouvés. Vérifiez les chemins.")
        print("Fichiers disponibles:")
        for f in sorted(os.listdir(".")):
            if f.endswith((".ply", ".png", ".jpg")):
                print(f"  {f}")