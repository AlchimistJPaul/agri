import rasterio
from pyproj import Transformer

# Chemin de ton orthophoto
ORTHO_PATH = "orthophoto_final1.tif"

with rasterio.open(ORTHO_PATH) as src:
    print("===== INFORMATIONS DU RASTER =====")
    print("CRS :", src.crs)
    print("Largeur (pixels) :", src.width)
    print("Hauteur (pixels) :", src.height)
    print("Résolution :", src.res)
    print("Transform :", src.transform)

    # Coordonnées des coins en coordonnées projetées
    left, bottom, right, top = src.bounds
    print("\n===== COORDONNÉES PROJETÉES (UTM) =====")
    print("Coin haut gauche :", (left, top))
    print("Coin haut droit :", (right, top))
    print("Coin bas gauche :", (left, bottom))
    print("Coin bas droit :", (right, bottom))

    # Conversion en latitude / longitude (WGS84)
    if src.crs is not None:
        transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)

        print("\n===== COORDONNÉES GPS (Latitude / Longitude) =====")

        corners = {
            "Haut gauche": (left, top),
            "Haut droit": (right, top),
            "Bas gauche": (left, bottom),
            "Bas droit": (right, bottom)
        }

        for name, (x, y) in corners.items():
            lon, lat = transformer.transform(x, y)
            print(f"{name} : Latitude = {lat:.8f}, Longitude = {lon:.8f}")

        # Centre de l’image
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        lon_c, lat_c = transformer.transform(center_x, center_y)

        print("\nCentre de l’image :")
        print(f"Latitude = {lat_c:.8f}, Longitude = {lon_c:.8f}")