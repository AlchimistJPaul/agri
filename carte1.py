import folium
import rasterio
from rasterio.warp import transform_bounds

# Chemin de l'orthophoto
ortho_path = r"C:\Users\paul\PycharmProjects\PythonProject\orthophoto_finale2.tif"

# Ouvrir avec rasterio
with rasterio.open(ortho_path) as src:
    # Récupérer les coordonnées GPS de l'emprise
    bounds_utm = src.bounds
    crs = src.crs
    # Transformer les bornes UTM -> GPS
    from pyproj import Transformer
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    left_bottom = transformer.transform(bounds_utm.left, bounds_utm.bottom)
    right_top = transformer.transform(bounds_utm.right, bounds_utm.top)

# Créer la carte centrée sur l'orthophoto
center_lat = (left_bottom[1] + right_top[1]) / 2
center_lon = (left_bottom[0] + right_top[0]) / 2
m = folium.Map(location=[center_lat, center_lon], zoom_start=18)

# Ajouter l'orthophoto comme image superposée
folium.raster_layers.ImageOverlay(
    name="Orthophoto",
    image=ortho_path,
    bounds=[ [left_bottom[1], left_bottom[0]], [right_top[1], right_top[0]] ],
    opacity=0.7,
    interactive=True,
    cross_origin=False,
    zindex=1,
).add_to(m)

# Ajouter le contrôle des couches
folium.LayerControl().add_to(m)

# Sauvegarder la carte interactive
m.save("orthophoto_map.html")
print("✅ Carte générée : orthophoto_map.html")