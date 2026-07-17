import rasterio
from rasterio.warp import transform_bounds
import folium
import numpy as np

# =========================
# PARAMÈTRES
# =========================
ORTHO_TIF = "reconstruction_result/ORTHO_REFERENCER.tif"
OUTPUT_HTML = "orth_map_hybride.html"

# =========================
# LECTURE DE L’ORTHOPHOTO
# =========================
with rasterio.open(ORTHO_TIF) as src:
    bounds = src.bounds
    crs = src.crs
    data = src.read([1, 2, 3])  # RGB

# Normalisation
data = np.transpose(data, (1, 2, 0))
data = (data / data.max() * 255).astype(np.uint8)

# =========================
# CONVERSION DES BOUNDS EN WGS84
# =========================
if crs.to_string() != "EPSG:4326":
    west, south, east, north = transform_bounds(
        crs, "EPSG:4326",
        bounds.left, bounds.bottom,
        bounds.right, bounds.top
    )
else:
    west, south, east, north = bounds.left, bounds.bottom, bounds.right, bounds.top

# =========================
# CARTE HYBRIDE DRONE
# =========================
center_lat = (north + south) / 2
center_lon = (east + west) / 2

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=22,
    control_scale=True
)

# 🛰️ Satellite ESRI
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Satellite (ESRI)",
    max_zoom=22,
    overlay=False,
    control=True
).add_to(m)

# 🏷️ Labels (routes, villes)
folium.TileLayer(
    tiles="https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Labels",
    overlay=True,
    control=True
).add_to(m)

# 🌾 Orthophoto drone
folium.raster_layers.ImageOverlay(
    image=data,
    bounds=[[south, west], [north, east]],
    opacity=0.85,
    name="Orthophoto Drone"
).add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

# =========================
# SAUVEGARDE
# =========================
m.save(OUTPUT_HTML)

print(f"✅ Carte hybride drone créée : {OUTPUT_HTML}")
