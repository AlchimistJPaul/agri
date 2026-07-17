import rasterio
import pandas as pd
from pyproj import Transformer

ORTHO_PATH = "orthophoto_finale2.tif"
CSV_PATH = "test7/metadata.csv"

# 1️⃣ Lire l’orthophoto
with rasterio.open(ORTHO_PATH) as src:
    crs_ortho = src.crs
    bounds = src.bounds
    print("===== ORTHOPHOTO =====")
    print("CRS :", crs_ortho)
    print("Bounds :", bounds)

# 2️⃣ Lire les centres GPS des images
df = pd.read_csv(CSV_PATH)

# 3️⃣ Convertir GPS → UTM
transformer = Transformer.from_crs("EPSG:4326", crs_ortho, always_xy=True)

print("\n===== TEST ALIGNEMENT =====")

inside_count = 0

for i, row in df.iterrows():
    lon = row["longitude"]
    lat = row["latitude"]

    x, y = transformer.transform(lon, lat)

    # Vérifier si le point tombe dans l’orthophoto
    if (bounds.left <= x <= bounds.right) and (bounds.bottom <= y <= bounds.top):
        inside_count += 1
    else:
        print(f"⚠ Image {row['image_name']} hors emprise")

print(f"\nImages dans l’emprise : {inside_count} / {len(df)}")