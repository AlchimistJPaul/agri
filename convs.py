import csv
import re

def dms_to_decimal(dms):
    match = re.match(r'(\d+) deg (\d+)\' ([\d.]+)" ([NSEW])', dms)
    if not match:
        return None
    deg, minutes, seconds, direction = match.groups()
    decimal = float(deg) + float(minutes)/60 + float(seconds)/3600
    if direction in ['S', 'W']:
        decimal *= -1
    return decimal

with open("gps_raw.csv", newline='', encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

with open("gps_colmap.txt", "w") as out:
    out.write("image_name latitude longitude altitude\n")
    for r in rows:
        lat = dms_to_decimal(r["GPSLatitude"])
        lon = dms_to_decimal(r["GPSLongitude"])
        alt = float(re.findall(r"[\d.]+", r["GPSAltitude"])[0])
        name = r["FileName"]

        if lat is None or lon is None:
            continue

        out.write(f"{name} {lat:.8f} {lon:.8f} {alt:.2f}\n")

print("✅ Fichier gps_colmap.txt prêt pour COLMAP")
