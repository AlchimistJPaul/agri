# ==========================================================
# EXTRACTION METADONNEES + GPS
# SAUVEGARDE CSV
# CARTE INTERACTIVE DRONE
# ==========================================================

import os
import glob
import exifread
import pandas as pd
import folium

# ----------------------------------------------------------
# Conversion EXIF -> degrés décimaux
# ----------------------------------------------------------
def convertir_exif_en_degres(valeur):
    try:
        d = float(valeur.values[0].num) / float(valeur.values[0].den)
        m = float(valeur.values[1].num) / float(valeur.values[1].den)
        s = float(valeur.values[2].num) / float(valeur.values[2].den)
        return d + (m / 60.0) + (s / 3600.0)
    except Exception:
        return None


# ----------------------------------------------------------
# Lecture métadonnées image
# ----------------------------------------------------------
def lire_metadonnees_image(image_path):

    infos = {
        "image": os.path.basename(image_path),
        "latitude": None,
        "longitude": None
    }

    try:
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)

        # Ajouter toutes les métadonnées
        for tag in tags:
            infos[tag] = str(tags[tag])

        # --- Extraction GPS ---
        gps_lat = None
        gps_lon = None

        if "GPS GPSLatitude" in tags and "GPS GPSLongitude" in tags:

            gps_lat = convertir_exif_en_degres(tags["GPS GPSLatitude"])
            gps_lon = convertir_exif_en_degres(tags["GPS GPSLongitude"])

            # Gestion N/S
            if "GPS GPSLatitudeRef" in tags:
                if str(tags["GPS GPSLatitudeRef"]) != "N":
                    gps_lat = -gps_lat

            # Gestion E/W
            if "GPS GPSLongitudeRef" in tags:
                if str(tags["GPS GPSLongitudeRef"]) != "E":
                    gps_lon = -gps_lon

        infos["latitude"] = gps_lat
        infos["longitude"] = gps_lon

    except Exception as e:
        print(f"Erreur lecture {image_path} : {e}")

    return infos


# ----------------------------------------------------------
# DOSSIER IMAGES (à adapter)
# ----------------------------------------------------------
dossier_images = r"E:/Multispectral Images on Paddy- Sri Lanka/Multispectral Images on Paddy- Sri Lanka"

chemins = sorted(
    glob.glob(os.path.join(dossier_images, "*.JPG")) +
    glob.glob(os.path.join(dossier_images, "*.jpg"))
)

print(f"Nombre d'images trouvées : {len(chemins)}")

# ----------------------------------------------------------
# EXTRACTION DONNEES
# ----------------------------------------------------------
donnees = [lire_metadonnees_image(c) for c in chemins]

df = pd.DataFrame(donnees)

# Nettoyage noms colonnes (sécurité anti-erreurs)
df.columns = df.columns.str.strip().str.lower()

# Sauvegarde CSV
csv_path = "gps_images_metadata.csv"
df.to_csv(csv_path, index=False)
print(f"CSV sauvegardé : {csv_path}")

# ----------------------------------------------------------
# CREATION CARTE INTERACTIVE
# ----------------------------------------------------------
if "latitude" not in df.columns:
    df["latitude"] = None

if "longitude" not in df.columns:
    df["longitude"] = None

df_valid = df.dropna(subset=["latitude", "longitude"])

print(f"Images avec GPS valide : {len(df_valid)}")

if not df_valid.empty:

    centre_lat = df_valid.iloc[0]["latitude"]
    centre_lon = df_valid.iloc[0]["longitude"]

    ma_carte = folium.Map(
        location=[centre_lat, centre_lon],
        zoom_start=40,
        tiles=None
    )

    # Fond hybride Google
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="Google",
        name="Google Hybrid",
        overlay=False,
        control=True
    ).add_to(ma_carte)

    # Points GPS
    for _, row in df_valid.iterrows():
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=row["image"],
            icon=folium.Icon(color="blue", icon="camera")
        ).add_to(ma_carte)

    # Trajet drone
    points = df_valid[["latitude", "longitude"]].values.tolist()
    folium.PolyLine(
        points,
        color="red",
        weight=3,
        opacity=0.8,
        tooltip="Trajet du drone"
    ).add_to(ma_carte)

    folium.LayerControl().add_to(ma_carte)

    # IMPORTANT pour PyCharm
    ma_carte.save("carte_drone.html")
    print("Carte sauvegardée : carte_drone.html")

else:
    print("⚠️ Aucune coordonnée GPS valide trouvée.")
