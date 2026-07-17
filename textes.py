# Extraction des métadonnées + GPS
#     + Sauvegarde en CSV
#     + Carte interactive hybride
# ==============================

import os
import glob
import exifread
import pandas as pd
import folium
import warnings
warnings.simplefilter("ignore")  # ignore tous les warnings exifread


# ------------------------------------------------
# Fonction : convertir coordonnée EXIF en degrés
# ------------------------------------------------
def convertir_exif_en_degres(valeur):
    d = float(valeur.values[0].num) / float(valeur.values[0].den)
    m = float(valeur.values[1].num) / float(valeur.values[1].den)
    s = float(valeur.values[2].num) / float(valeur.values[2].den)
    return d + (m / 60.0) + (s / 3600.0)

# ------------------------------------------------
# Fonction : lecture métadonnées + GPS
# ------------------------------------------------
def lire_metadonnees_image(image_path):
    """
    Retourne toutes les métadonnées d'une image
    + latitude/longitude si disponibles
    """
    with open(image_path, 'rb') as f:
        tags = exifread.process_file(f, details=True)

    infos = {"image": os.path.basename(image_path)}

    # Ajout de toutes les métadonnées EXIF dans le dictionnaire
    for tag in tags.keys():
        infos[tag] = str(tags[tag])

    # Extraction GPS
    gps_lat, gps_lon = None, None
    possible_lat_keys = ["GPS GPSLatitude", "EXIF GPSLatitude", "GPSLatitude"]
    possible_lon_keys = ["GPS GPSLongitude", "EXIF GPSLongitude", "GPSLongitude"]
    possible_lat_ref  = ["GPS GPSLatitudeRef", "EXIF GPSLatitudeRef", "GPSLatitudeRef"]
    possible_lon_ref  = ["GPS GPSLongitudeRef", "EXIF GPSLongitudeRef", "GPSLongitudeRef"]

    for key in possible_lat_keys:
        if key in tags:
            gps_lat = convertir_exif_en_degres(tags[key])
            break

    for key in possible_lon_keys:
        if key in tags:
            gps_lon = convertir_exif_en_degres(tags[key])
            break

    if gps_lat is not None and gps_lon is not None:
        for key in possible_lat_ref:
            if key in tags and tags[key].values != "N":
                gps_lat = -gps_lat
        for key in possible_lon_ref:
            if key in tags and tags[key].values != "E":
                gps_lon = -gps_lon

        infos["latitude"] = gps_lat
        infos["longitude"] = gps_lon
    else:
        infos["latitude"] = None
        infos["longitude"] = None

    return infos

# ------------------------------------------------
# Extraction sur dossier
# ------------------------------------------------
dossier_images = "images_triees/unknown_band"  # <-- adapte
chemins = sorted(glob.glob(os.path.join(dossier_images, "*.JPG")) +
                 glob.glob(os.path.join(dossier_images, "*.jpg")))

donnees = [lire_metadonnees_image(c) for c in chemins]

# Sauvegarde en CSV
df = pd.DataFrame(donnees)
csv_path = "gps_images_metadata.csv"
df.to_csv(csv_path, index=False)
print(f"Toutes les métadonnées sauvegardées dans : {csv_path}")

# ------------------------------------------------
# Carte interactive hybride
# ------------------------------------------------
df_valid = df.dropna(subset=["latitude", "longitude"])

if not df_valid.empty:
    centre_lat, centre_lon = df_valid.iloc[0]["latitude"], df_valid.iloc[0]["longitude"]
    ma_carte = folium.Map(location=[centre_lat, centre_lon], zoom_start=20, tiles=None)

    # Ajout fond de carte hybride (satellite + labels Google)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="Google",
        name="Google Hybrid",
        overlay=False,
        control=True
    ).add_to(ma_carte)

    # Points images
    for _, row in df_valid.iterrows():
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=row["image"],
            icon=folium.Icon(color="blue", icon="camera")
        ).add_to(ma_carte)

    # Tracé du trajet
    points_trajet = df_valid[["latitude", "longitude"]].values.tolist()
    folium.PolyLine(points_trajet, color="red", weight=3, opacity=0.8,
                    tooltip="Trajet du drone").add_to(ma_carte)

    # Contrôle couches
    folium.LayerControl().add_to(ma_carte)
    html_path = "carte_images_gps.html"
    ma_carte.save(html_path)
    print(f"Carte interactive sauvegardée : {html_path}")

else:
    print(" Aucune coordonnée GPS valide trouvée pour afficher la carte.")
