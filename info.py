from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

def convertir_gps(coord, ref):
    """
    Convertit les coordonnées GPS EXIF en degrés décimaux.
    """
    deg = float(coord[0])
    minute = float(coord[1])
    seconde = float(coord[2])

    decimal = deg + minute / 60 + seconde / 3600

    if ref in ['S', 'W']:
        decimal *= -1

    return decimal

def extraire_exif(image_path):
    image = Image.open(image_path)
    exif = image._getexif()

    if exif is None:
        print("Aucune donnée EXIF trouvée.")
        return

    exif_data = {}
    gps_data = {}

    for tag_id, value in exif.items():
        tag = TAGS.get(tag_id, tag_id)

        if tag == "GPSInfo":
            for gps_tag_id in value:
                gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                gps_data[gps_tag] = value[gps_tag_id]
        else:
            exif_data[tag] = value

    print("\n===== MÉTADONNÉES EXIF =====")
    for key, value in exif_data.items():
        print(f"{key}: {value}")

    if gps_data:
        print("\n===== INFORMATIONS GPS =====")

        lat = convertir_gps(
            gps_data['GPSLatitude'],
            gps_data['GPSLatitudeRef']
        )

        lon = convertir_gps(
            gps_data['GPSLongitude'],
            gps_data['GPSLongitudeRef']
        )

        altitude = None
        if 'GPSAltitude' in gps_data:
            altitude = float(gps_data['GPSAltitude'])

        print(f"Latitude  : {lat:.8f}")
        print(f"Longitude : {lon:.8f}")

        if altitude is not None:
            print(f"Altitude  : {altitude:.2f} m")

        return {
            "latitude": lat,
            "longitude": lon,
            "altitude": altitude
        }

# Exemple
image_path = "E:/mission_RVB/DJI_0072.JPG"
infos = extraire_exif(image_path)