import os
import pandas as pd
import rasterio

# =====================================================
# CONFIGURATION
# =====================================================

DOSSIER_IMAGES = r"E:/Multispectral"
FICHIER_SORTIE = "metadata_multispectral.csv"

# =====================================================
# DETECTION DES BANDES
# =====================================================

def detect_band(filename):

    name = filename.upper()

    if "_MS_NIR" in name:
        return "NIR"

    elif "_MS_RE" in name:
        return "RedEdge"

    elif "_MS_R" in name:
        return "Red"

    elif "_MS_G" in name:
        return "Green"

    elif "_D." in name:
        return "RGB"

    return "Unknown"


# =====================================================
# EXTRACTION DES METADONNEES
# =====================================================

data = []

extensions = (".jpg", ".jpeg", ".tif", ".tiff")

for fichier in os.listdir(DOSSIER_IMAGES):

    if not fichier.lower().endswith(extensions):
        continue

    chemin = os.path.join(DOSSIER_IMAGES, fichier)

    try:

        with rasterio.open(chemin) as src:

            largeur = src.width
            hauteur = src.height
            nb_bandes = src.count

            crs = str(src.crs)

            gsd_x = None
            gsd_y = None

            if src.transform:

                gsd_x = abs(src.transform.a)
                gsd_y = abs(src.transform.e)

            tags = src.tags()

            latitude = (
                tags.get("GPSLatitude")
                or tags.get("Composite:GPSLatitude")
                or tags.get("EXIF:GPSLatitude")
            )

            longitude = (
                tags.get("GPSLongitude")
                or tags.get("Composite:GPSLongitude")
                or tags.get("EXIF:GPSLongitude")
            )

            altitude = (
                tags.get("RelativeAltitude")
                or tags.get("AbsoluteAltitude")
                or tags.get("GPSAltitude")
            )

            date = (
                tags.get("DateTime")
                or tags.get("DateTimeOriginal")
            )

            bande = detect_band(fichier)

            data.append([
                fichier,
                bande,
                largeur,
                hauteur,
                nb_bandes,
                crs,
                gsd_x,
                gsd_y,
                latitude,
                longitude,
                altitude,
                date
            ])

            print(f"✓ {fichier}")

    except Exception as e:

        print(f"✗ Erreur : {fichier}")
        print(e)

# =====================================================
# EXPORT CSV
# =====================================================

df = pd.DataFrame(
    data,
    columns=[
        "image",
        "bande",
        "largeur_px",
        "hauteur_px",
        "nb_bandes",
        "crs",
        "gsd_x",
        "gsd_y",
        "latitude",
        "longitude",
        "altitude",
        "date"
    ]
)

df.to_csv(
    FICHIER_SORTIE,
    index=False,
    encoding="utf-8-sig"
)

print("\n====================================")
print("Nombre d'images :", len(df))
print("CSV créé :", FICHIER_SORTIE)
print("====================================")

print(df.head())