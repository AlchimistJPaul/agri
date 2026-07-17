"""
================================================================================
  EXTRACTION MÉTADONNÉES EXIF + GPS — IMAGERIE DRONE
================================================================================
  Description  : Parcourt un dossier d'images JPG, extrait toutes les
                 métadonnées EXIF (appareil, date, exposition, GPS…),
                 sauvegarde un fichier CSV récapitulatif, puis génère
                 une carte interactive HTML (fond satellite hybride Google)
                 avec les positions des prises de vue et le trajet du drone.

  Dépendances  : pip install exifread pandas folium
  Compatibilité: Python 3.8+  |  PyCharm  |  Windows / macOS / Linux

  Auteur       : <Ton nom>
  Date         : <Date>
================================================================================
"""

# ── Imports standard ──────────────────────────────────────────────────────────
import os
import glob
import webbrowser
import logging

# ── Imports tiers ─────────────────────────────────────────────────────────────
try:
    import exifread
    import pandas as pd
    import folium
    from folium.plugins import MarkerCluster, MiniMap, Fullscreen
except ImportError as e:
    raise SystemExit(
        f"\n[ERREUR] Bibliothèque manquante : {e}\n"
        "Installez les dépendances avec :\n"
        "  pip install exifread pandas folium\n"
    )

# ── Configuration du journal (logging) ────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ==============================================================================
#  PARAMÈTRES — à adapter selon votre environnement
# ==============================================================================

# Dossier contenant les images JPG du drone
DOSSIER_IMAGES = r"E:/Multispectral"   # ← modifiez ici

# Fichier CSV de sortie (métadonnées complètes)
CSV_SORTIE = "gps_images_metadata.csv"

# Fichier HTML de la carte interactive
CARTE_HTML = "carte_drone.html"

# Ouvrir automatiquement la carte dans le navigateur après génération
OUVRIR_NAVIGATEUR = True


# ==============================================================================
#  FONCTIONS UTILITAIRES
# ==============================================================================

def convertir_exif_en_degres(tag_valeur) -> float:
    """
    Convertit une coordonnée GPS stockée au format EXIF (degrés / minutes /
    secondes, chacun sous forme de fraction rationnelle) en décimal flottant.

    Paramètre
    ---------
    tag_valeur : objet exifread.classes.IfdTag
        Tag GPS renvoyé par exifread contenant une liste de 3 ratios (D, M, S).

    Retour
    ------
    float : coordonnée en degrés décimaux.

    Exemple
    -------
    [48/1, 51/1, 3060/100]  →  48 + 51/60 + 30.60/3600  ≈ 48.8668°
    """
    def ratio_vers_float(ratio):
        """Divise numérateur / dénominateur en gérant la division par zéro."""
        return float(ratio.num) / float(ratio.den) if ratio.den != 0 else 0.0

    d, m, s = (ratio_vers_float(tag_valeur.values[i]) for i in range(3))
    return d + (m / 60.0) + (s / 3600.0)


def extraire_gps(tags: dict) -> tuple[float | None, float | None]:
    """
    Parcourt les clés GPS candidates dans un dictionnaire de tags EXIF et
    retourne la latitude / longitude en degrés décimaux signés (négatif = S/W).

    Paramètres
    ----------
    tags : dict
        Dictionnaire renvoyé par exifread.process_file().

    Retour
    ------
    (latitude, longitude) : tuple de deux float, ou (None, None) si absent.
    """
    # Noms de clés possibles selon les fabricants / versions EXIF
    cles_lat     = ["GPS GPSLatitude",    "EXIF GPSLatitude",    "GPSLatitude"]
    cles_lon     = ["GPS GPSLongitude",   "EXIF GPSLongitude",   "GPSLongitude"]
    cles_lat_ref = ["GPS GPSLatitudeRef", "EXIF GPSLatitudeRef", "GPSLatitudeRef"]
    cles_lon_ref = ["GPS GPSLongitudeRef","EXIF GPSLongitudeRef","GPSLongitudeRef"]

    lat = next(
        (convertir_exif_en_degres(tags[k]) for k in cles_lat if k in tags),
        None,
    )
    lon = next(
        (convertir_exif_en_degres(tags[k]) for k in cles_lon if k in tags),
        None,
    )

    if lat is None or lon is None:
        return None, None

    # Application du signe selon la référence (N/S et E/W)
    if any(tags.get(k, None) and tags[k].values == "S" for k in cles_lat_ref):
        lat = -lat
    if any(tags.get(k, None) and tags[k].values == "W" for k in cles_lon_ref):
        lon = -lon

    return lat, lon


def lire_metadonnees_image(chemin_image: str) -> dict:
    """
    Ouvre une image et extrait l'intégralité de ses métadonnées EXIF ainsi que
    les coordonnées GPS calculées en degrés décimaux.

    Paramètre
    ---------
    chemin_image : str
        Chemin absolu vers le fichier JPG à analyser.

    Retour
    ------
    dict : clés = nom du tag EXIF (str), valeurs = valeur du tag (str).
           Deux clés supplémentaires : "latitude" et "longitude" (float ou None).
           Première clé "image" = nom de fichier sans chemin.
    """
    infos = {"image": os.path.basename(chemin_image)}

    try:
        with open(chemin_image, "rb") as f:
            # details=True  → inclut les tags MakerNote (données fabricant)
            # stop_tag=None → lit tous les tags sans s'arrêter
            tags = exifread.process_file(f, details=True)
    except (OSError, Exception) as e:
        log.warning("Impossible de lire '%s' : %s", chemin_image, e)
        infos["latitude"] = None
        infos["longitude"] = None
        return infos

    # Copie de tous les tags EXIF sous forme de chaînes lisibles
    infos.update({tag: str(valeur) for tag, valeur in tags.items()})

    # Extraction et calcul des coordonnées GPS
    infos["latitude"], infos["longitude"] = extraire_gps(tags)

    return infos


# ==============================================================================
#  GÉNÉRATION DE LA CARTE INTERACTIVE
# ==============================================================================

def creer_carte(df_valide: pd.DataFrame, chemin_html: str) -> None:
    """
    Génère une carte Folium avec :
      - Fond satellite hybride Google (photo aérienne + labels routiers)
      - Un marqueur par image géolocalisée (popup = nom du fichier)
      - Un tracé rouge du trajet du drone (PolyLine)
      - Cluster de marqueurs pour les zones denses
      - Mini-carte de localisation
      - Bouton plein-écran

    Paramètres
    ----------
    df_valide  : DataFrame ne contenant que les lignes avec lat/lon valides.
    chemin_html: Chemin de sortie du fichier HTML.
    """
    # Centre de la carte sur la première image
    centre = [df_valide.iloc[0]["latitude"], df_valide.iloc[0]["longitude"]]

    carte = folium.Map(location=centre, zoom_start=18, tiles=None)

    # ── Fonds de carte ────────────────────────────────────────────────────────

    # Satellite pur (sans étiquettes)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="© Google",
        name="🛰  Satellite",
        overlay=False,
        control=True,
    ).add_to(carte)

    # Hybride (satellite + noms de rues — couche par défaut)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="© Google",
        name="🛰  Hybride (défaut)",
        overlay=False,
        control=True,
        show=True,
    ).add_to(carte)

    # Plan classique OpenStreetMap
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🗺  Plan OSM",
        overlay=False,
        control=True,
    ).add_to(carte)

    # ── Cluster de marqueurs (évite la surcharge visuelle) ────────────────────
    cluster = MarkerCluster(name="📷  Photos drone").add_to(carte)

    for _, ligne in df_valide.iterrows():
        folium.Marker(
            location=[ligne["latitude"], ligne["longitude"]],
            popup=folium.Popup(
                f"<b>{ligne['image']}</b><br>"
                f"Lat : {ligne['latitude']:.6f}<br>"
                f"Lon : {ligne['longitude']:.6f}",
                max_width=250,
            ),
            tooltip=ligne["image"],
            icon=folium.Icon(color="blue", icon="camera", prefix="fa"),
        ).add_to(cluster)

    # ── Tracé du trajet ───────────────────────────────────────────────────────
    points_trajet = df_valide[["latitude", "longitude"]].values.tolist()
    folium.PolyLine(
        locations=points_trajet,
        color="#FF3B3B",
        weight=3,
        opacity=0.85,
        tooltip="Trajet du drone",
    ).add_to(carte)

    # Marqueur de départ (vert) et d'arrivée (rouge)
    folium.Marker(
        location=points_trajet[0],
        tooltip="▶ Départ",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(carte)
    folium.Marker(
        location=points_trajet[-1],
        tooltip="⏹ Arrivée",
        icon=folium.Icon(color="red", icon="stop", prefix="fa"),
    ).add_to(carte)

    # ── Plugins d'interface ───────────────────────────────────────────────────
    MiniMap(toggle_display=True).add_to(carte)   # mini-carte en bas à droite
    Fullscreen().add_to(carte)                   # bouton plein-écran
    folium.LayerControl(collapsed=False).add_to(carte)

    # ── Sauvegarde ────────────────────────────────────────────────────────────
    carte.save(chemin_html)
    log.info("Carte sauvegardée → %s", os.path.abspath(chemin_html))


# ==============================================================================
#  POINT D'ENTRÉE PRINCIPAL
# ==============================================================================

def main() -> None:
    """
    Orchestre le pipeline complet :
      1. Découverte des images JPG dans DOSSIER_IMAGES
      2. Extraction des métadonnées EXIF de chaque image
      3. Sauvegarde du tableau complet en CSV
      4. Génération de la carte interactive (si coordonnées GPS disponibles)
      5. Ouverture automatique de la carte dans le navigateur (optionnel)
    """

    # ── 1. Découverte des images ───────────────────────────────────────────────
    if not os.path.isdir(DOSSIER_IMAGES):
        raise FileNotFoundError(
            f"Dossier introuvable : '{DOSSIER_IMAGES}'\n"
            "Vérifiez la variable DOSSIER_IMAGES en haut du script."
        )

    chemins = sorted(
        glob.glob(os.path.join(DOSSIER_IMAGES, "*.JPG"))
        + glob.glob(os.path.join(DOSSIER_IMAGES, "*.jpg"))
    )

    if not chemins:
        raise FileNotFoundError(
            f"Aucun fichier JPG trouvé dans : '{DOSSIER_IMAGES}'"
        )

    log.info("%d image(s) trouvée(s) dans '%s'", len(chemins), DOSSIER_IMAGES)

    # ── 2. Extraction des métadonnées ─────────────────────────────────────────
    log.info("Extraction des métadonnées EXIF en cours…")
    donnees = []
    for chemin in chemins:
        donnees.append(lire_metadonnees_image(chemin))
        log.debug("  ✓ %s", os.path.basename(chemin))

    # ── 3. Sauvegarde CSV ─────────────────────────────────────────────────────
    df = pd.DataFrame(donnees)
    df.to_csv(CSV_SORTIE, index=False, encoding="utf-8-sig")  # utf-8-sig → Excel FR
    log.info("Métadonnées sauvegardées → %s  (%d lignes)", CSV_SORTIE, len(df))

    # ── 4. Génération de la carte ─────────────────────────────────────────────
    df_gps = df.dropna(subset=["latitude", "longitude"])
    nb_sans_gps = len(df) - len(df_gps)

    if nb_sans_gps:
        log.warning("%d image(s) sans coordonnées GPS (ignorée(s) sur la carte).", nb_sans_gps)

    if df_gps.empty:
        log.error("Aucune coordonnée GPS valide trouvée. La carte ne sera pas générée.")
        return

    log.info("%d image(s) géolocalisée(s) → génération de la carte…", len(df_gps))
    creer_carte(df_gps, CARTE_HTML)

    # ── 5. Ouverture du navigateur ────────────────────────────────────────────
    if OUVRIR_NAVIGATEUR:
        url = "file:///" + os.path.abspath(CARTE_HTML).replace("\\", "/")
        webbrowser.open(url)
        log.info("Carte ouverte dans le navigateur.")

    log.info("Pipeline terminé avec succès.")


# Point d'entrée Python standard
if __name__ == "__main__":
    main()