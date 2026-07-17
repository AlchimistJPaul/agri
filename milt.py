#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
================================================================================
  EXTRACTION MÉTADONNÉES EXIF + GPS — IMAGERIE DRONE
================================================================================
  Affiche le trajet du drone (ligne) et la position de chaque prise de vue.
  Version avec toutes les améliorations visuelles et techniques.
================================================================================
"""

import os
import sys
import argparse
import logging
import webbrowser
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Optional, Tuple, List, Any

# Tiers
try:
    import exifread
    import pandas as pd
    import folium
    from folium.plugins import MarkerCluster, MiniMap, Fullscreen, PolyLineTextPath, MeasureControl
    from tqdm import tqdm
except ImportError as e:
    raise SystemExit(
        f"\n[ERREUR] Bibliothèque manquante : {e}\n"
        "pip install exifread pandas folium tqdm\n"
    )

# Configuration logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ==============================================================================
#  CONVERSION GPS
# ==============================================================================

def ratio_to_float(ratio) -> float:
    if ratio is None or ratio.den == 0:
        return 0.0
    return float(ratio.num) / float(ratio.den)


def dms_to_decimal(deg, min, sec) -> float:
    return deg + (min / 60.0) + (sec / 3600.0)


def parse_gps_tag(tag_value) -> Optional[float]:
    if tag_value is None:
        return None
    if hasattr(tag_value, 'values') and isinstance(tag_value.values, (list, tuple)) and len(tag_value.values) >= 3:
        d = ratio_to_float(tag_value.values[0])
        m = ratio_to_float(tag_value.values[1])
        s = ratio_to_float(tag_value.values[2])
        return dms_to_decimal(d, m, s)
    if isinstance(tag_value, str):
        import re
        parts = re.findall(r"(\d+\.?\d*)/?(\d*)", tag_value)
        if parts:
            try:
                d = float(parts[0][0]) / (float(parts[0][1]) if parts[0][1] else 1)
                m = float(parts[1][0]) / (float(parts[1][1]) if parts[1][1] else 1) if len(parts) > 1 else 0
                s = float(parts[2][0]) / (float(parts[2][1]) if parts[2][1] else 1) if len(parts) > 2 else 0
                return dms_to_decimal(d, m, s)
            except (ValueError, IndexError):
                pass
    try:
        return float(tag_value)
    except (TypeError, ValueError):
        return None


def extraire_gps_et_altitude(tags: Dict) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    lat_keys = ["GPS GPSLatitude", "EXIF GPSLatitude", "GPSLatitude"]
    lon_keys = ["GPS GPSLongitude", "EXIF GPSLongitude", "GPSLongitude"]
    lat_ref_keys = ["GPS GPSLatitudeRef", "EXIF GPSLatitudeRef", "GPSLatitudeRef"]
    lon_ref_keys = ["GPS GPSLongitudeRef", "EXIF GPSLongitudeRef", "GPSLongitudeRef"]
    alt_keys = ["GPS GPSAltitude", "EXIF GPSAltitude", "GPSAltitude"]

    lat = None
    for k in lat_keys:
        if k in tags:
            lat = parse_gps_tag(tags[k])
            if lat is not None:
                break
    if lat is not None:
        for k in lat_ref_keys:
            if k in tags and tags[k].values in ('S', 's'):
                lat = -lat
                break

    lon = None
    for k in lon_keys:
        if k in tags:
            lon = parse_gps_tag(tags[k])
            if lon is not None:
                break
    if lon is not None:
        for k in lon_ref_keys:
            if k in tags and tags[k].values in ('W', 'w'):
                lon = -lon
                break

    alt = None
    for k in alt_keys:
        if k in tags:
            alt_val = tags[k]
            if hasattr(alt_val, 'values'):
                alt = ratio_to_float(alt_val.values[0]) if alt_val.values else None
            else:
                alt = parse_gps_tag(alt_val)
            if alt is not None:
                break

    # Validation
    if lat is not None and not (-90.0 <= lat <= 90.0):
        lat = None
    if lon is not None and not (-180.0 <= lon <= 180.0):
        lon = None
    if alt is not None and alt < -500:
        alt = None
    return lat, lon, alt


def extraire_date_heure(tags: Dict) -> Optional[str]:
    date_keys = ["EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"]
    for k in date_keys:
        if k in tags:
            val = str(tags[k])
            try:
                dt = datetime.strptime(val, "%Y:%m:%d %H:%M:%S")
                return dt.isoformat()
            except ValueError:
                return val
    return None


def lire_metadonnees_image(chemin: Path) -> Dict[str, Any]:
    infos = {"image": chemin.name, "chemin": str(chemin), "latitude": None, "longitude": None, "altitude": None, "date": None}
    try:
        with chemin.open("rb") as f:
            tags = exifread.process_file(f, details=True)
    except Exception as e:
        log.warning("Impossible de lire '%s' : %s", chemin.name, e)
        return infos

    lat, lon, alt = extraire_gps_et_altitude(tags)
    infos["latitude"] = lat
    infos["longitude"] = lon
    infos["altitude"] = alt
    infos["date"] = extraire_date_heure(tags)
    infos.update({tag: str(valeur) for tag, valeur in tags.items()})
    return infos


# ==============================================================================
#  CRÉATION DE LA CARTE AVEC LIGNE ET POINTS VISIBLES
# ==============================================================================

def creer_carte_avancee(df_gps: pd.DataFrame, chemin_html: Path,
                        ligne_epaisseur: int = 4,
                        couleur_ligne: str = None,
                        marker_taille: int = 8,
                        zoom_defaut: int = 9,
                        afficher_numeros: bool = True) -> None:
    """
    Génère une carte avec :
      - Ligne de trajet (couleur unie ou dégradé selon altitude)
      - Marqueurs pour chaque photo (avec popup détaillé)
      - Option : numéro d'ordre sur la ligne (avec PolyLineTextPath)
      - Fond satellite hybride + contrôle de calques
      - Mini-carte, mesure, plein écran
    """
    if df_gps.empty:
        log.warning("Aucune donnée GPS pour la carte.")
        return

    centre = [df_gps.iloc[0]["latitude"], df_gps.iloc[0]["longitude"]]
    carte = folium.Map(location=centre, zoom_start=zoom_defaut, tiles=None)

    # --- Fonds de carte ---
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
        attr="© Google",
        name="🛰 Hybride (routes + satellite)",
        show=True,
    ).add_to(carte)
    folium.TileLayer(
        tiles="https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        attr="© Google",
        name="🛰 Satellite pur",
    ).add_to(carte)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="ESRI",
        name="🌍 ESRI Satellite",
    ).add_to(carte)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="🗺 Plan OSM",
    ).add_to(carte)

    # --- Cluster de marqueurs (position des caméras) ---
    cluster = MarkerCluster(name="📷 Positions des caméras",
                            options={"maxClusterRadius": 30, "disableClusteringAtZoom": 17}).add_to(carte)

    for idx, (_, row) in enumerate(df_gps.iterrows(), start=1):
        # Popup enrichi
        popup_text = f"""
        <div style="font-family: monospace; min-width: 200px;">
        <b>{row['image']}</b><br>
        🎯 Point #{idx}<br>
        📍 Lat: {row['latitude']:.6f}<br>
        📍 Lon: {row['longitude']:.6f}<br>
        """
        if pd.notna(row.get('altitude')):
            popup_text += f"⛰ Alt: {row['altitude']:.1f} m<br>"
        if pd.notna(row.get('date')):
            popup_text += f"📅 {row['date']}<br>"
        popup_text += "</div>"

        # Icône caméra avec numéro (si on veut un marqueur personnalisé)
        # Utilisation d'un marqueur simple mais avec tooltip numéro
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup_text, max_width=300),
            tooltip=f"#{idx} - {row['image']}",
            icon=folium.Icon(color="blue", icon="camera", prefix="fa", icon_size=(marker_taille, marker_taille)),
        ).add_to(cluster)

    # --- Tracé de la ligne (trajet du drone) ---
    points = df_gps[["latitude", "longitude"]].values.tolist()
    if len(points) < 2:
        log.warning("Moins de 2 points, pas de ligne tracée.")
    else:
        # Choix de la couleur : dégradé par altitude ou couleur unie
        if couleur_ligne is None and "altitude" in df_gps.columns and df_gps["altitude"].notna().any():
            # Dégradé du bleu (bas) au rouge (haut)
            alt_min = df_gps["altitude"].min()
            alt_max = df_gps["altitude"].max()
            if alt_max > alt_min:
                for i in range(len(points) - 1):
                    alt1 = df_gps.iloc[i]["altitude"]
                    alt2 = df_gps.iloc[i+1]["altitude"]
                    alt_moy = (alt1 + alt2) / 2 if pd.notna(alt1) and pd.notna(alt2) else alt_min
                    ratio = (alt_moy - alt_min) / (alt_max - alt_min)
                    couleur = f"#{int(ratio*255):02x}{int((1-ratio)*255):02x}{80:02x}"  # rouge-bleu
                    folium.PolyLine(
                        locations=[points[i], points[i+1]],
                        color=couleur,
                        weight=ligne_epaisseur,
                        opacity=0.9,
                        tooltip=f"Segment {i+1} → Alt moy. {alt_moy:.0f} m",
                    ).add_to(carte)
                # Légende du dégradé (optionnel)
                colormap = folium.LinearColormap(colors=['blue', 'red'], vmin=alt_min, vmax=alt_max,
                                                 caption='Altitude (mètres)')
                colormap.add_to(carte)
            else:
                folium.PolyLine(points, color="red", weight=ligne_epaisseur, opacity=0.9, tooltip="Trajet du drone").add_to(carte)
        else:
            # Couleur unie spécifiée ou par défaut rouge vif
            final_color = couleur_ligne if couleur_ligne else "#FF3B3B"
            folium.PolyLine(points, color=final_color, weight=ligne_epaisseur, opacity=0.9, tooltip="Trajet du drone").add_to(carte)

        # Ajout des numéros d'ordre sur la ligne (plugin PolyLineTextPath)
        if afficher_numeros and len(points) > 1:
            # Création d'une polyligne séparée pour les textes (car le plugin ajoute un texte le long)
            # On utilise un objet PolyLine avec un attribut spécial
            line_for_text = folium.PolyLine(locations=points, color=None, weight=0)  # invisible
            # On ajoute des textes tous les X mètres ou à chaque point ?
            # Pour simplifier, on ajoute le numéro à chaque point via un marqueur texte ?
            # Alternative : ajouter un marqueur simple avec le numéro à côté de chaque point
            for idx, pt in enumerate(points, start=1):
                folium.map.Marker(
                    location=pt,
                    icon=folium.DivIcon(html=f'<div style="font-size: 12pt; font-weight: bold; color: black; text-shadow: 1px 1px white;">{idx}</div>'),
                    tooltip=f"Point {idx}"
                ).add_to(carte)

    # --- Marqueurs de départ et arrivée (renforcés) ---
    folium.Marker(
        points[0],
        tooltip="🟢 DÉPART",
        icon=folium.Icon(color="green", icon="play-circle", prefix="fa", icon_size=(30, 30)),
    ).add_to(carte)
    if len(points) > 1:
        folium.Marker(
            points[-1],
            tooltip="🔴 ARRIVÉE",
            icon=folium.Icon(color="red", icon="stop-circle", prefix="fa", icon_size=(30, 30)),
        ).add_to(carte)

    # --- Outils de mesure et navigation ---
    MeasureControl(position='topleft', primary_length_unit='meters', secondary_length_unit='kilometers').add_to(carte)
    MiniMap(toggle_display=True, position='bottomright').add_to(carte)
    Fullscreen(position='topright').add_to(carte)
    folium.LayerControl(collapsed=False).add_to(carte)

    # Sauvegarde
    carte.save(str(chemin_html))
    log.info("Carte sauvegardée → %s (zoom par défaut = %d)", chemin_html.absolute(), zoom_defaut)


# ==============================================================================
#  PIPELINE PRINCIPAL
# ==============================================================================

def extraire_toutes_metadonnees(chemins_images: List[Path], workers: int = 4) -> pd.DataFrame:
    donnees = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(lire_metadonnees_image, p): p for p in chemins_images}
        with tqdm(total=len(chemins_images), desc="Extraction EXIF", unit="img") as pbar:
            for future in as_completed(futures):
                donnees.append(future.result())
                pbar.update(1)
    return pd.DataFrame(donnees)


def main():
    parser = argparse.ArgumentParser(description="Carte drone avec ligne et positions caméras")
    parser.add_argument("dossier", nargs="?", default=None, help="Dossier contenant les images")
    parser.add_argument("-r", "--recursive", action="store_true", help="Parcourt les sous-dossiers")
    parser.add_argument("-o", "--output", default="gps_metadata.csv", help="CSV de sortie")
    parser.add_argument("-m", "--map", default="carte_drone.html", help="Fichier HTML de la carte")
    parser.add_argument("--ligne-epaisseur", type=int, default=4, help="Épaisseur de la ligne (pixels)")
    parser.add_argument("--couleur-ligne", default=None, help="Couleur fixe de la ligne (ex: '#FF0000')")
    parser.add_argument("--zoom", type=int, default=19, help="Zoom par défaut (18-21)")
    parser.add_argument("--workers", type=int, default=4, help="Nombre de threads")
    parser.add_argument("--no-numeros", action="store_true", help="Ne pas afficher les numéros des points")
    parser.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir la carte")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.getLogger().setLevel(args.log_level)

    # Déterminer dossier
    if args.dossier:
        dossier = Path(args.dossier)
    else:
        dossier = Path(r"E:/Multispectral")  # à modifier selon votre cas
    if not dossier.exists():
        log.error("Dossier introuvable : %s", dossier)
        sys.exit(1)

    pattern = "**/*.jp*g" if args.recursive else "*.jp*g"
    chemins = sorted(dossier.glob(pattern))
    chemins = [p for p in chemins if p.suffix.lower() in (".jpg", ".jpeg")]
    if not chemins:
        log.error("Aucune image JPG/JPEG dans %s", dossier)
        sys.exit(1)
    log.info("%d image(s) trouvée(s)", len(chemins))

    df = extraire_toutes_metadonnees(chemins, workers=args.workers)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    log.info("Métadonnées sauvegardées → %s", args.output)

    df_gps = df.dropna(subset=["latitude", "longitude"])
    if df_gps.empty:
        log.error("Aucune coordonnée GPS valide. Carte non générée.")
        return

    log.info("%d points GPS → création de la carte avec ligne et marqueurs", len(df_gps))
    creer_carte_avancee(
        df_gps,
        Path(args.map),
        ligne_epaisseur=args.ligne_epaisseur,
        couleur_ligne=args.couleur_ligne,
        zoom_defaut=args.zoom,
        afficher_numeros=not args.no_numeros,
    )

    if not args.no_browser:
        webbrowser.open(f"file:///{Path(args.map).absolute().as_posix()}")
        log.info("Carte ouverte dans le navigateur.")

    log.info("Terminé.")


if __name__ == "__main__":
    main()