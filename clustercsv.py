"""
=============================================================================
PIPELINE D'ANALYSE DE STRESS VÉGÉTAL — IMAGE MULTISPECTRALE GEOTIFF
=============================================================================
Indices calculés :
  - Stress hydrique   : NDWI  (NIR, SWIR)
  - Stress azoté      : NDRE  (NIR, RedEdge)
  - Stress phosphate  : PSRI  (Red, Green, RedEdge)
  - Stress thermique  : NormT (bande thermique TIR optionnelle)
  - NDVI              : masque végétation

Clustering non supervisé :
  - Méthode Elbow     : nombre optimal de clusters automatique
  - K-Means           : classification rapide et robuste
  - DBSCAN            : détection de zones de stress irrégulières
  - Gaussian Mixture  : probabilités d'appartenance par cluster

Sorties :
  - stress_indices.csv     : indices par pixel + coordonnées GPS
  - stress_clustered.csv   : CSV enrichi avec labels de clusters
  - stress_map_kmeans.tif  : raster GeoTIFF carte K-Means
  - stress_map_gmm.tif     : raster GeoTIFF carte GMM
  - elbow_curve.png        : courbe Elbow pour choix optimal de k
  - stress_map_visual.png  : carte de stress colorée pour visualisation

Configuration :
  Adaptez la section CONFIG ci-dessous à votre image.
=============================================================================
"""

# ─────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import rasterio
from rasterio.transform import xy as rasterio_xy
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────
# CONFIG — À ADAPTER À VOTRE IMAGE
# ─────────────────────────────────────────────────
CONFIG = {
    # Chemin vers votre GeoTIFF multispectral
    "image_path": "tiff.tif",

    # Numéros de bandes (index 1-based, comme dans rasterio)
    # Mettez None si une bande n'est pas disponible dans votre image
    "bands": {
        "green":    1,   # Bande verte (~550 nm)
        "red":      4,   # Bande rouge (~670 nm)
        "red_edge": 3,   # Red Edge   (~710–730 nm)
        "nir":      2,   # NIR        (~800 nm)
        "swir":     5,   # SWIR       (~1600 nm)
        "thermal":  None # TIR (thermique) — None si absent
    },

    # Seuil NDVI : pixels < seuil exclus du CSV (non-végétation)
    "ndvi_threshold": 0.2,

    # Algorithme de clustering principal : "kmeans", "dbscan", ou "gmm"
    "clustering_method": "kmeans",

    # Nombre de clusters (si None → déterminé automatiquement par Elbow)
    "n_clusters": None,
    "k_min": 2,   # Plage de recherche Elbow (min)
    "k_max": 10,  # Plage de recherche Elbow (max)

    # Paramètres DBSCAN (utilisés si clustering_method = "dbscan")
    "dbscan_eps": 0.5,
    "dbscan_min_samples": 10,

    # Dossier de sortie
    "output_dir": "outputs_stress"
}

# Palette de couleurs pour les clusters (stress croissant)
CLUSTER_COLORS = [
    "#4CAF50",  # Vert    — sans stress
    "#FFC107",  # Ambre   — stress faible
    "#FF5722",  # Orange  — stress modéré
    "#9C27B0",  # Violet  — stress sévère
    "#F44336",  # Rouge   — stress critique
    "#00BCD4",  # Cyan    — cluster additionnel
    "#795548",  # Brun    — cluster additionnel
    "#607D8B",  # Gris    — cluster additionnel
]

CLUSTER_LABELS = [
    "Sans stress",
    "Stress faible",
    "Stress modéré",
    "Stress sévère",
    "Stress critique",
    "Cluster 5",
    "Cluster 6",
    "Cluster 7",
]


# ─────────────────────────────────────────────────
# FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────────

def safe_index(a, b, eps=1e-10):
    """Calcule (a - b) / (a + b) en évitant la division par zéro."""
    return np.where((a + b) != 0, (a - b) / (a + b + eps), 0.0)


def normalize_band(band):
    """Normalise une bande entre 0 et 1 (pour les indices thermiques bruts)."""
    b_min, b_max = np.nanmin(band), np.nanmax(band)
    if b_max - b_min == 0:
        return np.zeros_like(band, dtype=np.float32)
    return ((band - b_min) / (b_max - b_min)).astype(np.float32)


def load_bands(image_path, band_config):
    """
    Charge toutes les bandes configurées depuis le GeoTIFF.

    Retourne :
        bands (dict) : nom → tableau numpy float32
        profile (dict) : métadonnées rasterio
        transform : transformation affine géoréférencement
        crs : système de coordonnées
    """
    print(f"\n[1/5] Chargement de l'image : {image_path}")
    with rasterio.open(image_path) as src:
        profile  = src.profile
        transform = src.transform
        crs      = src.crs
        shape    = (src.height, src.width)
        print(f"      Taille : {src.width} × {src.height} pixels")
        print(f"      Bandes disponibles : {src.count}")
        print(f"      CRS : {crs}")

        bands = {}
        for name, idx in band_config.items():
            if idx is not None:
                if idx > src.count:
                    print(f"      ⚠ Bande '{name}' (index {idx}) absente → ignorée")
                    bands[name] = None
                else:
                    bands[name] = src.read(idx).astype(np.float32)
                    print(f"      ✓ Bande '{name}' (index {idx}) chargée")
            else:
                bands[name] = None
                print(f"      — Bande '{name}' non configurée")

    return bands, profile, transform, crs, shape


def compute_stress_indices(bands):
    """
    Calcule tous les indices de stress disponibles.

    Indices :
        NDVI   : végétation générale (masque)
        NDWI   : stress hydrique     (NIR, SWIR)
        NDRE   : stress azoté        (NIR, RedEdge)
        PSRI   : stress phosphate    (Red, Green, RedEdge)
        NormT  : stress thermique    (TIR normalisé, si disponible)
    """
    print("\n[2/5] Calcul des indices de stress...")
    indices = {}

    nir  = bands.get("nir")
    swir = bands.get("swir")
    re   = bands.get("red_edge")
    red  = bands.get("red")
    grn  = bands.get("green")
    tir  = bands.get("thermal")

    # NDVI — masque végétation
    if nir is not None and red is not None:
        indices["NDVI"] = safe_index(nir, red)
        print("      ✓ NDVI calculé")
    else:
        raise ValueError("Les bandes NIR et Red sont requises pour le NDVI.")

    # NDWI — stress hydrique
    if nir is not None and swir is not None:
        indices["stress_hydrique_NDWI"] = safe_index(nir, swir)
        print("      ✓ NDWI (stress hydrique) calculé")
    else:
        print("      ⚠ SWIR absent → stress hydrique ignoré")

    # NDRE — stress azoté
    if nir is not None and re is not None:
        indices["stress_azote_NDRE"] = safe_index(nir, re)
        print("      ✓ NDRE (stress azoté) calculé")
    else:
        print("      ⚠ Red Edge absent → stress azoté ignoré")

    # PSRI — stress phosphate (Plant Senescence Reflectance Index)
    # PSRI = (Red - Green) / RedEdge
    # Valeurs élevées → sénescence / carence en phosphate
    if red is not None and grn is not None and re is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            psri = np.where(re != 0, (red - grn) / re, 0.0).astype(np.float32)
        indices["stress_phosphate_PSRI"] = psri
        print("      ✓ PSRI (stress phosphate) calculé")
    else:
        print("      ⚠ Bandes manquantes → stress phosphate ignoré")

    # NormT — stress thermique (TIR normalisé)
    if tir is not None:
        indices["stress_thermique_NormT"] = normalize_band(tir)
        print("      ✓ NormT (stress thermique) calculé")
    else:
        print("      — Bande thermique absente → stress thermique ignoré")

    return indices


def build_dataframe(indices, transform, ndvi_threshold):
    """
    Construit le DataFrame CSV :
      - Filtre les pixels végétaux (NDVI > seuil)
      - Ajoute les coordonnées GPS (longitude, latitude)
      - Une colonne par indice de stress
    """
    print(f"\n[3/5] Construction du CSV (seuil NDVI > {ndvi_threshold})...")

    ndvi = indices["NDVI"]
    mask = ndvi > ndvi_threshold
    rows, cols = np.where(mask)
    n_pixels   = mask.sum()
    print(f"      Pixels végétaux retenus : {n_pixels:,}")

    # Coordonnées géographiques (GPS) de chaque pixel
    xs, ys = rasterio_xy(transform, rows, cols)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)

    data = {
        "pixel_id":  np.arange(n_pixels),
        "row":       rows,
        "col":       cols,
        "longitude": xs,
        "latitude":  ys,
    }

    stress_cols = []
    for name, arr in indices.items():
        if name == "NDVI":
            continue
        data[name] = arr[mask]
        stress_cols.append(name)

    data["NDVI"] = ndvi[mask]

    df = pd.DataFrame(data)
    print(f"      Colonnes : {list(df.columns)}")
    return df, stress_cols, mask, rows, cols


def elbow_method(X_scaled, k_min, k_max, output_dir):
    """
    Méthode Elbow + score silhouette pour choisir le nombre optimal de clusters.
    Sauvegarde la courbe dans elbow_curve.png.
    Retourne le k optimal.
    """
    print(f"\n      Méthode Elbow ({k_min} → {k_max} clusters)...")
    inertias    = []
    silhouettes = []
    k_range     = range(k_min, k_max + 1)

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        if k > 1:
            sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)))
            silhouettes.append(sil)
        else:
            silhouettes.append(0)

    # Détection automatique du coude (dérivée seconde maximale)
    inertias_arr  = np.array(inertias)
    deltas        = np.diff(inertias_arr)
    delta2        = np.diff(deltas)
    optimal_k     = list(k_range)[np.argmax(delta2) + 1]
    sil_k         = list(k_range)[np.argmax(silhouettes)]
    final_k       = sil_k  # score silhouette est plus fiable

    print(f"      Coude (dérivée seconde) : k = {optimal_k}")
    print(f"      Meilleur silhouette     : k = {sil_k}")
    print(f"      → Choix retenu          : k = {final_k}")

    # Graphe Elbow
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Méthode Elbow — Choix du nombre optimal de clusters", fontsize=13)

    ax1.plot(list(k_range), inertias, "o-", color="#185FA5", linewidth=2)
    ax1.axvline(final_k, color="#E24B4A", linestyle="--", label=f"k optimal = {final_k}")
    ax1.set_xlabel("Nombre de clusters (k)")
    ax1.set_ylabel("Inertie (WCSS)")
    ax1.set_title("Courbe Elbow")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "s-", color="#3B6D11", linewidth=2)
    ax2.axvline(final_k, color="#E24B4A", linestyle="--", label=f"k optimal = {final_k}")
    ax2.set_xlabel("Nombre de clusters (k)")
    ax2.set_ylabel("Score silhouette")
    ax2.set_title("Score silhouette")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    elbow_path = os.path.join(output_dir, "elbow_curve.png")
    plt.savefig(elbow_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      Courbe Elbow sauvegardée : {elbow_path}")

    return final_k


def run_clustering(df, stress_cols, output_dir, config):
    """
    Lance le clustering selon la méthode choisie.
    Retourne le DataFrame enrichi et les labels.
    """
    print(f"\n[4/5] Clustering — méthode : {config['clustering_method'].upper()}")

    X        = df[stress_cols].values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    method = config["clustering_method"].lower()

    # ── Choix automatique de k (Elbow) ──────────────────────────────────
    if config["n_clusters"] is None and method in ("kmeans", "gmm"):
        n_clusters = elbow_method(
            X_scaled,
            config["k_min"],
            config["k_max"],
            output_dir
        )
    else:
        n_clusters = config["n_clusters"] or 4

    # ── K-MEANS ─────────────────────────────────────────────────────────
    if method == "kmeans":
        print(f"      K-Means avec k = {n_clusters}")
        model      = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        raw_labels = model.fit_predict(X_scaled)

        # Reclassification : ordre des clusters par stress croissant
        # (centroïde avec NDWI + NDRE les plus bas = stress le plus fort)
        centers = model.cluster_centers_
        stress_score = -centers.mean(axis=1)  # score inversé (bas = plus stressé)
        order    = np.argsort(stress_score)
        remap    = {old: new for new, old in enumerate(order)}
        labels   = np.array([remap[l] for l in raw_labels])
        df["cluster_kmeans"] = labels

    # ── DBSCAN ──────────────────────────────────────────────────────────
    elif method == "dbscan":
        print(f"      DBSCAN — eps={config['dbscan_eps']}, min_samples={config['dbscan_min_samples']}")
        model    = DBSCAN(eps=config["dbscan_eps"], min_samples=config["dbscan_min_samples"])
        labels   = model.fit_predict(X_scaled)
        n_found  = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise  = (labels == -1).sum()
        print(f"      Clusters trouvés : {n_found} | Pixels bruit : {n_noise:,}")
        df["cluster_dbscan"] = labels
        n_clusters = n_found

    # ── GAUSSIAN MIXTURE MODEL ───────────────────────────────────────────
    elif method == "gmm":
        print(f"      Gaussian Mixture Model avec k = {n_clusters}")
        model      = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            random_state=42,
            n_init=5
        )
        model.fit(X_scaled)
        raw_labels   = model.predict(X_scaled)
        probs        = model.predict_proba(X_scaled)

        # Reclassification par ordre de stress
        means        = model.means_
        stress_score = -means.mean(axis=1)
        order        = np.argsort(stress_score)
        remap        = {old: new for new, old in enumerate(order)}
        labels       = np.array([remap[l] for l in raw_labels])
        df["cluster_gmm"] = labels

        # Colonnes de probabilités
        for i in range(n_clusters):
            df[f"proba_cluster_{i}"] = probs[:, order[i]]

    else:
        raise ValueError(f"Méthode inconnue : {method}. Choisir : kmeans, dbscan, gmm")

    print(f"      Distribution des clusters :")
    col = f"cluster_{method}"
    for c, cnt in sorted(df[col].value_counts().items()):
        pct = 100 * cnt / len(df)
        lbl = CLUSTER_LABELS[c] if c >= 0 and c < len(CLUSTER_LABELS) else f"bruit ({c})"
        print(f"        Cluster {c} ({lbl}) : {cnt:>8,} pixels  ({pct:.1f}%)")

    return df, labels, n_clusters, method


def export_csv(df, output_dir):
    """Exporte les deux CSV (indices seuls + clustering)."""
    print(f"\n[5/5] Export des fichiers...")

    # CSV 1 : indices uniquement (sans colonnes cluster)
    stress_cols_csv = [c for c in df.columns if c not in
                       [col for col in df.columns if "cluster" in col or "proba" in col]]
    path_indices = os.path.join(output_dir, "stress_indices.csv")
    df[stress_cols_csv].to_csv(path_indices, index=False, float_format="%.6f")
    print(f"      ✓ {path_indices}")

    # CSV 2 : tout inclus (indices + clusters + probabilités)
    path_clustered = os.path.join(output_dir, "stress_clustered.csv")
    df.to_csv(path_clustered, index=False, float_format="%.6f")
    print(f"      ✓ {path_clustered}")

    return path_indices, path_clustered


def export_raster(labels, mask, rows, cols, profile, output_dir, suffix):
    """Exporte la carte de clustering en GeoTIFF géoréférencé."""
    cluster_map = np.full(
        (profile["height"], profile["width"]),
        fill_value=-1,
        dtype=np.int16
    )
    cluster_map[rows, cols] = labels.astype(np.int16)

    out_profile = profile.copy()
    out_profile.update(dtype="int16", count=1, nodata=-1)

    tif_path = os.path.join(output_dir, f"stress_map_{suffix}.tif")
    with rasterio.open(tif_path, "w", **out_profile) as dst:
        dst.write(cluster_map[np.newaxis, :, :])
    print(f"      ✓ {tif_path}")
    return tif_path, cluster_map


def export_visual(cluster_map, n_clusters, output_dir, suffix):
    """Génère une carte colorée PNG pour visualisation."""
    h, w   = cluster_map.shape
    rgb    = np.zeros((h, w, 3), dtype=np.uint8)

    colors_rgb = [
        tuple(int(c * 255) for c in mcolors.to_rgb(CLUSTER_COLORS[i % len(CLUSTER_COLORS)]))
        for i in range(n_clusters)
    ]

    for c_idx in range(n_clusters):
        color = colors_rgb[c_idx]
        mask_c = cluster_map == c_idx
        rgb[mask_c] = color

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rgb)
    ax.set_title(f"Carte de stress végétal — {suffix.upper()}", fontsize=14, pad=12)
    ax.axis("off")

    patches = []
    for i in range(n_clusters):
        label = CLUSTER_LABELS[i] if i < len(CLUSTER_LABELS) else f"Cluster {i}"
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]
        patches.append(mpatches.Patch(color=color, label=label))
    ax.legend(
        handles=patches,
        loc="lower right",
        fontsize=10,
        framealpha=0.85,
        title="Niveau de stress",
        title_fontsize=10
    )

    plt.tight_layout()
    vis_path = os.path.join(output_dir, f"stress_map_visual_{suffix}.png")
    plt.savefig(vis_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      ✓ {vis_path}")
    return vis_path


# ─────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────

def run_pipeline(config=CONFIG):
    print("=" * 65)
    print("  PIPELINE ANALYSE STRESS VÉGÉTAL — MULTISPECTRAL GEOTIFF")
    print("=" * 65)

    os.makedirs(config["output_dir"], exist_ok=True)

    # ── Étape 1 : Chargement ────────────────────────────────────────────
    bands, profile, transform, crs, shape = load_bands(
        config["image_path"], config["bands"]
    )

    # ── Étape 2 : Calcul indices ────────────────────────────────────────
    indices = compute_stress_indices(bands)

    # ── Étape 3 : DataFrame + GPS ───────────────────────────────────────
    df, stress_cols, mask, rows, cols = build_dataframe(
        indices, transform, config["ndvi_threshold"]
    )

    # ── Étape 4 : Clustering ────────────────────────────────────────────
    df, labels, n_clusters, method = run_clustering(
        df, stress_cols, config["output_dir"], config
    )

    # ── Étape 5 : Export CSV ────────────────────────────────────────────
    export_csv(df, config["output_dir"])

    # ── Étape 5b : Export raster GeoTIFF ────────────────────────────────
    tif_path, cluster_map = export_raster(
        labels, mask, rows, cols, profile, config["output_dir"], method
    )

    # ── Étape 5c : Carte visuelle PNG ───────────────────────────────────
    export_visual(cluster_map, n_clusters, config["output_dir"], method)

    print("\n" + "=" * 65)
    print("  PIPELINE TERMINÉ — Fichiers dans :", config["output_dir"])
    print("=" * 65)
    print(f"""
  Fichiers générés :
    outputs_stress/
    ├── stress_indices.csv          ← indices GPS par pixel
    ├── stress_clustered.csv        ← indices + clusters + probas
    ├── elbow_curve.png             ← courbe Elbow + silhouette
    ├── stress_map_{method}.tif       ← raster GeoTIFF géoréférencé
    └── stress_map_visual_{method}.png ← carte colorée PNG
""")


# ─────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    # Exemple : forcer K-Means avec k automatique
     #CONFIG["clustering_method"] = "kmeans"
     #CONFIG["n_clusters"] = None

    # Exemple : utiliser GMM avec 5 composantes
     #CONFIG["clustering_method"] = "gmm"
     #CONFIG["n_clusters"] = 5

    # Exemple : DBSCAN
     CONFIG["clustering_method"] = "dbscan"
     CONFIG["dbscan_eps"] = 0.4
     CONFIG["dbscan_min_samples"] = 200

     run_pipeline(CONFIG)