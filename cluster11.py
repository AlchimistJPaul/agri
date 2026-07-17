"""
=============================================================================
PIPELINE ANALYSE DE STRESS VÉGÉTAL — IMAGE MULTISPECTRALE GEOTIFF
=============================================================================
Auteur   : WULEME Jean-Paul
Projet   : PAGRI

Étapes du pipeline :
  1. Chargement GeoTIFF multispectral
  2. Calcul des indices de stress (hydrique, azoté, phosphate, thermique)
  3. Construction CSV pixel (pixel_id, GPS, indices)
  4. PCA — réduction dimensionnelle AVANT clustering
        → règle le MemoryError sur grands rasters (42M+ pixels)
        → améliore la séparabilité des clusters
  5. Méthode Elbow + Silhouette — sur sous-échantillon (choix auto de k)
  6. Clustering sur composantes PCA :
        K-Means  — rapide, scalable
        HDBSCAN  — remplace DBSCAN (pas de MemoryError, pas de eps à fixer)
        GMM      — avec probabilités d'appartenance
  7. Export CSV enrichi (indices + PCA + clusters + probas GMM)
  8. Export raster GeoTIFF géoréférencé
  9. Figures : PCA variance, Elbow/Silhouette, Projection PCA,
               Stats par cluster, Importance RF, Carte de stress

Pourquoi HDBSCAN et pas DBSCAN ?
  DBSCAN sur 42M pixels → MemoryError (matrice de voisinage O(n²))
  HDBSCAN utilise un arbre condensé → O(n log n), sans paramètre eps

Indices :
  NDVI  — végétation générale (masque)     (NIR, Red)
  NDWI  — stress hydrique                  (NIR, SWIR)
  NDRE  — stress azoté                     (NIR, RedEdge)
  PSRI  — stress phosphate                 (Red, Green, RedEdge)
  NormT — stress thermique (optionnel)     (TIR normalisé)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

import rasterio
from rasterio.transform import xy as rasterio_xy

from sklearn.preprocessing  import StandardScaler
from sklearn.decomposition  import PCA
from sklearn.cluster        import KMeans
from sklearn.mixture        import GaussianMixture
from sklearn.metrics        import silhouette_score
from sklearn.ensemble       import RandomForestClassifier

try:
    import hdbscan
    HDBSCAN_OK = True
except ImportError:
    HDBSCAN_OK = False
    print("[WARN] hdbscan non installé → pip install hdbscan")

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# CHEMINS — STRUCTURE PAGRI
# ─────────────────────────────────────────────────────────────────────────────
BASE      = "C:/Users/paul/PycharmProjects/PythonProject"
TIFF_IN   = f"{BASE}/tiff.tif"       # ← nom de votre GeoTIFF
OUT_DIR   = f"{BASE}/oup"

FIG_PCA    = f"{OUT_DIR}/fig_pca_variance.png"
FIG_ELBOW  = f"{OUT_DIR}/fig_elbow_silhouette.png"
FIG_PROJ   = f"{OUT_DIR}/fig_pca_projection.png"
FIG_STATS  = f"{OUT_DIR}/fig_stats_clusters.png"
FIG_RF     = f"{OUT_DIR}/fig_rf_importance.png"
FIG_CARTE  = f"{OUT_DIR}/fig_carte_stress.png"


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "image_path": TIFF_IN,
    "output_dir": OUT_DIR,

    # Numéros de bandes (index 1-based rasterio). None = absent dans l'image.
    "bands": {
        "green"   : 1,    # ~550 nm
        "red"     : 4,    # ~670 nm   ← adapté à votre ordre de bandes
        "red_edge": 3,    # ~710-730 nm
        "nir"     : 2,    # ~800 nm
        "swir"    : 5,    # ~1600 nm
        "thermal" : None  # TIR — None si absent
    },

    # Seuil NDVI : pixels exclus si NDVI < seuil (sol nu, eau…)
    "ndvi_threshold": 0.2,

    # ── PCA ────────────────────────────────────────────────────────────
    # Variance expliquée cible (0.95 = 95 %). Le nombre de composantes
    # est choisi automatiquement pour atteindre ce seuil.
    "pca_variance_target": 0.95,
    "pca_max_components" : 10,

    # ── Elbow / Silhouette ─────────────────────────────────────────────
    # Sous-échantillon utilisé pour l'Elbow (évite OOM sur 42M pixels)
    "elbow_sample_size": 50_000,
    "k_min"            : 2,
    "k_max"            : 10,

    # ── Clustering ────────────────────────────────────────────────────
    # "kmeans" | "hdbscan" | "gmm"
    "clustering_method": "hdbscan",

    # K-Means / GMM : None → Elbow automatique
    "n_clusters": None,

    # HDBSCAN — paramètres (pas de eps, pas de MemoryError)
    # min_cluster_size : taille minimale d'un cluster valide
    # min_samples      : contrôle la robustesse au bruit (plus grand = moins de bruit)
    # cluster_selection_epsilon : rapproche HDBSCAN du comportement DBSCAN si besoin
    "hdbscan_min_cluster_size"       : 500,
    "hdbscan_min_samples"            : 50,
    "hdbscan_cluster_selection_epsilon": 0.0,   # 0.0 = comportement HDBSCAN pur

    # ── Random Forest post-clustering ─────────────────────────────────
    "run_rf"        : True,
    "rf_n_estimators": 200,
    "rf_sample_size" : 100_000,   # sous-échantillon RF (rapidité)
}

# Palette et labels (stress croissant : vert → rouge)
PALETTE = ["#4CAF50","#8BC34A","#FFC107","#FF9800",
           "#FF5722","#F44336","#9C27B0","#00BCD4","#795548","#607D8B"]
LABELS  = ["Sans stress","Stress très faible","Stress faible","Stress modéré",
           "Stress fort","Stress sévère","Stress critique","C7","C8","C9"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT
# ─────────────────────────────────────────────────────────────────────────────
def load_bands(cfg):
    print("\n[1/9] Chargement GeoTIFF :", cfg["image_path"])
    with rasterio.open(cfg["image_path"]) as src:
        profile   = src.profile
        transform = src.transform
        crs       = src.crs
        print(f"      {src.width} × {src.height} px | {src.count} bandes | CRS: {crs}")

        bands = {}
        for name, idx in cfg["bands"].items():
            if idx is not None and idx <= src.count:
                bands[name] = src.read(idx).astype(np.float32)
                print(f"      ✓ {name:12s} (bande {idx})")
            else:
                bands[name] = None
                status = f"(bande {idx} absente)" if idx else "(non configurée)"
                print(f"      — {name:12s} {status}")

    return bands, profile, transform


# ─────────────────────────────────────────────────────────────────────────────
# 2. CALCUL DES INDICES
# ─────────────────────────────────────────────────────────────────────────────
def _safe(a, b, eps=1e-10):
    """(a−b)/(a+b) sans division par zéro."""
    return np.where(np.abs(a + b) > eps, (a - b) / (a + b + eps), 0.0
                    ).astype(np.float32)

def _norm(b):
    """Normalise une bande entre 0 et 1."""
    mn, mx = np.nanmin(b), np.nanmax(b)
    return ((b - mn) / (mx - mn + 1e-10)).astype(np.float32)

def compute_indices(bands):
    print("\n[2/9] Calcul des indices de stress...")
    idx = {}
    nir, swir = bands["nir"],      bands["swir"]
    re,  red  = bands["red_edge"], bands["red"]
    grn, tir  = bands["green"],    bands["thermal"]

    if nir is None or red is None:
        raise ValueError("Bandes NIR et Red obligatoires.")

    idx["NDVI"]                 = _safe(nir, red);   print("      ✓ NDVI")

    if swir is not None:
        idx["stress_hydrique_NDWI"]  = _safe(nir, swir); print("      ✓ NDWI  (hydrique)")
    else:
        print("      ⚠ SWIR absent → NDWI ignoré")

    if re is not None:
        idx["stress_azote_NDRE"]     = _safe(nir, re);   print("      ✓ NDRE  (azoté)")
    else:
        print("      ⚠ RedEdge absent → NDRE ignoré")

    if red is not None and grn is not None and re is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            psri = np.where(np.abs(re) > 1e-10, (red - grn) / re, 0.0
                            ).astype(np.float32)
        idx["stress_phosphate_PSRI"] = psri;             print("      ✓ PSRI  (phosphate)")
    else:
        print("      ⚠ Bandes manquantes → PSRI ignoré")

    if tir is not None:
        idx["stress_thermique_NormT"] = _norm(tir);      print("      ✓ NormT (thermique)")
    else:
        print("      — Bande thermique absente → NormT ignoré")

    return idx


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATAFRAME + GPS
# ─────────────────────────────────────────────────────────────────────────────
def build_dataframe(indices, transform, cfg):
    thr = cfg["ndvi_threshold"]
    print(f"\n[3/9] Construction DataFrame (NDVI > {thr})...")

    ndvi       = indices["NDVI"]
    mask       = ndvi > thr
    rows, cols = np.where(mask)
    n          = int(mask.sum())
    print(f"      Pixels végétaux : {n:,}")

    # Coordonnées GPS
    xs, ys = rasterio_xy(transform, rows, cols)

    stress_cols = [k for k in indices if k != "NDVI"]
    data = {
        "pixel_id" : np.arange(n),
        "row"      : rows,
        "col"      : cols,
        "longitude": np.array(xs, dtype=np.float64),
        "latitude" : np.array(ys, dtype=np.float64),
    }
    for k in stress_cols:
        data[k] = indices[k][mask]
    data["NDVI"] = ndvi[mask]

    df = pd.DataFrame(data)
    print(f"      Colonnes : {list(df.columns)}")
    return df, stress_cols, mask, rows, cols


# ─────────────────────────────────────────────────────────────────────────────
# 4. PCA  ← NOUVEAU — résout le MemoryError DBSCAN/HDBSCAN sur grands rasters
# ─────────────────────────────────────────────────────────────────────────────
def run_pca(df, stress_cols, cfg):
    """
    Réduit les indices de stress en composantes principales.

    Pourquoi PCA avant clustering ?
    ─────────────────────────────────
    • Sur 42M pixels, DBSCAN/HDBSCAN travaillent dans l'espace PCA (faible
      dimension) plutôt que dans l'espace brut → beaucoup moins de mémoire.
    • Les composantes PCA sont décorrélées → K-Means converge mieux.
    • Le bruit spectral (multicolinéarité entre indices) est éliminé.

    Retourne X_pca (array numpy) + liste des noms de colonnes PC.
    """
    print(f"\n[4/9] ACP (PCA) sur {len(stress_cols)} indices de stress...")

    X      = df[stress_cols].values
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # Nombre minimal de composantes pour atteindre la variance cible
    n_max    = min(cfg["pca_max_components"], len(stress_cols))
    pca_full = PCA(n_components=n_max, random_state=42)
    pca_full.fit(X_sc)
    cumvar   = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp   = int(np.searchsorted(cumvar, cfg["pca_variance_target"]) + 1)
    n_comp   = min(n_comp, n_max)

    print(f"      Composantes retenues : {n_comp}  "
          f"(variance expliquée : {cumvar[n_comp-1]*100:.1f} %)")
    for i in range(n_comp):
        print(f"        PC{i+1}: {pca_full.explained_variance_ratio_[i]*100:5.1f}%")

    pca   = PCA(n_components=n_comp, random_state=42)
    X_pca = pca.fit_transform(X_sc)

    pca_cols = [f"PC{i+1}" for i in range(n_comp)]
    for i, col in enumerate(pca_cols):
        df[col] = X_pca[:, i]

    # ── Figure PCA ──────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("ACP — Variance expliquée par composante", fontsize=13, fontweight="bold")

    ax1.bar(range(1, n_max+1),
            pca_full.explained_variance_ratio_[:n_max] * 100,
            color="#185FA5", alpha=0.85)
    ax1.axvline(n_comp, color="#E24B4A", ls="--", label=f"Seuil retenu : PC{n_comp}")
    ax1.set_xlabel("Composante (PC)"); ax1.set_ylabel("Variance expliquée (%)")
    ax1.set_title("Scree plot"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(range(1, n_max+1), cumvar[:n_max] * 100, "o-", color="#3B6D11", lw=2)
    ax2.axhline(cfg["pca_variance_target"]*100, color="#E24B4A", ls="--",
                label=f"{cfg['pca_variance_target']*100:.0f}%")
    ax2.axvline(n_comp, color="#E24B4A", ls="--")
    ax2.set_xlabel("Composante (PC)"); ax2.set_ylabel("Variance cumulée (%)")
    ax2.set_title("Variance cumulée"); ax2.set_ylim(0, 105)
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_PCA, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      Figure PCA → {FIG_PCA}")

    return df, X_pca, pca, scaler, pca_cols


# ─────────────────────────────────────────────────────────────────────────────
# 5. ELBOW + SILHOUETTE  (sur sous-échantillon pour économiser la RAM)
# ─────────────────────────────────────────────────────────────────────────────
def elbow_method(X_pca, cfg):
    """
    Calcule Elbow + Silhouette sur un sous-échantillon de X_pca.
    Avec 42M pixels, itérer K-Means sur tout le raster est trop lent.
    Le sous-échantillon (50k par défaut) donne un résultat fiable.
    """
    k_min, k_max = cfg["k_min"], cfg["k_max"]
    samp_size    = min(cfg["elbow_sample_size"], len(X_pca))
    print(f"\n[5/9] Elbow + Silhouette "
          f"(k={k_min}→{k_max}, sous-échantillon={samp_size:,} px)...")

    rng   = np.random.default_rng(42)
    idx_s = rng.choice(len(X_pca), size=samp_size, replace=False)
    X_s   = X_pca[idx_s]

    inertias, silhouettes = [], []
    for k in range(k_min, k_max + 1):
        km     = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_s)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_s, labels, sample_size=min(5000, samp_size)) if k > 1 else 0
        silhouettes.append(sil)

    # Coude : dérivée seconde de l'inertie
    d2      = np.diff(np.diff(np.array(inertias)))
    k_elbow = list(range(k_min, k_max+1))[np.argmax(d2) + 1]
    k_sil   = list(range(k_min, k_max+1))[np.argmax(silhouettes)]
    k_opt   = k_sil   # silhouette plus stable que le coude
    print(f"      Coude (dérivée 2)   : k={k_elbow}")
    print(f"      Silhouette max      : k={k_sil}  → retenu : k={k_opt}")

    # ── Figure Elbow ────────────────────────────────────────────────────
    ks = list(range(k_min, k_max + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Choix du nombre optimal de clusters", fontsize=13, fontweight="bold")

    ax1.plot(ks, inertias, "o-", color="#185FA5", lw=2)
    ax1.axvline(k_opt, color="#E24B4A", ls="--", label=f"k retenu = {k_opt}")
    ax1.set_xlabel("k"); ax1.set_ylabel("Inertie (WCSS)")
    ax1.set_title("Courbe Elbow"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(ks, silhouettes, "s-", color="#3B6D11", lw=2)
    ax2.axvline(k_opt, color="#E24B4A", ls="--", label=f"k retenu = {k_opt}")
    ax2.set_xlabel("k"); ax2.set_ylabel("Score silhouette")
    ax2.set_title("Silhouette"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_ELBOW, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      Figure Elbow → {FIG_ELBOW}")

    return k_opt


# ─────────────────────────────────────────────────────────────────────────────
# 6. CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
def _sort_clusters_by_stress(df, col_raw, stress_cols):
    """
    Réordonne les clusters : cluster 0 = moins stressé, dernier = plus stressé.
    Critère : moyenne des indices de stress par cluster (plus bas = moins stressé
    pour NDWI/NDRE, plus haut = moins stressé pour PSRI).
    """
    # Score de stress = −(moyenne NDWI) − (moyenne NDRE) → plus petit = plus stressé
    ndwi_col = [c for c in stress_cols if "NDWI" in c]
    ndre_col = [c for c in stress_cols if "NDRE" in c]
    score_cols = ndwi_col + ndre_col
    if not score_cols:
        score_cols = stress_cols

    means      = df.groupby(col_raw)[score_cols].mean().mean(axis=1)
    order      = np.argsort(means.values)[::-1]   # décroissant → plus stressé dernier
    remap      = {old: new for new, old in enumerate(order)}
    return df[col_raw].map(remap)


def run_clustering(df, X_pca, stress_cols, cfg):
    method = cfg["clustering_method"].lower()
    print(f"\n[6/9] Clustering — méthode : {method.upper()}")
    print(f"      Espace d'entrée : {X_pca.shape[1]} composantes PCA, {len(X_pca):,} pixels")

    col_cluster = f"cluster_{method}"

    # ── K-MEANS ─────────────────────────────────────────────────────────
    if method == "kmeans":
        n_k = cfg["n_clusters"] or elbow_method(X_pca, cfg)
        print(f"      K-Means k={n_k} sur PCA")
        km  = KMeans(n_clusters=n_k, random_state=42, n_init=10)
        df["_raw"] = km.fit_predict(X_pca)
        df[col_cluster] = _sort_clusters_by_stress(df, "_raw", stress_cols)
        df.drop(columns=["_raw"], inplace=True)

        # Projection PC1/PC2
        _fig_projection(df, X_pca, col_cluster, "K-Means")

    # ── HDBSCAN ─────────────────────────────────────────────────────────
    # Avantages vs DBSCAN :
    #   • Pas de paramètre eps à calibrer
    #   • O(n log n) en mémoire → pas de MemoryError sur 42M pixels
    #   • Détecte automatiquement des clusters de densité variable
    #   • Le bruit (label −1) est explicitement identifié
    elif method == "hdbscan":
        if not HDBSCAN_OK:
            raise ImportError("pip install hdbscan")
        mcs = cfg["hdbscan_min_cluster_size"]
        ms  = cfg["hdbscan_min_samples"]
        eps = cfg["hdbscan_cluster_selection_epsilon"]
        print(f"      HDBSCAN  min_cluster_size={mcs}, min_samples={ms}, epsilon={eps}")
        print(f"      → Travaille sur {X_pca.shape[1]} composantes PCA "
              f"(pas de MemoryError)")

        clust = hdbscan.HDBSCAN(
            min_cluster_size              = mcs,
            min_samples                   = ms,
            cluster_selection_epsilon     = eps,
            cluster_selection_method      = "eom",   # Excess of Mass — plus stable
            prediction_data               = True,
            core_dist_n_jobs              = 1        # tous les cœurs CPU
        )
        labels = clust.fit_predict(X_pca)

        n_found = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        print(f"      Clusters trouvés : {n_found}")
        print(f"      Pixels bruit (−1): {n_noise:,} "
              f"({100*n_noise/len(labels):.1f}%)")

        df["_raw"]      = labels
        # Pixels bruit gardés avec label −1 (projetés en gris sur la carte)
        valid_mask      = labels >= 0
        df[col_cluster] = labels
        if valid_mask.sum() > 0:
            valid_df        = df[valid_mask].copy()
            sorted_labels   = _sort_clusters_by_stress(valid_df, "_raw", stress_cols)
            df.loc[valid_mask, col_cluster] = sorted_labels.values
        df.drop(columns=["_raw"], inplace=True)

        n_k = n_found
        _fig_projection(df, X_pca, col_cluster, "HDBSCAN")

    # ── GMM ─────────────────────────────────────────────────────────────
    elif method == "gmm":
        n_k = cfg["n_clusters"] or elbow_method(X_pca, cfg)
        print(f"      GMM n_components={n_k} sur PCA")
        gmm   = GaussianMixture(n_components=n_k, covariance_type="full",
                                random_state=42, n_init=5)
        gmm.fit(X_pca)
        raw   = gmm.predict(X_pca)
        probs = gmm.predict_proba(X_pca)

        df["_raw"]      = raw
        df[col_cluster] = _sort_clusters_by_stress(df, "_raw", stress_cols)
        order_map       = {old: new for new, old in enumerate(
                              np.argsort(df.groupby("_raw")[stress_cols[0]].mean().values)[::-1]
                          )}
        for i in range(n_k):
            orig_i = [k for k, v in order_map.items() if v == i]
            df[f"proba_C{i}"] = probs[:, orig_i[0]] if orig_i else 0.0
        df.drop(columns=["_raw"], inplace=True)

        _fig_projection(df, X_pca, col_cluster, "GMM")
    else:
        raise ValueError(f"Méthode inconnue : {method}. Choisir : kmeans, hdbscan, gmm")

    # Résumé
    print("      Distribution des clusters :")
    for c, cnt in sorted(df[col_cluster].value_counts().items()):
        lbl = LABELS[c] if 0 <= c < len(LABELS) else ("bruit" if c == -1 else f"C{c}")
        pct = 100 * cnt / len(df)
        print(f"        C{c:>2}  {lbl:22s}: {cnt:>10,} px  ({pct:5.1f}%)")

    return df, col_cluster, n_k


def _fig_projection(df, X_pca, col_cluster, title):
    """Projection des clusters dans l'espace PC1/PC2."""
    samp = min(200_000, len(df))
    rng  = np.random.default_rng(0)
    idx  = rng.choice(len(df), size=samp, replace=False)

    fig, ax = plt.subplots(figsize=(9, 7))
    for c in sorted(df[col_cluster].iloc[idx].unique()):
        m    = (df[col_cluster].iloc[idx] == c).values
        lbl  = LABELS[c] if 0 <= c < len(LABELS) else ("Bruit" if c == -1 else f"C{c}")
        col  = "#AAAAAA" if c == -1 else PALETTE[c % len(PALETTE)]
        ax.scatter(X_pca[idx][m, 0], X_pca[idx][m, 1],
                   c=col, label=lbl, s=1, alpha=0.3)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title(f"Projection PCA — {title}")
    ax.legend(markerscale=8, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_PROJ, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      Figure projection → {FIG_PROJ}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. RANDOM FOREST — IMPORTANCE DES INDICES ORIGINAUX
# ─────────────────────────────────────────────────────────────────────────────
def run_rf(df, stress_cols, col_cluster, cfg):
    if not cfg["run_rf"]:
        return
    print(f"\n[7/9] Random Forest — importance des indices de stress...")

    valid = df[df[col_cluster] >= 0]
    n_rf  = min(cfg["rf_sample_size"], len(valid))
    sub   = valid.sample(n=n_rf, random_state=42)
    X_rf  = sub[stress_cols].values
    y_rf  = sub[col_cluster].values

    rf  = RandomForestClassifier(n_estimators=cfg["rf_n_estimators"],
                                  random_state=42, n_jobs=-1)
    rf.fit(X_rf, y_rf)
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1]

    print("      Importance des variables :")
    for i in order:
        print(f"        {stress_cols[i]:35s}: {imp[i]*100:5.1f}%")

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh([stress_cols[i] for i in order[::-1]],
                   [imp[i]*100 for i in order[::-1]],
                   color="#185FA5", alpha=0.85)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set_xlabel("Importance (%)"); ax.grid(axis="x", alpha=0.3)
    ax.set_title("Random Forest — Importance des indices de stress")
    plt.tight_layout()
    plt.savefig(FIG_RF, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      Figure RF → {FIG_RF}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. STATISTIQUES PAR CLUSTER
# ─────────────────────────────────────────────────────────────────────────────
def plot_stats(df, stress_cols, col_cluster):
    print(f"\n[8/9] Statistiques par cluster...")
    valid  = df[df[col_cluster] >= 0]
    stats  = valid.groupby(col_cluster)[stress_cols].mean()
    n_idx  = len(stress_cols)

    fig, axes = plt.subplots(1, n_idx, figsize=(4*n_idx, 5), sharey=False)
    if n_idx == 1:
        axes = [axes]

    for ax, col in zip(axes, stress_cols):
        vals   = stats[col].values
        clust  = stats.index.tolist()
        colors = [PALETTE[c % len(PALETTE)] for c in clust]
        labels = [LABELS[c] if 0 <= c < len(LABELS) else f"C{c}" for c in clust]
        bars   = ax.bar(labels, vals, color=colors, alpha=0.85, edgecolor="white")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        short  = col.replace("stress_","").replace("_","\n")
        ax.set_title(short, fontsize=9); ax.set_ylabel("Valeur moyenne")
        ax.tick_params(axis="x", rotation=40, labelsize=8); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Moyenne des indices par cluster de stress",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_STATS, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      Figure stats → {FIG_STATS}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. EXPORT CSV + RASTER + CARTE VISUELLE
# ─────────────────────────────────────────────────────────────────────────────
def export_csv_final(df, stress_cols, pca_cols, col_cluster, out_dir):
    meta = ["pixel_id","row","col","longitude","latitude"]

    # CSV 1 : GPS + indices uniquement
    p1 = f"{out_dir}/stress_indices.csv"
    df[meta + stress_cols + ["NDVI"]].to_csv(p1, index=False, float_format="%.6f")

    # CSV 2 : GPS + indices + PCA + clusters + probas
    p2 = f"{out_dir}/stress_clustered.csv"
    df.to_csv(p2, index=False, float_format="%.6f")

    print(f"      ✓ CSV indices   → {p1}")
    print(f"      ✓ CSV complet   → {p2}")


def export_raster(df, col_cluster, mask, rows, cols, profile, method, out_dir):
    cluster_map = np.full(
        (profile["height"], profile["width"]), -1, dtype=np.int16
    )
    cluster_map[rows, cols] = df[col_cluster].values.astype(np.int16)

    p = profile.copy()
    p.update(dtype="int16", count=1, nodata=-1)
    tif = f"{out_dir}/stress_map_{method}.tif"
    with rasterio.open(tif, "w", **p) as dst:
        dst.write(cluster_map[np.newaxis, :, :])
    print(f"      ✓ Raster GeoTIFF → {tif}")
    return cluster_map


def export_carte(cluster_map, n_k, method):
    h, w  = cluster_map.shape
    rgb   = np.zeros((h, w, 3), dtype=np.uint8)
    patches = []

    # Bruit en gris
    rgb[cluster_map == -1] = (180, 180, 180)
    patches.append(mpatches.Patch(color="#B4B4B4", label="Bruit / Non-végétation"))

    for c in range(n_k):
        col_rgb = tuple(int(v*255) for v in mcolors.to_rgb(PALETTE[c % len(PALETTE)]))
        lbl     = LABELS[c] if c < len(LABELS) else f"Cluster {c}"
        rgb[cluster_map == c] = col_rgb
        patches.append(mpatches.Patch(color=PALETTE[c % len(PALETTE)], label=lbl))

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(rgb)
    ax.set_title(f"Carte de stress végétal — {method.upper()}",
                 fontsize=14, fontweight="bold", pad=14)
    ax.axis("off")
    ax.legend(handles=patches, loc="lower right", fontsize=9,
              framealpha=0.9, title="Niveau de stress", title_fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_CARTE, dpi=150, bbox_inches="tight"); plt.close()
    print(f"      ✓ Carte PNG → {FIG_CARTE}")


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(cfg=CONFIG):
    print("=" * 65)
    print("  STRESS VÉGÉTAL — PAGRI — WULEME Jean-Paul")
    print("=" * 65)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    bands, profile, transform    = load_bands(cfg)           # 1
    indices                      = compute_indices(bands)    # 2
    df, stress_cols, mask, rows, cols = build_dataframe(     # 3
                                       indices, transform, cfg)
    df, X_pca, pca, scaler, pca_cols = run_pca(             # 4
                                       df, stress_cols, cfg)
    df, col_cluster, n_k         = run_clustering(           # 5+6
                                   df, X_pca, stress_cols, cfg)
    run_rf(df, stress_cols, col_cluster, cfg)                # 7
    plot_stats(df, stress_cols, col_cluster)                 # 8

    print(f"\n[9/9] Exports finaux...")
    method = cfg["clustering_method"].lower()
    export_csv_final(df, stress_cols, pca_cols, col_cluster, cfg["output_dir"])
    cluster_map = export_raster(
        df, col_cluster, mask, rows, cols, profile, method, cfg["output_dir"])
    export_carte(cluster_map, n_k, method)

    print("\n" + "=" * 65)
    print("  PIPELINE TERMINÉ")
    print(f"  Sorties dans : {cfg['output_dir']}")
    print("=" * 65)
    print(f"""
  {OUT_DIR}/
  ├── stress_indices.csv          ← GPS + indices de stress
  ├── stress_clustered.csv        ← + composantes PCA + clusters
  ├── stress_map_{method}.tif       ← raster GeoTIFF géoréférencé
  ├── fig_pca_variance.png        ← Scree plot + variance cumulée
  ├── fig_elbow_silhouette.png    ← Elbow + Silhouette (si K-Means/GMM)
  ├── fig_pca_projection.png      ← Nuage PC1/PC2 coloré par cluster
  ├── fig_stats_clusters.png      ← Moyennes par cluster
  ├── fig_rf_importance.png       ← Importance RF des indices
  └── fig_carte_stress.png        ← Carte colorée PNG
""")


# ─────────────────────────────────────────────────────────────────────────────
# POINT D'ENTRÉE
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Changer de méthode ───────────────────────────────────────────────
    # CONFIG["clustering_method"] = "kmeans"    # rapide, k auto par Elbow
    # CONFIG["clustering_method"] = "hdbscan"   # pas de MemoryError, auto
    # CONFIG["clustering_method"] = "gmm"       # avec probabilités

    # ── HDBSCAN : ajuster la sensibilité ────────────────────────────────
     CONFIG["hdbscan_min_cluster_size"] = 200   # plus petit = + de clusters
     CONFIG["hdbscan_min_samples"]      = 20    # plus petit = moins de bruit

    # ── Forcer un k fixe (désactive Elbow) ──────────────────────────────
    # CONFIG["n_clusters"] = 5

     run_pipeline(CONFIG)