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
  5. Méthode Elbow + Silhouette — sur sous-échantillon (choix auto de k)
  6. Clustering : K-Means | HDBSCAN | GMM
  7. Export CSV enrichi
  8. Export raster GeoTIFF géoréférencé
  9. Figures : PCA variance, Elbow/Silhouette, Projection PCA,
               Stats par cluster, Importance RF, Carte de stress

Nouveauté : barres de progression tqdm sur chaque étape.
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import time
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

# ── TQDM ──────────────────────────────────────────────────────────────────────
try:
    from tqdm import tqdm
    from tqdm.auto import trange
    TQDM_OK = True
except ImportError:
    TQDM_OK = False
    print("[WARN] tqdm non installé → pip install tqdm")
    # Fallbacks silencieux si tqdm absent
    def tqdm(iterable=None, *args, **kwargs):
        return iterable if iterable is not None else range(kwargs.get("total", 0))
    def trange(*args, **kwargs):
        return range(*args)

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
TIFF_IN   = f"E:/telechargement/DJI_20230814123348_0009_D.tif"
OUT_DIR   = f"{BASE}/oup1"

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

    "bands": {
        "green"   : 1,
        "red"     : 4,
        "red_edge": 3,
        "nir"     : 2,
        "swir"    : 5,
        "thermal" : None
    },

    "ndvi_threshold"     : 0.2,
    "spatial_stride"     : 1,       # 1 = tous les pixels ; 3 = 1/9 de la RAM

    "pca_variance_target": 0.95,
    "pca_max_components" : 10,

    "elbow_sample_size"  : 50_000,
    "k_min"              : 2,
    "k_max"              : 10,

    "clustering_method"  : "hdbscan",
    "n_clusters"         : None,

    "hdbscan_min_cluster_size"        : 500,
    "hdbscan_min_samples"             : 50,
    "hdbscan_cluster_selection_epsilon": 0.0,
    "hdbscan_sample_fit"              : 500_000,  # pixels pour le fit
    "hdbscan_chunk_predict"           : 500_000,  # taille des blocs predict

    "run_rf"         : True,
    "rf_n_estimators": 200,
    "rf_sample_size" : 100_000,
}

PALETTE = ["#4CAF50","#8BC34A","#FFC107","#FF9800",
           "#FF5722","#F44336","#9C27B0","#00BCD4","#795548","#607D8B"]
LABELS  = ["Sans stress","Stress très faible","Stress faible","Stress modéré",
           "Stress fort","Stress sévère","Stress critique","C7","C8","C9"]


# ─────────────────────────────────────────────────────────────────────────────
# UTILITAIRES TQDM
# ─────────────────────────────────────────────────────────────────────────────
def _pbar(total, desc, unit="px", colour=None, leave=True):
    """Crée une barre tqdm standardisée pour le projet."""
    return tqdm(
        total=total,
        desc=f"  {desc}",
        unit=unit,
        unit_scale=True,
        dynamic_ncols=True,
        colour=colour,
        leave=leave,
        bar_format="{l_bar}{bar:30}{r_bar}",
    )


def _step_bar(total_steps: int):
    """Barre de progression globale du pipeline (9 étapes)."""
    return tqdm(
        total=total_steps,
        desc="  Pipeline PAGRI",
        unit="étape",
        dynamic_ncols=True,
        colour="#4CAF50",
        bar_format="{l_bar}{bar:40}{r_bar}",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 1. CHARGEMENT
# ─────────────────────────────────────────────────────────────────────────────
def load_bands(cfg, pbar_global=None):
    tqdm.write("\n[1/9] Chargement GeoTIFF : " + cfg["image_path"])
    with rasterio.open(cfg["image_path"]) as src:
        profile   = src.profile
        transform = src.transform
        crs       = src.crs
        tqdm.write(f"      {src.width} × {src.height} px | "
                   f"{src.count} bandes | CRS: {crs}")

        bands = {}
        items = list(cfg["bands"].items())

        with _pbar(len(items), "Lecture bandes", unit="bande", colour="#185FA5") as pb:
            for name, idx in items:
                pb.set_postfix_str(name)
                time.sleep(0.02)   # laisser tqdm afficher le nom
                if idx is not None and idx <= src.count:
                    bands[name] = src.read(idx).astype(np.float32)
                    pb.write(f"      ✓ {name:12s} (bande {idx})")
                else:
                    bands[name] = None
                    status = f"(bande {idx} absente)" if idx else "(non configurée)"
                    pb.write(f"      — {name:12s} {status}")
                pb.update(1)

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("bandes chargées ✓")
    return bands, profile, transform


# ─────────────────────────────────────────────────────────────────────────────
# 2. CALCUL DES INDICES
# ─────────────────────────────────────────────────────────────────────────────
def _safe(a, b, eps=1e-10):
    return np.where(np.abs(a + b) > eps, (a - b) / (a + b + eps), 0.0
                    ).astype(np.float32)

def _norm(b):
    mn, mx = np.nanmin(b), np.nanmax(b)
    return ((b - mn) / (mx - mn + 1e-10)).astype(np.float32)


def compute_indices(bands, pbar_global=None):
    tqdm.write("\n[2/9] Calcul des indices de stress...")
    nir, swir = bands["nir"],      bands["swir"]
    re,  red  = bands["red_edge"], bands["red"]
    grn, tir  = bands["green"],    bands["thermal"]

    if nir is None or red is None:
        raise ValueError("Bandes NIR et Red obligatoires.")

    # Liste des indices à calculer (nom affiché, fonction)
    tasks = [("NDVI",  lambda: _safe(nir, red))]
    if swir is not None:
        tasks.append(("stress_hydrique_NDWI",  lambda: _safe(nir, swir)))
    else:
        tqdm.write("      ⚠ SWIR absent → NDWI ignoré")
    if re is not None:
        tasks.append(("stress_azote_NDRE",     lambda: _safe(nir, re)))
    else:
        tqdm.write("      ⚠ RedEdge absent → NDRE ignoré")
    if red is not None and grn is not None and re is not None:
        def _psri():
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(np.abs(re) > 1e-10, (red - grn) / re, 0.0
                                ).astype(np.float32)
        tasks.append(("stress_phosphate_PSRI", _psri))
    else:
        tqdm.write("      ⚠ Bandes manquantes → PSRI ignoré")
    if tir is not None:
        tasks.append(("stress_thermique_NormT", lambda: _norm(tir)))
    else:
        tqdm.write("      — Bande thermique absente → NormT ignoré")

    idx = {}
    with _pbar(len(tasks), "Calcul indices", unit="indice", colour="#3B6D11") as pb:
        for name, fn in tasks:
            pb.set_postfix_str(name.replace("stress_", ""))
            idx[name] = fn()
            pb.write(f"      ✓ {name}")
            pb.update(1)

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("indices calculés ✓")
    return idx


# ─────────────────────────────────────────────────────────────────────────────
# 3. DATAFRAME + GPS
# ─────────────────────────────────────────────────────────────────────────────
def build_dataframe(indices, transform, cfg, pbar_global=None):
    thr    = cfg["ndvi_threshold"]
    stride = cfg.get("spatial_stride", 1)
    tqdm.write(f"\n[3/9] Construction DataFrame (NDVI > {thr}, stride={stride})...")

    ndvi       = indices["NDVI"]
    mask       = ndvi > thr
    rows_all, cols_all = np.where(mask)

    # Sous-échantillonnage spatial
    if stride > 1:
        sel       = np.arange(0, len(rows_all), stride)
        rows_all  = rows_all[sel]
        cols_all  = cols_all[sel]

    n = len(rows_all)
    tqdm.write(f"      Pixels végétaux retenus : {n:,}")

    stress_cols = [k for k in indices if k != "NDVI"]

    # Construction par blocs pour afficher la progression
    BLOC = 5_000_000
    n_blocs = max(1, -(-n // BLOC))   # division entière plafond

    data_list = []
    with _pbar(n, "Construction DataFrame", colour="#FFC107") as pb:
        for b in range(n_blocs):
            s, e   = b * BLOC, min((b + 1) * BLOC, n)
            r_b    = rows_all[s:e]
            c_b    = cols_all[s:e]
            xs, ys = rasterio_xy(transform, r_b, c_b)
            chunk  = {
                "pixel_id" : np.arange(s, e),
                "row"      : r_b,
                "col"      : c_b,
                "longitude": np.array(xs, dtype=np.float64),
                "latitude" : np.array(ys, dtype=np.float64),
            }
            for k in stress_cols:
                chunk[k] = indices[k][mask][s:e]
            chunk["NDVI"] = ndvi[mask][s:e]
            data_list.append(pd.DataFrame(chunk))
            pb.update(e - s)

    df = pd.concat(data_list, ignore_index=True)
    tqdm.write(f"      Colonnes : {list(df.columns)}")

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("DataFrame prêt ✓")
    return df, stress_cols, mask, rows_all, cols_all


# ─────────────────────────────────────────────────────────────────────────────
# 4. PCA
# ─────────────────────────────────────────────────────────────────────────────
def run_pca(df, stress_cols, cfg, pbar_global=None):
    tqdm.write(f"\n[4/9] ACP (PCA) sur {len(stress_cols)} indices de stress...")

    etapes = ["Standardisation", "PCA exploratoire", "Choix composantes",
              "PCA finale", "Ajout colonnes PC", "Figure PCA"]

    with _pbar(len(etapes), "PCA", unit="étape", colour="#9C27B0") as pb:

        pb.set_postfix_str("Standardisation")
        X      = df[stress_cols].values
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X)
        pb.update(1)

        pb.set_postfix_str("PCA exploratoire")
        n_max    = min(cfg["pca_max_components"], len(stress_cols))
        pca_full = PCA(n_components=n_max, random_state=42)
        pca_full.fit(X_sc)
        cumvar   = np.cumsum(pca_full.explained_variance_ratio_)
        pb.update(1)

        pb.set_postfix_str("Choix composantes")
        n_comp = int(np.searchsorted(cumvar, cfg["pca_variance_target"]) + 1)
        n_comp = min(n_comp, n_max)
        pb.write(f"      Composantes retenues : {n_comp}  "
                 f"(variance : {cumvar[n_comp-1]*100:.1f}%)")
        for i in range(n_comp):
            pb.write(f"        PC{i+1}: {pca_full.explained_variance_ratio_[i]*100:5.1f}%")
        pb.update(1)

        pb.set_postfix_str("PCA finale sur 42M px")
        pca   = PCA(n_components=n_comp, random_state=42)
        X_pca = pca.fit_transform(X_sc)
        pb.update(1)

        pb.set_postfix_str("Ajout colonnes PC")
        pca_cols = [f"PC{i+1}" for i in range(n_comp)]
        for i, col in enumerate(pca_cols):
            df[col] = X_pca[:, i]
        pb.update(1)

        pb.set_postfix_str("Génération figure")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("ACP — Variance expliquée par composante",
                     fontsize=13, fontweight="bold")
        ax1.bar(range(1, n_max+1),
                pca_full.explained_variance_ratio_[:n_max] * 100,
                color="#185FA5", alpha=0.85)
        ax1.axvline(n_comp, color="#E24B4A", ls="--",
                    label=f"Seuil retenu : PC{n_comp}")
        ax1.set_xlabel("Composante (PC)"); ax1.set_ylabel("Variance expliquée (%)")
        ax1.set_title("Scree plot"); ax1.legend(); ax1.grid(alpha=0.3)
        ax2.plot(range(1, n_max+1), cumvar[:n_max] * 100, "o-",
                 color="#3B6D11", lw=2)
        ax2.axhline(cfg["pca_variance_target"]*100, color="#E24B4A", ls="--",
                    label=f"{cfg['pca_variance_target']*100:.0f}%")
        ax2.axvline(n_comp, color="#E24B4A", ls="--")
        ax2.set_xlabel("Composante (PC)"); ax2.set_ylabel("Variance cumulée (%)")
        ax2.set_title("Variance cumulée"); ax2.set_ylim(0, 105)
        ax2.legend(); ax2.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIG_PCA, dpi=150, bbox_inches="tight"); plt.close()
        pb.write(f"      Figure PCA → {FIG_PCA}")
        pb.update(1)

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("PCA terminée ✓")
    return df, X_pca, pca, scaler, pca_cols


# ─────────────────────────────────────────────────────────────────────────────
# 5. ELBOW + SILHOUETTE
# ─────────────────────────────────────────────────────────────────────────────
def elbow_method(X_pca, cfg, pbar_global=None):
    k_min, k_max  = cfg["k_min"], cfg["k_max"]
    samp_size     = min(cfg["elbow_sample_size"], len(X_pca))
    tqdm.write(f"\n[5/9] Elbow + Silhouette "
               f"(k={k_min}→{k_max}, sous-échantillon={samp_size:,} px)...")

    rng   = np.random.default_rng(42)
    idx_s = rng.choice(len(X_pca), size=samp_size, replace=False)
    X_s   = X_pca[idx_s]

    ks, inertias, silhouettes = [], [], []
    with _pbar(k_max - k_min + 1, "Elbow / Silhouette",
               unit="k", colour="#FF9800") as pb:
        for k in range(k_min, k_max + 1):
            pb.set_postfix_str(f"k={k}")
            km     = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_s)
            inertias.append(km.inertia_)
            sil    = silhouette_score(X_s, labels,
                                      sample_size=min(5000, samp_size)) if k > 1 else 0
            silhouettes.append(sil)
            ks.append(k)
            pb.update(1)

    d2      = np.diff(np.diff(np.array(inertias)))
    k_elbow = ks[np.argmax(d2) + 1]
    k_sil   = ks[np.argmax(silhouettes)]
    k_opt   = k_sil
    tqdm.write(f"      Coude       : k={k_elbow}")
    tqdm.write(f"      Silhouette  : k={k_sil}  → retenu : k={k_opt}")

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
    tqdm.write(f"      Figure Elbow → {FIG_ELBOW}")

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("Elbow terminé ✓")
    return k_opt


# ─────────────────────────────────────────────────────────────────────────────
# 6. CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
def _sort_clusters_by_stress(df, col_raw, stress_cols):
    ndwi_col   = [c for c in stress_cols if "NDWI" in c]
    ndre_col   = [c for c in stress_cols if "NDRE" in c]
    score_cols = ndwi_col + ndre_col or stress_cols
    means      = df.groupby(col_raw)[score_cols].mean().mean(axis=1)
    order      = np.argsort(means.values)[::-1]
    remap      = {old: new for new, old in enumerate(order)}
    return df[col_raw].map(remap)


def run_clustering(df, X_pca, stress_cols, cfg, pbar_global=None):
    method      = cfg["clustering_method"].lower()
    col_cluster = f"cluster_{method}"
    tqdm.write(f"\n[6/9] Clustering — méthode : {method.upper()}")
    tqdm.write(f"      {X_pca.shape[1]} composantes PCA, {len(X_pca):,} pixels")

    # ── K-MEANS ─────────────────────────────────────────────────────────
    if method == "kmeans":
        n_k = cfg["n_clusters"] or elbow_method(X_pca, cfg, pbar_global)
        tqdm.write(f"      K-Means k={n_k}")
        etapes = ["Init centroides", "Fit K-Means", "Tri par stress", "Figure"]
        with _pbar(len(etapes), "K-Means", unit="étape", colour="#4CAF50") as pb:
            pb.set_postfix_str("Init"); pb.update(1)
            km = KMeans(n_clusters=n_k, random_state=42, n_init=10)
            pb.set_postfix_str("Fit…")
            df["_raw"] = km.fit_predict(X_pca)
            pb.update(1)
            pb.set_postfix_str("Tri clusters")
            df[col_cluster] = _sort_clusters_by_stress(df, "_raw", stress_cols)
            df.drop(columns=["_raw"], inplace=True)
            pb.update(1)
            pb.set_postfix_str("Figure")
            _fig_projection(df, X_pca, col_cluster, "K-Means")
            pb.update(1)

    # ── HDBSCAN ─────────────────────────────────────────────────────────
    elif method == "hdbscan":
        if not HDBSCAN_OK:
            raise ImportError("pip install hdbscan")

        mcs        = cfg["hdbscan_min_cluster_size"]
        ms         = cfg["hdbscan_min_samples"]
        eps        = cfg["hdbscan_cluster_selection_epsilon"]
        n_fit      = min(cfg.get("hdbscan_sample_fit", 500_000), len(X_pca))
        chunk_size = cfg.get("hdbscan_chunk_predict", 500_000)

        tqdm.write(f"      min_cluster_size={mcs}, min_samples={ms}, epsilon={eps}")
        tqdm.write(f"      Fit sur {n_fit:,} px, predict par blocs de {chunk_size:,}")

        # Étape A — fit sur sous-échantillon
        rng     = np.random.default_rng(42)
        idx_fit = rng.choice(len(X_pca), size=n_fit, replace=False)
        X_fit   = X_pca[idx_fit]

        clust = hdbscan.HDBSCAN(
            min_cluster_size              = mcs,
            min_samples                   = ms,
            cluster_selection_epsilon     = eps,
            cluster_selection_method      = "eom",
            prediction_data               = True,
            core_dist_n_jobs              = 1         # évite MemoryError workers
        )

        etapes_fit = [f"Fit HDBSCAN ({n_fit:,} px)"]
        with _pbar(len(etapes_fit), "HDBSCAN fit", unit="étape",
                   colour="#E24B4A") as pb:
            pb.set_postfix_str(f"fit {n_fit:,} px…")
            clust.fit(X_fit)
            pb.write(f"      Fit terminé — clusters trouvés (échantillon) : "
                     f"{len(set(clust.labels_)) - (1 if -1 in clust.labels_ else 0)}")
            pb.update(1)

        # Étape B — predict par blocs sur tous les pixels
        n_total  = len(X_pca)
        n_blocs  = -(-n_total // chunk_size)
        labels   = np.full(n_total, -1, dtype=np.int32)

        with _pbar(n_total, "HDBSCAN predict", colour="#FF5722") as pb:
            for b in range(n_blocs):
                s, e       = b * chunk_size, min((b + 1) * chunk_size, n_total)
                lbl, _     = hdbscan.approximate_predict(clust, X_pca[s:e])
                labels[s:e] = lbl
                pb.set_postfix_str(f"bloc {b+1}/{n_blocs}")
                pb.update(e - s)

        n_found = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        tqdm.write(f"      Clusters trouvés : {n_found}")
        tqdm.write(f"      Pixels bruit (−1): {n_noise:,} "
                   f"({100*n_noise/len(labels):.1f}%)")

        df["_raw"]      = labels
        valid_mask      = labels >= 0
        df[col_cluster] = labels
        if valid_mask.sum() > 0:
            valid_df      = df[valid_mask].copy()
            sorted_labels = _sort_clusters_by_stress(valid_df, "_raw", stress_cols)
            df.loc[valid_mask, col_cluster] = sorted_labels.values
        df.drop(columns=["_raw"], inplace=True)

        n_k = n_found
        _fig_projection(df, X_pca, col_cluster, "HDBSCAN")

    # ── GMM ─────────────────────────────────────────────────────────────
    elif method == "gmm":
        n_k     = cfg["n_clusters"] or elbow_method(X_pca, cfg, pbar_global)
        etapes  = ["Fit GMM", "Predict", "Probas", "Tri clusters", "Figure"]
        with _pbar(len(etapes), "GMM", unit="étape", colour="#9C27B0") as pb:
            pb.set_postfix_str("Fit GMM…")
            gmm = GaussianMixture(n_components=n_k, covariance_type="full",
                                  random_state=42, n_init=5)
            gmm.fit(X_pca); pb.update(1)
            pb.set_postfix_str("Predict…")
            raw   = gmm.predict(X_pca)
            probs = gmm.predict_proba(X_pca); pb.update(1)
            pb.set_postfix_str("Calcul probas")
            df["_raw"] = raw
            order_map  = {old: new for new, old in enumerate(
                            np.argsort(df.groupby("_raw")[stress_cols[0]].mean().values)[::-1]
                          )}
            for i in range(n_k):
                orig_i = [k for k, v in order_map.items() if v == i]
                df[f"proba_C{i}"] = probs[:, orig_i[0]] if orig_i else 0.0
            pb.update(1)
            pb.set_postfix_str("Tri clusters")
            df[col_cluster] = _sort_clusters_by_stress(df, "_raw", stress_cols)
            df.drop(columns=["_raw"], inplace=True); pb.update(1)
            pb.set_postfix_str("Figure")
            _fig_projection(df, X_pca, col_cluster, "GMM"); pb.update(1)
    else:
        raise ValueError(f"Méthode inconnue : {method}. Choisir : kmeans, hdbscan, gmm")

    # Résumé distribution
    tqdm.write("      Distribution des clusters :")
    for c, cnt in sorted(df[col_cluster].value_counts().items()):
        lbl = LABELS[c] if 0 <= c < len(LABELS) else ("bruit" if c == -1 else f"C{c}")
        pct = 100 * cnt / len(df)
        tqdm.write(f"        C{c:>2}  {lbl:22s}: {cnt:>10,} px  ({pct:5.1f}%)")

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str(f"Clustering {method.upper()} ✓")
    return df, col_cluster, n_k


def _fig_projection(df, X_pca, col_cluster, title):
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
    tqdm.write(f"      Figure projection → {FIG_PROJ}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. RANDOM FOREST
# ─────────────────────────────────────────────────────────────────────────────
def run_rf(df, stress_cols, col_cluster, cfg, pbar_global=None):
    if not cfg["run_rf"]:
        return
    tqdm.write(f"\n[7/9] Random Forest — importance des indices de stress...")

    valid = df[df[col_cluster] >= 0]
    n_rf  = min(cfg["rf_sample_size"], len(valid))
    sub   = valid.sample(n=n_rf, random_state=42)
    X_rf  = sub[stress_cols].values
    y_rf  = sub[col_cluster].values

    etapes = ["Préparation données", "Entraînement RF", "Calcul importances", "Figure"]
    with _pbar(len(etapes), "Random Forest", unit="étape", colour="#00BCD4") as pb:
        pb.set_postfix_str("Préparation"); pb.update(1)
        pb.set_postfix_str(f"Fit RF ({cfg['rf_n_estimators']} arbres)…")
        rf = RandomForestClassifier(n_estimators=cfg["rf_n_estimators"],
                                    random_state=42, n_jobs=-1)
        rf.fit(X_rf, y_rf); pb.update(1)
        pb.set_postfix_str("Importances")
        imp   = rf.feature_importances_
        order = np.argsort(imp)[::-1]
        for i in order:
            pb.write(f"        {stress_cols[i]:35s}: {imp[i]*100:5.1f}%")
        pb.update(1)
        pb.set_postfix_str("Figure")
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh([stress_cols[i] for i in order[::-1]],
                       [imp[i]*100 for i in order[::-1]],
                       color="#185FA5", alpha=0.85)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        ax.set_xlabel("Importance (%)"); ax.grid(axis="x", alpha=0.3)
        ax.set_title("Random Forest — Importance des indices de stress")
        plt.tight_layout()
        plt.savefig(FIG_RF, dpi=150, bbox_inches="tight"); plt.close()
        pb.write(f"      Figure RF → {FIG_RF}")
        pb.update(1)

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("RF terminé ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 8. STATISTIQUES PAR CLUSTER
# ─────────────────────────────────────────────────────────────────────────────
def plot_stats(df, stress_cols, col_cluster, pbar_global=None):
    tqdm.write(f"\n[8/9] Statistiques par cluster...")
    valid  = df[df[col_cluster] >= 0]
    stats  = valid.groupby(col_cluster)[stress_cols].mean()
    n_idx  = len(stress_cols)

    fig, axes = plt.subplots(1, n_idx, figsize=(4*n_idx, 5), sharey=False)
    if n_idx == 1:
        axes = [axes]

    with _pbar(n_idx, "Stats clusters", unit="indice", colour="#795548") as pb:
        for ax, col in zip(axes, stress_cols):
            pb.set_postfix_str(col.replace("stress_", ""))
            vals   = stats[col].values
            clust  = stats.index.tolist()
            colors = [PALETTE[c % len(PALETTE)] for c in clust]
            labels = [LABELS[c] if 0 <= c < len(LABELS) else f"C{c}" for c in clust]
            bars   = ax.bar(labels, vals, color=colors, alpha=0.85, edgecolor="white")
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
            short  = col.replace("stress_","").replace("_","\n")
            ax.set_title(short, fontsize=9); ax.set_ylabel("Valeur moyenne")
            ax.tick_params(axis="x", rotation=40, labelsize=8)
            ax.grid(axis="y", alpha=0.3)
            pb.update(1)

    fig.suptitle("Moyenne des indices par cluster de stress",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_STATS, dpi=150, bbox_inches="tight"); plt.close()
    tqdm.write(f"      Figure stats → {FIG_STATS}")

    if pbar_global:
        pbar_global.update(1)
        pbar_global.set_postfix_str("Stats terminées ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 9. EXPORTS
# ─────────────────────────────────────────────────────────────────────────────
def export_csv_final(df, stress_cols, pca_cols, col_cluster, out_dir):
    meta = ["pixel_id","row","col","longitude","latitude"]
    fichiers = [
        (f"{out_dir}/stress_indices.csv",   meta + stress_cols + ["NDVI"]),
        (f"{out_dir}/stress_clustered.csv", None),   # None = df complet
    ]
    with _pbar(len(fichiers), "Export CSV", unit="fichier", colour="#607D8B") as pb:
        for path, cols in fichiers:
            pb.set_postfix_str(os.path.basename(path))
            subset = df[cols] if cols else df
            subset.to_csv(path, index=False, float_format="%.6f")
            pb.write(f"      ✓ {path}")
            pb.update(1)


def export_raster(df, col_cluster, mask, rows, cols, profile, method, out_dir):
    tqdm.write("      Export raster GeoTIFF...")
    with _pbar(3, "Export raster", unit="étape",
               colour="#607D8B", leave=False) as pb:
        pb.set_postfix_str("Création grille")
        cluster_map = np.full(
            (profile["height"], profile["width"]), -1, dtype=np.int16)
        pb.update(1)
        pb.set_postfix_str("Remplissage pixels")
        cluster_map[rows, cols] = df[col_cluster].values.astype(np.int16)
        pb.update(1)
        pb.set_postfix_str("Écriture TIF")
        p   = profile.copy()
        p.update(dtype="int16", count=1, nodata=-1)
        tif = f"{out_dir}/stress_map_{method}.tif"
        with rasterio.open(tif, "w", **p) as dst:
            dst.write(cluster_map[np.newaxis, :, :])
        pb.write(f"      ✓ Raster GeoTIFF → {tif}")
        pb.update(1)
    return cluster_map


def export_carte(cluster_map, n_k, method):
    h, w    = cluster_map.shape
    patches = []
    with _pbar(n_k + 2, "Carte PNG", unit="cluster",
               colour="#607D8B", leave=False) as pb:
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        pb.set_postfix_str("Bruit → gris")
        rgb[cluster_map == -1] = (180, 180, 180)
        patches.append(mpatches.Patch(color="#B4B4B4",
                                       label="Bruit / Non-végétation"))
        pb.update(1)
        for c in range(n_k):
            pb.set_postfix_str(LABELS[c] if c < len(LABELS) else f"C{c}")
            col_rgb = tuple(int(v*255) for v in mcolors.to_rgb(PALETTE[c % len(PALETTE)]))
            lbl     = LABELS[c] if c < len(LABELS) else f"Cluster {c}"
            rgb[cluster_map == c] = col_rgb
            patches.append(mpatches.Patch(color=PALETTE[c % len(PALETTE)], label=lbl))
            pb.update(1)
        pb.set_postfix_str("Écriture PNG")
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.imshow(rgb)
        ax.set_title(f"Carte de stress végétal — {method.upper()}",
                     fontsize=14, fontweight="bold", pad=14)
        ax.axis("off")
        ax.legend(handles=patches, loc="lower right", fontsize=9,
                  framealpha=0.9, title="Niveau de stress", title_fontsize=9)
        plt.tight_layout()
        plt.savefig(FIG_CARTE, dpi=150, bbox_inches="tight"); plt.close()
        pb.write(f"      ✓ Carte PNG → {FIG_CARTE}")
        pb.update(1)


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(cfg=CONFIG):
    tqdm.write("=" * 65)
    tqdm.write("  STRESS VÉGÉTAL — PAGRI — WULEME Jean-Paul")
    tqdm.write("=" * 65)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    # Barre globale : 9 étapes principales
    # (Elbow compte comme une étape séparée si méthode != hdbscan)
    n_global = 9
    with _step_bar(n_global) as pg:

        bands, profile, transform         = load_bands(cfg, pg)              # 1
        indices                           = compute_indices(bands, pg)        # 2
        df, stress_cols, mask, rows, cols = build_dataframe(                  # 3
                                                indices, transform, cfg, pg)
        df, X_pca, pca, scaler, pca_cols  = run_pca(df, stress_cols, cfg, pg)# 4
        df, col_cluster, n_k              = run_clustering(                   # 5+6
                                                df, X_pca, stress_cols, cfg, pg)
        run_rf(df, stress_cols, col_cluster, cfg, pg)                         # 7
        plot_stats(df, stress_cols, col_cluster, pg)                          # 8

        tqdm.write(f"\n[9/9] Exports finaux...")
        method = cfg["clustering_method"].lower()
        export_csv_final(df, stress_cols, pca_cols, col_cluster, cfg["output_dir"])
        cluster_map = export_raster(
            df, col_cluster, mask, rows, cols, profile, method, cfg["output_dir"])
        export_carte(cluster_map, n_k, method)
        pg.update(1)
        pg.set_postfix_str("Exports terminés ✓")

    tqdm.write("\n" + "=" * 65)
    tqdm.write("  PIPELINE TERMINÉ")
    tqdm.write(f"  Sorties dans : {cfg['output_dir']}")
    tqdm.write("=" * 65)
    tqdm.write(f"""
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
    # CONFIG["clustering_method"] = "kmeans"
     CONFIG["clustering_method"] = "hdbscan"
    # CONFIG["clustering_method"] = "gmm"

    # ── HDBSCAN : ajuster la sensibilité ─────────────────────────────────
CONFIG["hdbscan_min_cluster_size"] = 200
CONFIG["hdbscan_min_samples"]      = 20

    # ── Sous-échantillonnage spatial (Fix 2 anti-MemoryError) ────────────
    # CONFIG["spatial_stride"] = 3   # 42M → ~5M pixels

    # ── Forcer un k fixe ─────────────────────────────────────────────────
    # CONFIG["n_clusters"] = 5
run_pipeline(CONFIG)