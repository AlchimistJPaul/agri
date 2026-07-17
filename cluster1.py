"""
Classification Supervisée par Cluster – Zones Cultivées
========================================================
Pipeline complet :
  1. Chargement du fichier sortie.csv (issu de extract_orthophoto.py)
  2. Prétraitement & normalisation des features
  3. Clustering non-supervisé (KMeans) pour découvrir les zones
  4. Labellisation semi-automatique des clusters (stress hydrique/azoté/sain)
  5. Classification supervisée (Random Forest + SVM + XGBoost)
  6. Évaluation (accuracy, F1, matrice de confusion)
  7. Export des résultats géoréférencés (CSV + GeoJSON)
  8. Visualisation spatiale et graphiques

Dépendances :
    pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost geopandas shapely tqdm
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
import joblib
import json
from tqdm import tqdm

# Sklearn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, roc_auc_score
)
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────

INPUT_CSV      = "sortie.csv"          # Fichier de sortie extract_orthophoto.py
OUTPUT_DIR     = Path("resultats_classification")
N_CLUSTERS     = 5                     # Nombre de zones agronomiques à détecter
RANDOM_STATE   = 42
DOWNSAMPLE_N   = None                  # None = tous les pixels, int = nb max de pixels

# Seuils agronomiques pour labellisation automatique des clusters
THRESHOLDS = {
    # Stress hydrique (NDWI : > 0 = eau/humide, < -0.2 = sec)
    "hydrique_severe":   {"NDWI": (-1.0, -0.3)},
    "hydrique_modere":   {"NDWI": (-0.3, -0.05)},
    # Stress azoté (NDVI : < 0.3 = faible végétation/azote)
    "azote_severe":      {"NDVI": (0.0,  0.25)},
    "azote_modere":      {"NDVI": (0.25, 0.45)},
    # Végétation saine
    "sain":              {"NDVI": (0.45, 1.0), "NDWI": (-0.05, 1.0)},
}

LABEL_COLORS = {
    "sain":            "#2ecc71",
    "hydrique_modere": "#3498db",
    "hydrique_severe": "#1a5276",
    "azote_modere":    "#f39c12",
    "azote_severe":    "#e74c3c",
    "non_cultive":     "#95a5a6",
    "cluster_0":       "#9b59b6",
    "cluster_1":       "#1abc9c",
    "cluster_2":       "#e67e22",
    "cluster_3":       "#2980b9",
    "cluster_4":       "#c0392b",
}


# ─────────────────────────────────────────────────────────────
#  1. CHARGEMENT & PRÉTRAITEMENT
# ─────────────────────────────────────────────────────────────

def load_data(csv_path: str, max_pixels: int = None) -> pd.DataFrame:
    print(f"\n📂  Chargement : {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"    Shape initial : {df.shape}")

    # Sous-échantillonnage si nécessaire
    if max_pixels and len(df) > max_pixels:
        df = df.sample(n=max_pixels, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"    Sous-échantillonné à : {len(df):,} pixels")

    return df


def get_feature_columns(df: pd.DataFrame) -> dict:
    """Identifie automatiquement les colonnes disponibles."""
    cols = df.columns.tolist()
    features = {
        "pixel":    [c for c in cols if c.startswith("pixel_")],
        "hydrique": [c for c in cols if "hydrique" in c],
        "azote":    [c for c in cols if "azote" in c],
        "gps":      [c for c in cols if c in ("longitude", "latitude")],
        "position": [c for c in cols if c in ("row", "col")],
    }
    features["all"] = (features["pixel"] + features["hydrique"] + features["azote"])
    print(f"\n📊  Features détectées :")
    for k, v in features.items():
        if v:
            print(f"    {k:10s} : {v}")
    return features


def preprocess(df: pd.DataFrame, feature_cols: list) -> tuple:
    """Imputation + normalisation."""
    X = df[feature_cols].copy()

    # Imputation des NaN
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    return X_scaled, imputer, scaler


# ─────────────────────────────────────────────────────────────
#  2. CLUSTERING (découverte des zones)
# ─────────────────────────────────────────────────────────────

def find_optimal_k(X_scaled: np.ndarray, k_range=range(2, 9)) -> int:
    """Méthode du coude pour trouver le k optimal."""
    inertias = []
    for k in tqdm(k_range, desc="    Recherche k optimal"):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    # Détection du coude (méthode des différences secondes)
    diffs = np.diff(inertias)
    diffs2 = np.diff(diffs)
    optimal_k = list(k_range)[np.argmin(diffs2) + 1]
    print(f"    K optimal détecté : {optimal_k}")

    # Plot coude
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(k_range), inertias, "bo-", linewidth=2)
    ax.axvline(x=optimal_k, color="red", linestyle="--", label=f"k optimal = {optimal_k}")
    ax.set_xlabel("Nombre de clusters (k)")
    ax.set_ylabel("Inertie (WCSS)")
    ax.set_title("Méthode du Coude – Choix du nombre de zones")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "elbow_curve.png", dpi=150)
    plt.close()

    return optimal_k


def run_kmeans(X_scaled: np.ndarray, n_clusters: int) -> np.ndarray:
    print(f"\n🔵  KMeans clustering (k={n_clusters})...")
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20, max_iter=500)
    labels = km.fit_predict(X_scaled)
    joblib.dump(km, OUTPUT_DIR / "kmeans_model.pkl")
    return labels, km


# ─────────────────────────────────────────────────────────────
#  3. LABELLISATION AUTOMATIQUE DES CLUSTERS
# ─────────────────────────────────────────────────────────────

def auto_label_clusters(df: pd.DataFrame, cluster_labels: np.ndarray, features: dict) -> np.ndarray:
    """
    Assigne une étiquette agronomique à chaque cluster
    en fonction des statistiques moyennes de ses pixels.
    """
    df = df.copy()
    df["cluster"] = cluster_labels

    # Colonnes disponibles pour la labellisation
    ndvi_col  = next((c for c in features["azote"]    if "NDVI"  in c.upper()), None)
    ndwi_col  = next((c for c in features["hydrique"] if "NDWI"  in c.upper()), None)
    ndre_col  = next((c for c in features["azote"]    if "NDRE"  in c.upper()), None)

    cluster_labels_named = {}
    print("\n🏷️   Labellisation des clusters :")

    for cid in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == cid]
        stats = {}
        if ndvi_col:  stats["NDVI"]  = sub[ndvi_col].median()
        if ndwi_col:  stats["NDWI"]  = sub[ndwi_col].median()
        if ndre_col:  stats["NDRE"]  = sub[ndre_col].median()

        # Règles de décision agronomiques
        ndvi  = stats.get("NDVI",  0.5)
        ndwi  = stats.get("NDWI", -0.1)
        ndre  = stats.get("NDRE",  0.3)

        if ndvi < 0.15:
            label = "non_cultive"
        elif ndwi < -0.3:
            label = "hydrique_severe"
        elif ndwi < -0.05:
            label = "hydrique_modere"
        elif ndvi < 0.25 or ndre < 0.15:
            label = "azote_severe"
        elif ndvi < 0.45 or ndre < 0.25:
            label = "azote_modere"
        else:
            label = "sain"

        cluster_labels_named[cid] = label
        pct = len(sub) / len(df) * 100
        print(f"    Cluster {cid} → {label:20s} | "
              f"NDVI={ndvi:.3f}  NDWI={ndwi:.3f}  "
              f"({pct:.1f}% des pixels)")

    named = np.array([cluster_labels_named[c] for c in cluster_labels])
    return named, cluster_labels_named


# ─────────────────────────────────────────────────────────────
#  4. CLASSIFICATION SUPERVISÉE
# ─────────────────────────────────────────────────────────────

def train_classifiers(X_scaled: np.ndarray, y: np.ndarray) -> dict:
    """Entraîne plusieurs classifieurs et retourne le meilleur."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.25, random_state=RANDOM_STATE, stratify=y_enc
    )

    classifiers = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=10, gamma="scale",
            probability=True, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=5,
            learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }

    results = {}
    best_f1, best_name, best_clf = 0, None, None

    print("\n🤖  Entraînement des classifieurs :")
    print(f"    Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    for name, clf in classifiers.items():
        print(f"\n    ▶ {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")
        cv  = cross_val_score(clf, X_scaled, y_enc, cv=5,
                              scoring="f1_weighted", n_jobs=-1).mean()

        print(f"      Accuracy : {acc:.4f}")
        print(f"      F1 (w)   : {f1:.4f}")
        print(f"      CV F1    : {cv:.4f}")

        results[name] = {
            "clf": clf, "acc": acc, "f1": f1, "cv": cv,
            "y_pred": y_pred, "y_test": y_test,
            "classes": le.classes_,
        }

        # Rapport détaillé
        print("\n" + classification_report(
            y_test, y_pred,
            target_names=le.classes_,
            zero_division=0
        ))

        if f1 > best_f1:
            best_f1, best_name, best_clf = f1, name, clf

    print(f"\n🏆  Meilleur classifieur : {best_name} (F1={best_f1:.4f})")
    joblib.dump(best_clf, OUTPUT_DIR / "best_classifier.pkl")
    joblib.dump(le,       OUTPUT_DIR / "label_encoder.pkl")

    return results, best_name, best_clf, le, X_test, y_test


# ─────────────────────────────────────────────────────────────
#  5. VISUALISATIONS
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(results: dict, best_name: str):
    r = results[best_name]
    cm = confusion_matrix(r["y_test"], r["y_pred"])
    classes = r["classes"]

    fig, ax = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes))))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlOrRd",
        xticklabels=classes, yticklabels=classes, ax=ax,
        linewidths=0.5, linecolor="white"
    )
    ax.set_title(f"Matrice de Confusion – {best_name}", fontsize=14, pad=15)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    print("    📊 confusion_matrix.png sauvegardé")


def plot_feature_importance(best_clf, feature_cols: list):
    if not hasattr(best_clf, "feature_importances_"):
        return
    imp = best_clf.feature_importances_
    idx = np.argsort(imp)[::-1][:20]  # top 20

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        [feature_cols[i] for i in idx[::-1]],
        imp[idx[::-1]],
        color=plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(idx)))
    )
    ax.set_title("Importance des Features (Top 20)", fontsize=13)
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()
    print("    📊 feature_importance.png sauvegardé")


def plot_spatial_map(df: pd.DataFrame, label_col: str, title: str, filename: str):
    """Carte spatiale des zones par coordonnées pixel (row/col) ou GPS."""
    use_gps = ("longitude" in df.columns and "latitude" in df.columns
                and df["longitude"].notna().all())

    fig, ax = plt.subplots(figsize=(14, 10))

    unique_labels = df[label_col].unique()
    for lbl in unique_labels:
        sub = df[df[label_col] == lbl]
        color = LABEL_COLORS.get(lbl, "#999999")
        x = sub["longitude"] if use_gps else sub["col"]
        y = sub["latitude"]  if use_gps else -sub["row"]  # inversion axe y
        ax.scatter(x, y, c=color, s=0.5, alpha=0.7, label=lbl, rasterized=True)

    # Légende
    patches = [
        mpatches.Patch(color=LABEL_COLORS.get(l, "#999"), label=l)
        for l in unique_labels
    ]
    ax.legend(handles=patches, loc="upper right", framealpha=0.9, fontsize=9)
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Longitude" if use_gps else "Colonne pixel")
    ax.set_ylabel("Latitude"  if use_gps else "Ligne pixel")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()
    print(f"    🗺️  {filename} sauvegardé")


def plot_pca_clusters(X_scaled: np.ndarray, labels: np.ndarray, title: str, filename: str):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2d = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 7))
    unique = np.unique(labels)
    for lbl in unique:
        mask = labels == lbl
        color = LABEL_COLORS.get(str(lbl), LABEL_COLORS.get(lbl, "#999"))
        ax.scatter(X2d[mask, 0], X2d[mask, 1], c=color, s=1.5,
                   alpha=0.5, label=str(lbl), rasterized=True)

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
    ax.set_title(title, fontsize=13)
    ax.legend(markerscale=8, loc="best", fontsize=8)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()
    print(f"    📊 {filename} sauvegardé")


def plot_index_distribution(df: pd.DataFrame, label_col: str, index_cols: list):
    """Boxplots des indices par classe."""
    n = len(index_cols)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, index_cols):
        data = [df[df[label_col] == lbl][col].dropna().values
                for lbl in df[label_col].unique()]
        labels_list = list(df[label_col].unique())
        bp = ax.boxplot(data, patch_artist=True, notch=False)
        for patch, lbl in zip(bp["boxes"], labels_list):
            patch.set_facecolor(LABEL_COLORS.get(lbl, "#aaa"))
            patch.set_alpha(0.75)
        ax.set_xticklabels(labels_list, rotation=30, ha="right", fontsize=8)
        ax.set_title(col.replace("stress_hydrique_", "💧 ")
                        .replace("stress_azote_", "🌿 ")
                        .replace("pixel_", "🎨 "))
        ax.grid(True, alpha=0.3)

    plt.suptitle("Distribution des Indices par Zone Agronomique", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "index_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    📊 index_distribution.png sauvegardé")


def plot_comparison_bar(results: dict):
    names  = list(results.keys())
    accs   = [r["acc"] for r in results.values()]
    f1s    = [r["f1"]  for r in results.values()]
    cvs    = [r["cv"]  for r in results.values()]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, accs, w, label="Accuracy",  color="#2ecc71", alpha=0.85)
    ax.bar(x,     f1s,  w, label="F1 (weighted)", color="#3498db", alpha=0.85)
    ax.bar(x + w, cvs,  w, label="CV F1",     color="#e74c3c", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des Classifieurs")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "classifiers_comparison.png", dpi=150)
    plt.close()
    print("    📊 classifiers_comparison.png sauvegardé")


# ─────────────────────────────────────────────────────────────
#  6. EXPORT
# ─────────────────────────────────────────────────────────────

def export_results(df: pd.DataFrame, output_csv: str):
    df.to_csv(output_csv, index=False, float_format="%.6f")
    print(f"\n💾  CSV exporté : {output_csv}  ({len(df):,} lignes)")


def export_geojson(df: pd.DataFrame, label_col: str, output_path: str):
    """Export GeoJSON si les colonnes GPS sont disponibles."""
    if "longitude" not in df.columns or "latitude" not in df.columns:
        return
    features = []
    for _, row in df.iterrows():
        lon, lat = row["longitude"], row["latitude"]
        if pd.isna(lon) or pd.isna(lat):
            continue
        feat = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": {
                label_col: row[label_col],
                "cluster":  str(row.get("cluster", "")),
                **{c: round(float(row[c]), 5) for c in df.columns
                   if ("hydrique" in c or "azote" in c) and pd.notna(row[c])}
            }
        }
        features.append(feat)

    geojson = {"type": "FeatureCollection", "features": features}
    with open(output_path, "w") as f:
        json.dump(geojson, f)
    print(f"    🌍  GeoJSON exporté : {output_path}  ({len(features):,} points)")


def zone_statistics(df: pd.DataFrame, label_col: str, features: dict) -> pd.DataFrame:
    """Statistiques par zone agronomique."""
    stat_cols = features["hydrique"] + features["azote"] + features["pixel"]
    stat_cols = [c for c in stat_cols if c in df.columns]

    stats = df.groupby(label_col)[stat_cols].agg(["mean", "std", "median"]).round(4)
    stats["n_pixels"] = df.groupby(label_col).size()
    stats["pct"]      = (stats["n_pixels"] / len(df) * 100).round(2)
    stats.to_csv(OUTPUT_DIR / "zone_statistics.csv")
    print(f"\n📋  Statistiques par zone :\n{stats['n_pixels'].to_frame().join(stats['pct'].to_frame())}")
    return stats


# ─────────────────────────────────────────────────────────────
#  PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────

def main(
    input_csv:   str = INPUT_CSV,
    n_clusters:  int = N_CLUSTERS,
    downsample:  int = DOWNSAMPLE_N,
    auto_k:      bool = False,
):
    OUTPUT_DIR.mkdir(exist_ok=True)
    print("=" * 60)
    print("  CLASSIFICATION SUPERVISÉE – ZONES CULTIVÉES")
    print("=" * 60)

    # ── 1. Chargement ──────────────────────────────────────────
    df = load_data(input_csv, max_pixels=downsample)
    features = get_feature_columns(df)

    if not features["all"]:
        raise ValueError(
            "Aucune feature détectée. Vérifiez que le CSV provient de extract_orthophoto.py"
        )

    # ── 2. Prétraitement ───────────────────────────────────────
    print("\n⚙️   Prétraitement...")
    X_scaled, imputer, scaler = preprocess(df, features["all"])
    joblib.dump(imputer, OUTPUT_DIR / "imputer.pkl")
    joblib.dump(scaler,  OUTPUT_DIR / "scaler.pkl")

    # ── 3. Clustering ──────────────────────────────────────────
    if auto_k:
        n_clusters = find_optimal_k(X_scaled)

    cluster_ids, km_model = run_kmeans(X_scaled, n_clusters)
    df["cluster"] = cluster_ids

    # PCA avant labellisation
    plot_pca_clusters(X_scaled, cluster_ids.astype(str),
                      "Clusters KMeans (PCA 2D)", "pca_kmeans.png")

    # ── 4. Labellisation ───────────────────────────────────────
    named_labels, cluster_map = auto_label_clusters(df, cluster_ids, features)
    df["zone_agro"] = named_labels

    # Carte spatiale des clusters bruts
    plot_spatial_map(df, "zone_agro",
                     "Carte des Zones Agronomiques (Clusters)", "map_zones.png")

    # ── 5. Classification supervisée ──────────────────────────
    results, best_name, best_clf, le, X_test, y_test = train_classifiers(
        X_scaled, named_labels
    )

    # Prédiction sur tout le dataset
    y_all = best_clf.predict(X_scaled)
    df["zone_pred"] = le.inverse_transform(y_all)

    # ── 6. Visualisations ──────────────────────────────────────
    print("\n📈  Génération des graphiques...")
    plot_confusion_matrix(results, best_name)
    plot_feature_importance(best_clf, features["all"])
    plot_comparison_bar(results)
    plot_pca_clusters(X_scaled, df["zone_pred"].values,
                      f"Zones Prédites – {best_name} (PCA 2D)", "pca_predicted.png")

    index_to_plot = (features["hydrique"] + features["azote"])[:6]
    plot_index_distribution(df, "zone_pred", index_to_plot)
    plot_spatial_map(df, "zone_pred",
                     f"Carte des Zones Prédites – {best_name}", "map_predicted.png")

    # ── 7. Statistiques & Export ───────────────────────────────
    zone_statistics(df, "zone_pred", features)
    export_results(df, str(OUTPUT_DIR / "pixels_classifies.csv"))
    export_geojson(df, "zone_pred", str(OUTPUT_DIR / "zones.geojson"))

    # Résumé final
    print("\n" + "=" * 60)
    print("  RÉSULTATS FINAUX")
    print("=" * 60)
    print(f"  Meilleur modèle : {best_name}")
    print(f"  Accuracy        : {results[best_name]['acc']:.4f}")
    print(f"  F1 (weighted)   : {results[best_name]['f1']:.4f}")
    print(f"\n  Fichiers générés dans : {OUTPUT_DIR}/")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"    • {f.name}")


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Classification supervisée par cluster d'un orthophoto"
    )
    parser.add_argument(
        "csv", nargs="?", default=INPUT_CSV,
        help=f"Fichier CSV source (défaut: {INPUT_CSV})"
    )
    parser.add_argument(
        "-k", "--clusters", type=int, default=N_CLUSTERS,
        help=f"Nombre de clusters (défaut: {N_CLUSTERS})"
    )
    parser.add_argument(
        "--auto-k", action="store_true",
        help="Détection automatique du k optimal (méthode du coude)"
    )
    parser.add_argument(
        "-n", "--max-pixels", type=int, default=None,
        help="Nb max de pixels à traiter (None = tous)"
    )
    args = parser.parse_args()

    main(
        input_csv=args.csv,
        n_clusters=args.clusters,
        downsample=args.max_pixels,
        auto_k=args.auto_k,
    )