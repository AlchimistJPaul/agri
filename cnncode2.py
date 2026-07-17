import rasterio
import numpy as np
import pandas as pd
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
from tqdm import tqdm
import joblib

# ===================================
# CONFIGURATION SPÉCIFIQUE À TON IMAGE
# ===================================
PATH_TIFF = "C:/Users/paul/Downloads/tiff.tif"
TILE_SIZE = 256
STRIDE = 256

RED = 5
RED_EDGE = 6
NIR = 2

# ===================================
# INDICES AGRONOMIQUES
# ===================================
def compute_ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)

def compute_ndre(nir, red_edge):
    return (nir - red_edge) / (nir + red_edge + 1e-6)

def compute_savi(nir, red, L=0.5):
    return ((nir - red) / (nir + red + L)) * (1 + L)

# ===================================
# TEXTURE GLCM
# ===================================
def compute_glcm_features(image):
    image = ((image - image.min()) / (image.max() - image.min() + 1e-6) * 255).astype(np.uint8)
    glcm = graycomatrix(image, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    features = {}
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        features[f"glcm_{prop}"] = graycoprops(glcm, prop)[0, 0]
    return features

# ===================================
# EXTRACTION FEATURES PAR TUILE
# ===================================
def extract_features(tile):
    features = {}

    for b in range(tile.shape[0]):
        band = tile[b]
        features[f"band_{b+1}_mean"] = np.mean(band)
        features[f"band_{b+1}_std"] = np.std(band)

    red = tile[RED]
    nir = tile[NIR]
    red_edge = tile[RED_EDGE]

    ndvi = compute_ndvi(nir, red)
    ndre = compute_ndre(nir, red_edge)
    savi = compute_savi(nir, red)

    features["ndvi_mean"] = np.mean(ndvi)
    features["ndre_mean"] = np.mean(ndre)
    features["savi_mean"] = np.mean(savi)

    # Texture sur bande RED
    features.update(compute_glcm_features(red))

    return features

# ===================================
# CONSTRUCTION DATASET
# ===================================
def build_dataset():
    rows = []
    positions = []

    with rasterio.open(PATH_TIFF) as src:
        for row in tqdm(range(0, src.height - TILE_SIZE, STRIDE)):
            for col in range(0, src.width - TILE_SIZE, STRIDE):

                window = Window(col, row, TILE_SIZE, TILE_SIZE)
                tile = src.read(window=window)

                if np.mean(tile) == 0:
                    continue

                feat = extract_features(tile)
                feat["row"] = row
                feat["col"] = col

                rows.append(feat)
                positions.append((row, col))

    df = pd.DataFrame(rows)
    return df, positions

# ===================================
# ENTRAÎNEMENT RANDOM FOREST
# ===================================
def train_rf(df):

    # ⚠️ Simulation labels par NDVI (à remplacer par tes vrais labels)
    df["label"] = (df["ndvi_mean"] > 0.4).astype(int)

    X = df.drop(["label", "row", "col"], axis=1)
    y = df["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

    model = RandomForestClassifier(n_estimators=200)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== RAPPORT ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "rf_model.pkl")
    joblib.dump(scaler, "scaler.pkl")

    return model, scaler

# ===================================
# GÉNÉRATION CARTE DE CLASSIFICATION
# ===================================
def generate_map(model, scaler, df, positions):

    with rasterio.open(PATH_TIFF) as src:
        classification_map = np.zeros((src.height, src.width))

        X = df.drop(["label", "row", "col"], axis=1)
        X_scaled = scaler.transform(X)

        preds = model.predict(X_scaled)

        for i, (row, col) in enumerate(positions):
            classification_map[row:row+TILE_SIZE, col:col+TILE_SIZE] = preds[i]

        plt.figure(figsize=(8,8))
        plt.imshow(classification_map, cmap="jet")
        plt.title("Carte Zonage Agronomique")
        plt.colorbar()
        plt.show()

# ===================================
# MAIN
# ===================================
if __name__ == "__main__":
    print("Extraction des features...")
    df, positions = build_dataset()

    print("Entraînement Random Forest...")
    model, scaler = train_rf(df)

    print("Génération carte...")
    generate_map(model, scaler, df, positions)