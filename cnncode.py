"""
agri_pipeline.py
Pipeline modulaire pour :
 - Classification supervisée (RandomForest) sur tuiles (NDVI, textures, stats)
 - Segmentation Deep Learning (U-Net, PyTorch)

Auteur: Jean-Paul (template généré)
"""

import os
import math
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
from tqdm import tqdm

# Optional PyTorch parts
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# ---------------------------
# CONFIG (adapter ici)
# ---------------------------
PATH_TIFF = "C:/Users/paul/Downloads/tiff.tif"  # orthophoto multispectrale (bandes, h, w)
PATH_MASK = None  # GeoTIFF binaire/labels si tu as des masques pixelwise, sinon None
TILE_SIZE = 256
STRIDE = 256
RED_BAND_IDX = 2   # index 0-based, adapter selon ton fichier
NIR_BAND_IDX = 3   # index 0-based
GLCM_DISTANCES = [1, 2]  # distances pour GLCM
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
RF_MODEL_PATH = "rf_agri_model.joblib"
SCALER_PATH = "scaler.joblib"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------
# UTILS: NDVI, tileing
# ---------------------------
def compute_ndvi(nir, red):
    """NDVI stable: (NIR - RED) / (NIR + RED + eps)."""
    eps = 1e-6
    ndvi = (nir.astype(np.float32) - red.astype(np.float32)) / (nir + red + eps)
    return ndvi

def iter_tiles(src, tile_size=TILE_SIZE, stride=STRIDE):
    """Itérateur (window, (row_off, col_off)) yield windows covering the raster."""
    h, w = src.height, src.width
    for row_off in range(0, h - tile_size + 1, stride):
        for col_off in range(0, w - tile_size + 1, stride):
            yield Window(col_off, row_off, tile_size, tile_size), (row_off, col_off)

# ---------------------------
# FEATURES extraction
# ---------------------------
def compute_glcm_features(gray_uint8, distances=GLCM_DISTANCES, angles=GLCM_ANGLES):
    """
    Retourne un dict de propriétés Haralick (contraste, homogeneite, correlation, energie)
    gray_uint8: 2D uint8 image
    """
    props = {}
    # compute GLCM (levels inferred from 0-255)
    glcm = greycomatrix(gray_uint8, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
    # choose properties to extract
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']:
        vals = greycoprops(glcm, prop)  # shape = (len(distances), len(angles))
        props[f"glcm_{prop}_mean"] = float(np.mean(vals))
        props[f"glcm_{prop}_std"] = float(np.std(vals))
    return props

def extract_tile_features(tile_array, red_idx=RED_BAND_IDX, nir_idx=NIR_BAND_IDX):
    """
    tile_array: np.array shape (bands, H, W)
    Retour: dict de features
    """
    features = {}
    bands, H, W = tile_array.shape

    # 1) stats par bande (mean, std, percentiles)
    for b in range(bands):
        band = tile_array[b].astype(np.float32)
        # ignorer si tout 0
        features[f"b{b+1}_mean"] = float(np.mean(band))
        features[f"b{b+1}_std"] = float(np.std(band))
        features[f"b{b+1}_p50"] = float(np.percentile(band, 50))
        features[f"b{b+1}_p95"] = float(np.percentile(band, 95))

    # 2) NDVI (si indices valables)
    if 0 <= red_idx < bands and 0 <= nir_idx < bands:
        red = tile_array[red_idx]
        nir = tile_array[nir_idx]
        ndvi = compute_ndvi(nir, red)
        features["ndvi_mean"] = float(np.nanmean(ndvi))
        features["ndvi_std"] = float(np.nanstd(ndvi))
        features["ndvi_p10"] = float(np.nanpercentile(ndvi, 10))
        features["ndvi_p90"] = float(np.nanpercentile(ndvi, 90))
    else:
        features["ndvi_mean"] = np.nan
        features["ndvi_std"] = np.nan

    # 3) texture GLCM on the red band (uint8)
    try:
        red_band = tile_array[red_idx]
        # rescale to uint8 for GLCM (preserve contrast)
        rb = red_band.copy()
        if np.nanmax(rb) - np.nanmin(rb) > 0:
            rb = ((rb - np.nanmin(rb)) / (np.nanmax(rb) - np.nanmin(rb)) * 255).astype(np.uint8)
        else:
            rb = np.zeros_like(rb, dtype=np.uint8)
        glcm_feats = compute_glcm_features(rb)
        features.update(glcm_feats)
    except Exception as e:
        # si problème de GLCM -> remplir NaN
        for k in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']:
            features[f"glcm_{k}_mean"] = np.nan
            features[f"glcm_{k}_std"] = np.nan

    return features

# ---------------------------
# BUILD DATASET from raster
# ---------------------------
def build_tile_dataset(img_path, mask_path=None, tile_size=TILE_SIZE, stride=STRIDE, red_idx=RED_BAND_IDX, nir_idx=NIR_BAND_IDX):
    """
    Parcourt l'orthophoto, découpe en tuiles, extrait features.
    Si mask_path fourni, calcule label par majorité (mode) dans la tuile.
    Retour: pandas.DataFrame (features) et metadata list pour reconstruction.
    """
    rows = []
    meta = []
    with rasterio.open(img_path) as src_img:
        bands = src_img.count
        for window, (row_off, col_off) in tqdm(list(iter_tiles(src_img, tile_size, stride)), desc="Tiles"):
            tile = src_img.read(window=window)
            # ignore tile vide
            if np.all(tile == 0):
                continue
            feat = extract_tile_features(tile, red_idx, nir_idx)
            feat['row_off'] = int(row_off)
            feat['col_off'] = int(col_off)
            rows.append(feat)
            meta.append({'window': window, 'row_off': row_off, 'col_off': col_off})

    df = pd.DataFrame(rows)
    # If mask available, compute label per tile
    if mask_path:
        labels = []
        with rasterio.open(mask_path) as src_mask:
            for m in meta:
                w = m['window']
                mask_tile = src_mask.read(1, window=w)
                # majority label (mode)
                vals, counts = np.unique(mask_tile, return_counts=True)
                if len(vals) == 0:
                    labels.append(0)
                else:
                    labels.append(int(vals[np.argmax(counts)]))
        df['label'] = labels

    return df, meta

# ---------------------------
# RANDOM FOREST pipeline
# ---------------------------
def train_random_forest(df, label_col='label', test_size=0.2, random_state=42, model_path=RF_MODEL_PATH, scaler_path=SCALER_PATH):
    """Entraîne RF sur dataframe de features (doit contenir label_col)."""
    if label_col not in df.columns:
        raise ValueError("Dataset must contain labels for supervised training.")

    feat_cols = [c for c in df.columns if c not in ['row_off', 'col_off', 'label']]
    X = df[feat_cols].fillna(0).values
    y = df[label_col].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=random_state)
    clf.fit(X_train_s, y_train)

    # évaluation
    y_pred = clf.predict(X_test_s)
    print("=== Classification report ===")
    print(classification_report(y_test, y_pred))
    print("=== Confusion matrix ===")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Model saved -> {model_path}, scaler -> {scaler_path}")
    return clf, scaler, feat_cols

def predict_rf_on_image(img_path, meta, clf, scaler, feat_cols, out_tif="rf_prediction.tif", tile_size=TILE_SIZE):
    """
    Prédit les labels pour chaque tuile (meta doit contenir les windows in same order as df rows).
    Reconstruit une raster d'labels.
    """
    # create an empty array for labels
    with rasterio.open(img_path) as src:
        height, width = src.height, src.width
        profile = src.profile
        profile.update(count=1, dtype=rasterio.uint8)

        full_map = np.zeros((height, width), dtype=np.uint8)

        # We need to re-extract features per tile in same order meta -> but user likely will pass df + meta matching
        # Here assume that `meta` is a list of dicts in same order as df rows.
        for m in tqdm(meta, desc="Predicting tiles"):
            window = m['window']
            # read tile and compute features
            tile = src.read(window=window)
            feat = extract_tile_features(tile)
            X = np.array([feat[c] if c in feat else 0.0 for c in feat_cols], dtype=np.float32).reshape(1, -1)
            Xs = scaler.transform(X)
            pred = clf.predict(Xs)[0]
            # write into full_map
            ro, co = int(window.row_off), int(window.col_off)
            full_map[ro:ro+tile_size, co:co+tile_size] = int(pred)

        # save
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(full_map.astype(rasterio.uint8), 1)

    print(f"Prediction map saved: {out_tif}")
    return out_tif

# ---------------------------
# UNet (PyTorch) simple impl
# ---------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base_c=32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base_c)
        self.pool = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_c, base_c*2)
        self.enc3 = DoubleConv(base_c*2, base_c*4)
        self.enc4 = DoubleConv(base_c*4, base_c*8)
        self.center = DoubleConv(base_c*8, base_c*16)
        self.up4 = nn.ConvTranspose2d(base_c*16, base_c*8, 2, stride=2)
        self.dec4 = DoubleConv(base_c*16, base_c*8)
        self.up3 = nn.ConvTranspose2d(base_c*8, base_c*4, 2, stride=2)
        self.dec3 = DoubleConv(base_c*8, base_c*4)
        self.up2 = nn.ConvTranspose2d(base_c*4, base_c*2, 2, stride=2)
        self.dec2 = DoubleConv(base_c*4, base_c*2)
        self.up1 = nn.ConvTranspose2d(base_c*2, base_c, 2, stride=2)
        self.dec1 = DoubleConv(base_c*2, base_c)
        self.outconv = nn.Conv2d(base_c, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        c = self.center(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(c), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = self.outconv(d1)
        return out

# ---------------------------
# PyTorch Dataset for tiles + masks
# ---------------------------
class TilesDataset(Dataset):
    def __init__(self, img_path, mask_path, windows, transform=None):
        self.img_path = img_path
        self.mask_path = mask_path
        self.windows = windows
        self.transform = transform

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx]
        with rasterio.open(self.img_path) as src:
            tile = src.read(window=window).astype(np.float32)  # (bands, H, W)
        with rasterio.open(self.mask_path) as srcm:
            mask = srcm.read(1, window=window).astype(np.uint8)  # (H, W)

        # normalize simple: divide by max per band
        for b in range(tile.shape[0]):
            m = np.nanmax(tile[b])
            if m > 0:
                tile[b] = tile[b] / m

        # to tensor
        x = torch.from_numpy(tile).float()
        y = torch.from_numpy(mask[None, ...]).long()  # (1, H, W)
        if self.transform:
            x = self.transform(x)
        return x, y.squeeze(0)

# ---------------------------
# TRAIN U-Net
# ---------------------------
def train_unet(img_path, mask_path, windows, epochs=20, batch_size=8, lr=1e-3, in_ch=3, out_ch=2):
    """
    windows: list of rasterio.Window used to construct dataset (must correspond to tiles)
    in_ch: number of input channels to the UNet (e.g. 3 or 4 or bands count)
    out_ch: number of classes (2 for binary)
    """
    transform = None  # could add augmentations
    dataset = TilesDataset(img_path, mask_path, windows, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    model = UNet(in_ch=in_ch, out_ch=out_ch).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            preds = model(xb)
            # preds: (B, out_ch, H, W), yb: (B, H, W)
            loss = criterion(preds, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
        print(f"Epoch {ep+1}/{epochs} - loss: {running_loss/len(loader):.4f}")

    # Save model
    torch.save(model.state_dict(), "unet_agri.pth")
    print("UNet model saved -> unet_agri.pth")
    return model

# ---------------------------
# INFERENCE UNet and reconstruction
# ---------------------------
def predict_unet_on_image(img_path, windows, model, out_tif="unet_pred.tif", tile_size=TILE_SIZE):
    model.eval()
    # prepare output raster
    with rasterio.open(img_path) as src:
        height, width = src.height, src.width
        profile = src.profile
        profile.update(count=1, dtype=rasterio.uint8)
        out = np.zeros((height, width), dtype=np.uint8)

        for w in tqdm(windows, desc="UNet inference"):
            tile = src.read(window=w).astype(np.float32)
            for b in range(tile.shape[0]):
                m = np.nanmax(tile[b])
                if m > 0: tile[b] = tile[b] / m
            x = torch.from_numpy(tile).unsqueeze(0).to(DEVICE).float()  # (1, C, H, W)
            with torch.no_grad():
                p = model(x)  # (1, out_ch, H, W)
                pred = p.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            ro, co = int(w.row_off), int(w.col_off)
            out[ro:ro+tile_size, co:co+tile_size] = pred

        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out.astype(rasterio.uint8), 1)
    print("UNet prediction saved ->", out_tif)
    return out_tif

# ---------------------------
# EXAMPLE main usage
# ---------------------------
if __name__ == "__main__":
    # 1) Build dataset (features) from orthophoto
    print("Building tile dataset (features)...")
    df, meta = build_tile_dataset(PATH_TIFF, mask_path=PATH_MASK, tile_size=TILE_SIZE, stride=STRIDE)

    # If PATH_MASK provided and df has label -> train RF
    if PATH_MASK and 'label' in df.columns:
        print("Training RandomForest...")
        clf, scaler, feat_cols = train_random_forest(df, label_col='label')
    else:
        print("No labels found, skipping RF training. Save features to CSV for offline labeling.")
        df.to_csv("tile_features.csv", index=False)
        print("Saved -> tile_features.csv")

    # If labels and you prefer UNet training, prepare windows list for dataset
    if PATH_MASK:
        # windows for UNet dataset = meta windows
        windows = [m['window'] for m in meta]
        # For UNet, decide in_ch = number of bands in your raster (or choose subset like [R,G,NIR])
        with rasterio.open(PATH_TIFF) as s:
            in_ch = s.count
        # train UNet (this may require GPU)
        print("Training UNet (this may be slow)...")
        model = train_unet(PATH_TIFF, PATH_MASK, windows, epochs=10, batch_size=4, lr=1e-3, in_ch=in_ch, out_ch=2)

    print("Done.")