import rasterio
import numpy as np
import joblib
from scipy.ndimage import gaussian_filter

# =====================================================
# CONFIGURATION
# =====================================================

indices_paths = {
    "NDVI": "C:/Users/paul/Downloads/AgriDecideNow/2026-01-20_132039/M3M/Mosaiques/NDVI.tif",
    "NDRE": "C:/Users/paul/Downloads/AgriDecideNow/2026-01-20_132039/M3M/Mosaiques/NDRE.tif",
    "GNDVI": "C:/Users/paul/Downloads/AgriDecideNow/2026-01-20_132039/M3M/Mosaiques/GNDVI.tif" #,
    #"CIre": "C:/Users/paul/Downloads/AgriDecideNow/2026-01-20_132039/M3M/Mosaiques/CIre.tif"
}

model_path = "modele_azote_rf.joblib"
output_path = "Mosaiques/AZOTE_estime_kg_ha.tif"

# Limites agronomiques réalistes (à adapter)
N_MIN = 0
N_MAX = 250   # kg/ha

# =====================================================
# 1️⃣ LECTURE DES RASTERS
# =====================================================

arrays = {}
profile = None

print("📥 Chargement des indices...")

for name, path in indices_paths.items():
    with rasterio.open(path) as src:
        arrays[name] = src.read(1).astype("float32")
        if profile is None:
            profile = src.profile

print("✅ Indices chargés")

# =====================================================
# 2️⃣ STACK DES FEATURES (H, W, 4)
# =====================================================

stack = np.stack([
    arrays["NDVI"],
    arrays["NDRE"],
    arrays["GNDVI"] #,
    #arrays["CIre"]
], axis=-1)

H, W, C = stack.shape
print(f"🧩 Image : {H} x {W} pixels | {C} variables")

X = stack.reshape(-1, C)

# =====================================================
# 3️⃣ GESTION DES PIXELS INVALIDES
# =====================================================

mask_valid = np.all(np.isfinite(X), axis=1)
X_valid = X[mask_valid]

print(f"🔍 Pixels valides : {X_valid.shape[0]} / {X.shape[0]}")

# =====================================================
# 4️⃣ CHARGEMENT DU MODÈLE IA
# =====================================================

print("🧠 Chargement du modèle IA...")
model = joblib.load(model_path)
print("✅ Modèle chargé")

# =====================================================
# 5️⃣ PRÉDICTION PIXEL PAR PIXEL
# =====================================================

print("🚀 Prédiction azote pixel par pixel...")

N_pred = np.full(X.shape[0], np.nan, dtype="float32")
N_pred[mask_valid] = model.predict(X_valid)

N_map = N_pred.reshape(H, W)

# =====================================================
# 6️⃣ POST-TRAITEMENT AGRONOMIQUE
# =====================================================

# Limites réalistes
N_map = np.clip(N_map, N_MIN, N_MAX)

# Lissage spatial léger (optionnel mais recommandé)
N_map = gaussian_filter(N_map, sigma=1)

# =====================================================
# 7️⃣ SAUVEGARDE GEO-TIFF
# =====================================================

profile.update(
    dtype="float32",
    count=1,
    compress="lzw",
    nodata=np.nan
)

with rasterio.open(output_path, "w", **profile) as dst:
    dst.write(N_map.astype("float32"), 1)

print("\n🎉 CARTE D’AZOTE GÉNÉRÉE AVEC SUCCÈS")
print("📍 Fichier :", output_path)
print("📊 Unité   : kg/ha")
