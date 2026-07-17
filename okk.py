import rasterio
import numpy as np
import os

def analyse_orthophoto(path):
    print("=" * 60)
    print(f" Fichier : {path}")
    print("=" * 60)

    if not os.path.exists(path):
        print("❌ Fichier introuvable")
        return

    with rasterio.open(path) as ds:
        # --- Infos générales ---
        print("🧾 Format / Driver :", ds.driver)
        print("📐 Dimensions     :", ds.width, "x", ds.height, "pixels")
        print("🎨 Bandes         :", ds.count)
        print("🧬 Type de données:", ds.dtypes[0])

        # --- Résolution ---
        res_x, res_y = ds.res
        print(f"📏 Résolution     : {res_x:.4f} x {res_y:.4f} unités / pixel")

        # --- Système de coordonnées ---
        print("🌍 CRS            :", ds.crs)
        print("🧭 Transform      :", ds.transform)

        # --- Emprise ---
        bounds = ds.bounds
        print("📦 Emprise (bbox) :")
        print(f"   xmin={bounds.left:.3f}")
        print(f"   ymin={bounds.bottom:.3f}")
        print(f"   xmax={bounds.right:.3f}")
        print(f"   ymax={bounds.top:.3f}")

        # --- Statistiques par bande ---
        print("\n📊 Statistiques par bande :")
        for i in range(1, ds.count + 1):
            band = ds.read(i)
            print(f"  Bande {i}:")
            print(f"    min = {np.nanmin(band)}")
            print(f"    max = {np.nanmax(band)}")
            print(f"    mean = {np.nanmean(band):.2f}")

    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"\n💾 Taille disque  : {size_mb:.2f} MB")
    print("=" * 60)


# =========================
# UTILISATION
# =========================
if __name__ == "__main__":
    analyse_orthophoto("orthophoto_finale5.tif")
