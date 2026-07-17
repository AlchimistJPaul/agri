import os
import numpy as np

def check_image(path):
    print("=" * 60)
    print(f"Analyse du fichier : {path}")
    print("=" * 60)

    ext = os.path.splitext(path)[1].lower()

    # =========================
    # CAS TIFF / GEOTIFF
    # =========================
    if ext in [".tif", ".tiff"]:
        import rasterio

        with rasterio.open(path) as src:
            print("📄 Type : TIFF / GeoTIFF")
            print(f"📐 Dimensions : {src.width} x {src.height} pixels")
            print(f"📊 Nombre de bandes : {src.count}")
            print(f"🧬 Type de données : {src.dtypes}")

            # Géoréférencement
            if src.transform:
                res_x = src.transform.a
                res_y = -src.transform.e
                print(f"🗺️ Résolution spatiale : {res_x:.4f} m x {res_y:.4f} m / pixel")

            if src.crs:
                print(f"🌍 CRS : {src.crs}")
            else:
                print("❌ Pas de système de coordonnées (non géoréférencé)")

            # Statistiques par bande
            print("\n📈 Statistiques radiométriques :")
            for i in range(1, src.count + 1):
                band = src.read(i)
                print(f" Bande {i} → min={band.min()} max={band.max()} mean={band.mean():.2f}")

    # =========================
    # CAS JPG / PNG
    # =========================
    elif ext in [".jpg", ".jpeg", ".png"]:
        from PIL import Image

        img = Image.open(path)
        arr = np.array(img)

        print("📄 Type : Image standard (JPG/PNG)")
        print(f"📐 Dimensions : {img.width} x {img.height} pixels")
        print(f"🎨 Mode : {img.mode}")

        if arr.ndim == 3:
            print(f"📊 Nombre de canaux : {arr.shape[2]}")
        else:
            print("📊 Image mono-canal")

        print("\n📈 Statistiques radiométriques :")
        print(f" Min={arr.min()} Max={arr.max()} Mean={arr.mean():.2f}")

        print("\n⚠️ Image NON géoréférencée")

    else:
        print("❌ Format non supporté")

    print("\n✅ Analyse terminée")
    print("=" * 60)


# =========================
# EXÉCUTION
# =========================
if __name__ == "__main__":
    image_path = "C:/Users/paul/Downloads/DJI_20230814123352_0010_D.tif"  # ← à modifier
    check_image(image_path)
