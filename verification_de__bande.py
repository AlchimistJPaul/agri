import rasterio
import matplotlib.pyplot as plt

ORTHO_PATH = r"prod.tif"

with rasterio.open(ORTHO_PATH) as src:
    print("📌 INFORMATIONS GÉNÉRALES")
    print("------------------------")
    print("Nom du fichier :", ORTHO_PATH)
    print("Nombre de bandes :", src.count)
    print("Dimensions (HxW) :", src.height, "x", src.width)
    print("Type de données :", src.dtypes)
    print("CRS :", src.crs)
    print("Résolution pixel :", src.res)
    print("Transform :", src.transform)

    print("\n📊 INFORMATIONS PAR BANDE")
    print("------------------------")

    for i in range(1, src.count + 1):
        band = src.read(i)
        print(f"Bande {i}")
        print("  Min :", band.min())
        print("  Max :", band.max())
        print("  Moyenne :", band.mean())
        print("  Type :", band.dtype)
import rasterio
import matplotlib.pyplot as plt

ORTHO_PATH = r"prod.tif"

with rasterio.open(ORTHO_PATH) as src:

    fig, axes = plt.subplots(1, src.count, figsize=(18, 5))

    for i in range(1, src.count + 1):
        band = src.read(i)

        ax = axes[i - 1]
        im = ax.imshow(band, cmap="gray")
        ax.set_title(f"Bande {i}")
        ax.axis("off")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Visualisation des bandes de l’orthophoto", fontsize=14)
    plt.tight_layout()
    plt.show()
