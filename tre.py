import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def analyse_orthophoto_complete(chemin_fichier):
    """
    Script complet d'analyse d'orthophoto
    """

    # Vérifier l'existence du fichier
    if not Path(chemin_fichier).exists():
        print(f"❌ Fichier introuvable : {chemin_fichier}")
        return

    print("=" * 80)
    print(f"ANALYSE DE : {chemin_fichier}")
    print("=" * 80)

    with rasterio.open(chemin_fichier) as src:
        # A. Informations de base
        print("\n🔧 CARACTÉRISTIQUES TECHNIQUES")
        print(f"• Bandes : {src.count}")
        print(f"• Taille : {src.width} × {src.height} px")
        print(f"• Résolution : {src.res[0]:.2f} × {src.res[1]:.2f} m/px")
        print(f"• CRS : {src.crs}")
        print(f"• Type données : {src.dtypes[0]}")
        print(f"• NoData : {src.nodata}")

        # B. Analyse par bande
        print("\n📊 STATISTIQUES PAR BANDE")
        print("-" * 60)

        donnees_bandes = []

        for i in range(1, src.count + 1):
            bande = src.read(i)

            # Préparer les données
            if src.nodata is not None:
                donnees = bande[bande != src.nodata]
                if len(donnees) == 0:
                    donnees = bande
            else:
                donnees = bande

            # Calculer les statistiques
            stats = {
                'num': i,
                'min': float(np.min(donnees)),
                'max': float(np.max(donnees)),
                'moy': float(np.mean(donnees)),
                'med': float(np.median(donnees)),
                'std': float(np.std(donnees)),
                'unique': len(np.unique(donnees))
            }
            donnees_bandes.append(stats)

            # Afficher
            print(f"Bande {i}:")
            print(f"  Min={stats['min']:.1f} | Max={stats['max']:.1f} | Moy={stats['moy']:.1f}")
            print(f"  Méd={stats['med']:.1f} | Std={stats['std']:.1f} | Unique={stats['unique']}")
            print()

        # C. Identification
        print("\n🎯 IDENTIFICATION")
        print("-" * 60)

        n_bandes = src.count
        moyennes = [s['moy'] for s in donnees_bandes]

        if n_bandes == 1:
            print("→ IMAGE MONOBANDE (panchromatique, MNT, classification)")
        elif n_bandes == 3:
            print("→ IMAGE RVB (couleurs naturelles)")
        elif n_bandes == 4:
            # Détecter si dernière bande est alpha
            if donnees_bandes[3]['unique'] <= 256 and donnees_bandes[3]['plage'] < 255:
                print("→ RVB + ALPHA (avec transparence)")
            else:
                print("→ RVB + INFRAROUGE")
        else:
            print(f"→ IMAGE MULTISPECTRALE ({n_bandes} bandes)")

        # D. Conseils d'utilisation
        print("\n💡 CONSEILS D'UTILISATION")
        print("-" * 60)

        if n_bandes >= 3:
            print("Pour visualiser en couleurs naturelles :")
            print(f"  • Composite RVB standard : bandes 1, 2, 3")
            if n_bandes >= 4:
                print(f"  • Composite infrarouge : bandes 4, 3, 2")
                print(f"  • Végétation saine : bande {np.argmax(moyennes) + 1}")

        print(f"\n📈 Pour histogramme : matplotlib.pyplot.hist(bande.flatten(), bins=100)")
        print(f"🎨 Pour composite : np.dstack([bande1, bande2, bande3])")

        return donnees_bandes, src


# Exécution du script
if __name__ == "__main__":
    chemin = "C:/Users/paul/Downloads/tiff.tif"
    resultats, source = analyse_orthophoto_complete(chemin)