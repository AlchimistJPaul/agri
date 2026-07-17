import os
import pandas as pd
from pathlib import Path


def collect_zone_tables(root_dir, aggregate_by_mission=False):
    """
    Parcourt récursivement root_dir pour trouver tous les fichiers ZONES_TABLE.xlsx,
    les lit, ajoute des colonnes 'mission' et 'indice', et les concatène.

    Si aggregate_by_mission=True, calcule la moyenne de val_moyen par mission et indice,
    et produit un tableau avec une ligne par mission et une colonne par indice.
    """
    root_path = Path(root_dir).resolve()
    print(f"Recherche dans : {root_path}")

    # Recherche avec pathlib (plus fiable sur Windows)
    excel_files = list(root_path.rglob("ZONES_TABLE.xlsx"))
    print(f"Fichiers trouvés : {len(excel_files)}")

    if not excel_files:
        print("Aucun fichier ZONES_TABLE.xlsx trouvé.")
        return

    all_data = []
    for filepath in excel_files:
        print(f"Lecture de {filepath}")
        try:
            df = pd.read_excel(filepath)
            # Extraction du contexte à partir du chemin
            parts = filepath.parts
            mission = None
            indice = None
            for i, part in enumerate(parts):
                # Détection du dossier de mission (format AAAA-MM-JJ_HHMMSS)
                if len(part) == 19 and part[4] == '-' and part[7] == '-' and part[10] == '_':
                    mission = part
                if part == "Decisions" and i + 1 < len(parts):
                    indice = parts[i + 1]
            df['mission'] = mission if mission else "inconnue"
            df['indice'] = indice if indice else "inconnu"
            all_data.append(df)
        except Exception as e:
            print(f"Erreur avec {filepath}: {e}")

    merged = pd.concat(all_data, ignore_index=True)

    if aggregate_by_mission:
        # Moyenne de val_moyen par mission et indice
        agg = merged.groupby(['mission', 'indice'])['val_moyen'].mean().reset_index()
        # Transformation en tableau large : une colonne par indice
        pivot = agg.pivot(index='mission', columns='indice', values='val_moyen').reset_index()
        pivot.columns.name = None
        output = "moyennes_indices_par_mission.csv"
        pivot.to_csv(output, index=False)
        print(f"Agrégation terminée. Fichier sauvegardé : {output}")
    else:
        output = "historique_zones.csv"
        merged.to_csv(output, index=False)
        print(f"Fusion terminée. {len(merged)} lignes sauvegardées dans {output}")


if __name__ == "__main__":
    root = input("Entrez le chemin racine contenant les dossiers de missions (ex: E:/AgriDecideNow/) : ").strip()
    if not root:
        root = os.getcwd()
    # Normalisation : remplacer les backslashes et enlever les guillemets éventuels
    root = root.strip('"').replace('\\', '/')
    mode = input("Voulez-vous une agrégation par mission (oui/non) ? ").strip().lower()
    aggregate = mode.startswith('o')
    collect_zone_tables(root, aggregate_by_mission=aggregate)