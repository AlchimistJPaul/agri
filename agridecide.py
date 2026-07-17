import pandas as pd

# Charger le fichier fusionné
df = pd.read_csv("historique_zones.csv")

# Agrégation par mission et indice : moyenne de val_moyen, somme surface_m2
agg = df.groupby(['geometry', 'indice']).agg({
    'val_moyen': 'mean',
    'surface_m2': 'sum'
}).reset_index()

# Pivot : une colonne par indice (valeurs = val_moyen)
pivot = agg.pivot(index='geometry', columns='indice', values='val_moyen').reset_index()
pivot.columns.name = None

# Ajouter la surface totale par mission (somme des zones)
surface_totale = df.groupby('geometry')['surface_m2'].sum().reset_index()
pivot = pivot.merge(surface_totale, on='geometry', how='left')

# Sauvegarde
pivot.to_csv("dataset_entrainement.csv", index=False)
print("Fichier créé : dataset_entrainement.csv")
print("Colonnes disponibles :", pivot.columns.tolist())
print("Nombre de missions :", len(pivot))