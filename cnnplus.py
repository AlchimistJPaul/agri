import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# Charger le dataset avec rendement
data = pd.read_csv("dataset_entrainement.csv")

# Séparer les caractéristiques (X) et la cible (y)
# On exclut la colonne 'mission' (non numérique) et on garde les indices + surface
feature_cols = [col for col in data.columns if col not in ['geometry', 'rendement_kg']]
X = data[feature_cols]
y = data['rendement_kg']

# Optionnel : gérer les valeurs manquantes (si certains indices sont absents)
X = X.fillna(X.mean())

# Séparer en train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraîner le modèle
model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Évaluation
y_pred = model.predict(X_test)
print(f"Erreur Absolue Moyenne (MAE) : {mean_absolute_error(y_test, y_pred):.2f} kg")
print(f"R² : {r2_score(y_test, y_pred):.2f}")

# Validation croisée (optionnel)
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
print(f"R² moyen par validation croisée : {scores.mean():.2f} (+/- {scores.std():.2f})")

# Importance des caractéristiques
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nImportance des variables :")
print(importances)

# Sauvegarder le modèle pour réutilisation
joblib.dump(model, "modele_rendement.pkl")
print("Modèle sauvegardé sous 'modele_rendement.pkl'")