# ============================================================
# PROJET : Classification de tumeurs du sein (Breast Cancer)
# Objectif : prédire B (bénigne) vs M (maligne)
# Modèles : Perceptron, Régression logistique, SVM linéaire, MLP
# Évaluation : hold-out 80/20 + validation croisée k=5
# ============================================================

# -------------------------
# 0) IMPORTS
# -------------------------
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

import matplotlib.pyplot as plt


# ============================================================
# 1) CHARGEMENT DES DONNÉES + ANALYSE EXPLORATOIRE (EDA)
# ============================================================

# --- 1.1 Charger les données
data = pd.read_csv('C:/Users/papis/OneDrive/Desktop/ProjetApp/data.csv')

# Suppression des colonnes qui ne nous intéressent pas
data = data.drop(["id", "Unnamed: 32"], axis=1)

#Les colonnes Id et Unnamed:32 ont été supprimées car elles ne contiennent aucune information pertinente pour la classification.
# La colonne Id est un identifiant purement technique,
# tandis que Unnamed:32 correspond à une colonne vide issue de l’importation du fichier CSV.

X = data.drop(columns=["diagnosis"])
y = data["diagnosis"]


# --- 1.2 
print("Dimensions X :", X.shape)
print("Répartition des classes :",)
print(y.value_counts())
print("\nAperçu des données :")
print(X.head())

# --- 1.3 Statistiques descriptives (moyenne, std, min, max, etc.)
print("\nStatistiques descriptives :")
print(X.describe().T)

# --- 1.4 Vérifier les valeurs manquantes
print("\nValeurs manquantes par variable :")
print(X.isna().sum().sort_values(ascending=False).head(30))

# --- 1.5 Corrélations (matrice)
# On affiche un résumé (les plus fortes corrélations) plutôt qu'une grosse heatmap.
corr = X.corr(numeric_only=True).abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
top_corr = upper.stack().sort_values(ascending=False).head(10)
print("\nTop 10 corrélations absolues entre variables :")
print(top_corr)

# --- 1.6 Comparaison simple M vs B sur quelques variables (ex : radius_mean)
# Ici on regarde si des variables discriminent les classes.
vars_to_check = [
    "radius_mean",
    "perimeter_mean",
    "area_mean",
    "concavity_mean"
]

eda_df = X[vars_to_check].copy()
eda_df["diagnosis"] = y

print("\nMoyennes par classe (quelques variables) :")
print(eda_df.groupby("diagnosis")[vars_to_check].mean())

# Boxplot sur une variable pour illustrer
plt.figure()
eda_df.boxplot(column="radius_mean", by="diagnosis")
plt.title("Distribution de radius_mean par classe")
plt.suptitle("")  # retire le titre automatique
plt.xlabel("Classe")
plt.ylabel("radius_mean")
plt.show()


# ============================================================
# 2) MODÉLISATION + ÉVALUATION
#    - 4 modèles
#    - Hold-out 80/20 (train/test)
#    - Validation croisée 5-fold
# ============================================================

# --- 2.1 Split hold-out 80/20 (stratifié = mêmes proportions de classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nHold-out split :")
print("Train :", X_train.shape, "Test :", X_test.shape)

# --- 2.2 Définir les modèles (dans des pipelines avec standardisation)
#  StandardScaler est crucial (SVM, MLP, Perceptron, Logistique)
models = {
    "Perceptron": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", Perceptron(random_state=42))
    ]),
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=42))
    ]),
    "LinearSVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(random_state=42))
    ]),
    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(50, 25),
            activation="relu",
            max_iter=5000,
            random_state=42
        ))
    ])
}

# --- 2.3 Fonction utilitaire : évaluer un modèle en hold-out
def evaluate_holdout(model, X_train, y_train, X_test, y_test, model_name="Model"):
    """
    Entraîne sur train, prédit sur test, affiche accuracy + matrice de confusion.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["B", "M"])  # ordre clair

    print(f"\n===== HOLD-OUT : {model_name} =====")
    print(f"Accuracy (test) : {acc:.4f}")
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["B", "M"])
    disp.plot()
    plt.title(f"Matrice de confusion (Hold-out) - {model_name}")
    plt.show()

    return acc, cm


# --- 2.4 Fonction utilitaire : évaluer un modèle en validation croisée (k=5)
def evaluate_cv(model, X, y, model_name="Model", k=5):
    """
    Validation croisée stratifiée :
    - génère des prédictions par cross_val_predict
    - calcule accuracy globale + matrice de confusion globale
    """
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    # cross_val_predict donne une prédiction pour chaque point
    # en respectant le fait que chaque point est prédit "hors pli"
    y_pred_cv = cross_val_predict(model, X, y, cv=cv)

    acc_cv = accuracy_score(y, y_pred_cv)
    cm_cv = confusion_matrix(y, y_pred_cv, labels=["B", "M"])

    print(f"\n===== CROSS-VALIDATION {k}-fold : {model_name} =====")
    print(f"Accuracy (CV globale) : {acc_cv:.4f}")
    print("\nRapport de classification (CV) :")
    print(classification_report(y, y_pred_cv))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_cv, display_labels=["B", "M"])
    disp.plot()
    plt.title(f"Matrice de confusion (CV {k}-fold) - {model_name}")
    plt.show()

    return acc_cv, cm_cv


# --- 2.5 Exécuter les évaluations pour les 4 modèles + stocker les résultats
results = []

for name, model in models.items():
    # Hold-out
    acc_hold, cm_hold = evaluate_holdout(model, X_train, y_train, X_test, y_test, name)

    # Cross-validation
    acc_cv, cm_cv = evaluate_cv(model, X, y, name, k=5)

    # Stockage pour comparaison finale
    results.append({
        "model": name,
        "accuracy_holdout": acc_hold,
        "accuracy_cv": acc_cv,
        "cm_holdout": cm_hold,
        "cm_cv": cm_cv
    })


# ============================================================
# 3) COMPARAISON FINALE + CONCLUSION
# ============================================================

results_df = pd.DataFrame(results).sort_values(by="accuracy_cv", ascending=False)

print("\n===== COMPARAISON DES MODÈLES =====")
print(results_df[["model", "accuracy_holdout", "accuracy_cv"]])

# Dictionnaire modèle → couleur
colors = {
    "Perceptron": "gray",
    "LogisticRegression": "blue",
    "LinearSVM": "green",
    "MLP": "orange"
}

plt.figure()

# Récupération des couleurs dans le bon ordre
bar_colors = [colors[model] for model in results_df["model"]]

plt.bar(results_df["model"], results_df["accuracy_cv"], color=bar_colors)

plt.title("Accuracy moyenne (CV 5-fold) par modèle")
plt.ylabel("Accuracy (CV)")
plt.xticks(rotation=30, ha="right")

plt.show()


# Exemple d'aide à l'interprétation : faux négatifs vs faux positifs
# Convention : classes ["B", "M"]
# - Faux positifs (FP) : B prédit M (bénigne classée maligne)
# - Faux négatifs (FN) : M prédit B (maligne classée bénigne) => très grave médicalement
def fp_fn_from_cm(cm):
    # cm = [[TP_B, FN_B?], [FP_M?, TP_M]] selon labels.
    # Ici labels = ["B","M"]
    # cm[0,1] = B prédit M => FP (fausse alerte de cancer)
    # cm[1,0] = M prédit B => FN (cancer non détecté)
    fp = cm[0, 1]
    fn = cm[1, 0]
    return fp, fn

print("\n===== ERREURS MÉDICALES =====")
for row in results:
    fp_h, fn_h = fp_fn_from_cm(row["cm_holdout"])
    fp_c, fn_c = fp_fn_from_cm(row["cm_cv"])
    print(f"{row['model']}: Hold-out FP={fp_h}, FN={fn_h} | CV FP={fp_c}, FN={fn_c}")
