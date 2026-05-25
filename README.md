Classification de Tumeurs du Sein — Breast Cancer Wisconsin
Comparaison de 4 modèles de classification supervisée (Perceptron, Régression Logistique, SVM Linéaire, MLP)
pour prédire la nature bénigne ou maligne d'une tumeur du sein.
Auteur : Malang BADIANE — Master 2 IMSD, Université de Lorraine

Table des matières

Aperçu du projet
Dataset
Structure du projet
Installation
Utilisation
Méthodologie
Résultats
Analyse des erreurs médicales
Conclusion

Aperçu du projet
Le cancer du sein est l'un des cancers les plus répandus chez les femmes dans le monde. Un diagnostic précoce et fiable est essentiel pour améliorer les chances de survie.
Ce projet compare 4 classifieurs supervisés sur le dataset Breast Cancer Wisconsin pour répondre à la question :
Peut-on prédire automatiquement et fiablement si une tumeur est bénigne (B) ou maligne (M) à partir de mesures morphologiques extraites de biopsies ?

Ce que le projet couvre :

Analyse exploratoire complète (EDA)
Standardisation et pipeline scikit-learn
Évaluation double : Hold-out 80/20 + Validation croisée 5-fold
Analyse médicale des faux négatifs (cancers non détectés)

 Dataset
Breast Cancer Wisconsin (Diagnostic) — UCI ML Repository
Caractéristique Valeur Observations 569 Variables explicatives 30 (numériques)Variable cible diagnosis :
B (bénigne) ou M (maligne)Valeurs manquantes Aucune Répartition des classes B : 357 (62.7%) — M : 212 (37.3%)

Nature des variables : mesures morphologiques des noyaux cellulaires extraites d'images de biopsies — rayon, texture, périmètre, aire, concavité, symétrie, etc. Chaque mesure est déclinée en _mean, _se (erreur standard) et _worst.
Colonnes supprimées : `id` (identifiant technique) et `Unnamed: 32` (colonne vide)

Le rapport complet du projet (PDF, 16 pages) est disponible. 
Il détaille l'analyse exploratoire, les résultats complets de chaque modèle avec matrices de confusion, et la discussion médicale.
