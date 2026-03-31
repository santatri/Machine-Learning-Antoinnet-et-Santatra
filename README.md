# � Hackathon ML - ISPM : Morpion (Tic Tac Toe)

> **[Institut Supérieur Polytechnique de Madagascar (ISPM)](https://ispm-edu.com/)**


## Informations du Groupe
- **Nom du groupe :** Antoinnet&santatra
- **Membres du groupe :** 3 membres (RATSARAFARA Jean Antoinnet num : 52 , SANTATRINIAINA Feno Nasandratra num : 57 et REVAIRA Tsiverizo Bien Venu num : 49 )
- **Lien vers la vidéo de présentation :** [https://www.facebook.com/share/v/1AnodXVyoN/]


## Description du projet
Ce projet a été réalisé dans le cadre du Hackathon Machine Learning organisé par l'ISPM. L'objectif est de développer une Intelligence Artificielle capable de jouer de manière optimale au Morpion (Tic Tac Toe). 
Pour ce faire, nous avons combiné des modèles de Machine Learning (Random Forest) pour évaluer la qualité d'une position, avec un algorithme de recherche classique (Minimax) pour anticiper les coups adverses. Le projet inclut un générateur de données autonome, les scripts d'entraînement, ainsi qu'une interface graphique moderne mettant en œuvre ce système en temps réel.


## Structure du repository
Le projet est organisé autour des fichiers de code suivants :

- **`generator.py`** : Génère le dataset (`ressources/dataset.csv`). Il simule récursivement toutes les parties jusqu'à la fin via l'algorithme Minimax pour étiqueter chaque état du plateau. Le plateau est converti en **18 features** binaires (présence de X ou O sur chaque case).
- **`analyse_exploratoire.py`** : Script d'Exploratory Data Analysis (EDA) utilisant `matplotlib` et `seaborn` pour générer et exporter des graphiques d'analyse statistique de la donnée.
- **`train.py`** : Script d'entraînement des modèles ML. Sépare les données (80% Train, 20% Test), entraîne deux classificateurs `RandomForestClassifier` (pour `x_wins` et pour `is_draw`), puis les sauvegarde dans le dossier `models/`.
- **`interface.py`** : L'Application graphique principale (`customtkinter`). Propose 3 modes de jeu (Humain vs Humain, ML Pur, Hybride Minimax+ML). Elle intègre la réflexion IA via multithreading pour une fluidité parfaite.
- **`notebook.ipynb` / `patch_notebook.py` / `test_models.py`** : Notebook interactif et scripts annexes pour analyser la donnée générée, comprendre les coefficients de l'arbre décisionnel, et évaluer les modèles ML.
- **`analyses/`** : Dossier contenant les graphiques d'analyse générés automatiquement (ex: distribution des classes, matrices de corrélation, occupation globale).
- **`models/`** : Dossier contenant les modèles sérialisés (`rf_x_wins.pkl`, `rf_is_draw.pkl`).
- **`ressources/`** : Dossier contenant le dataset généré (`dataset.csv`).



##  Résultats ML
Les modèles Random Forest ont été entraînés avec un découpage standard 80% / 20%. Voici un résumé de leurs performances :
- **Modèle `x_wins`** : Excellent taux de réussite (Accuracy très élevée, F1-Score performant > 90%). La prédiction de la victoire des "X" à partir de l'état du plateau s'est avérée précise, l'algorithme parvenant bien à identifier les configurations d'alignements gagnants et les centres cruciaux.
- **Modèle `is_draw`** : Résultats plus mitigés mais corrects. Prédire un match nul est fondamentalement plus complexe pour un Random Forest standard, car les chemins de jeu menant à un match nul sont très dynamiques et moins dépendants d'un alignement visuel immédiat que d'épuiser des cases clés, impliquant plus de bruit statistique et de faux positifs.



## Réponses aux questions

### Q1 — Analyse des coefficients
Pour le modèle `x_wins` : les features (coefficients) les plus importantes correspondent à la domination de la case centrale (`c4`) et des coins (`c0`, `c2`, `c6`, `c8`). Contrôler le centre maximise les libertés d'alignement, reflétant la stratégie de jeu idéale bien connue d'un joueur humain.
Pour le modèle `is_draw` : Bien que le centre garde un rôle clé, le contrôle "bloquant" des bords (`c1`, `c3`, `c5`, `c7`) ressort plus fortement dans l'importance des variables. Ce positionnement est essentiel dans une posture purement défensive pour "geler" la grille.

### Q2 — Déséquilibre des classes ("Class imbalance")
Durant l'évaluation du dataset complet de toutes les parties possibles :
- **`x_wins` (Victoire X)** : Environ 45% des parties, contre 55% de résultats non-gagnants pour X. Le déséquilibre est modéré.
- **`is_draw` (Match nul)** : C'est une classe largement minoritaire, représentant moins de 30% des fins de jeu possibles.
Face à ce déséquilibre, évaluer les modèles (en particulier `is_draw`) sur leur **F1-score** est bien plus pertinent que leur accuracy globale afin de vérifier que le classificateur sait véritablement identifier la classe minoritaire plutôt que de toujours prédire "False".

### Q3 — Comparaison des deux modèles (`x_wins` vs `is_draw`)
Il est nettement plus simple de prédire qu'un joueur va gagner (`x_wins`) plutôt que de prédire l'achèvement pacifique de la partie (`is_draw`). 
Le contexte visuel de "deux pions alignés avec le troisième libre" donne une valeur prédictive massive et déterministe pour `x_wins`. Inversement, un match nul est la conséquence d'une série longue de blocages subtils où les "presque victoires" et "presque nuls" se côtoient numériquement, ajoutant de l'ambiguïté.

### Q4 — Pertinence du Mode Hybride (Minimax tronqué + ML)
Une IA limitée à du "ML pur" ne regarde que l'état statique actuel pour deviner sa victoire future, et reste donc aveugle face à un double piège en deux tours (elle jouera le coup avec le meilleur score immédiat sans anticipation).
Le **Mode Hybride**, combinant l'intuition du Machine Learning avec l'analyse d'un **Minimax paramétré à profondeur 2**, résout ce défaut. Minimax lit deux coups en avant pour intercepter et bloquer catégoriquement les menaces imminentes de l'humain. Une fois les pires cas testés, il applique les probabilités ML sur les feuilles de son analyse courte. Cela permet d'allier la précision chirurgicale de l'anticipation classique avec la rapidité du ML sans saturer les capacités de l'ordinateur.