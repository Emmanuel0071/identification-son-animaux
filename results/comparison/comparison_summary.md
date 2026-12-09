# Comparaison des Performances et Coûts de Calcul

- **Machine de benchmark :** Intel64 Family 6 Model 140 Stepping 1, GenuineIntel (8 cœurs logiques, 7.7 Go RAM, device=`cpu`)
- **Évaluation :** jeu de test commun de **119 fichiers uniques** (13 espèces animales), inférence mesurée sur **20 extraits** (prétraitement + prédiction inclus).

## Tableau synthétique

| Modèle | Accuracy | F1-macro | Entraînement | Inférence / audio | Débit | Poids disque | Complexité | FLOPs / audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **SVM RBF (MFCC)** | 84.03% | 84.05% | 8.5 s | 88.2 ms | 11.3 /s | 0.99 Mo | 445 vecteurs support | Non-neuronal |
| **PANNs CNN14 (Transfer)** | 80.67% | 80.87% | 278.4 s | 284.1 ms | 3.5 /s | 314.29 Mo | 80.2M params (532k entraînés) | 19.91 GFLOPs |
| **Random Forest (MFCC)** | 77.31% | 77.31% | 96.4 s | 259.8 ms | 3.9 /s | 15.30 Mo | 400 arbres (94 354 nœuds) | Non-neuronal |
| **CNN 2D Maison (Mel)** | 73.11% | 73.34% | 250.1 s | 26.9 ms | 37.1 /s | 0.89 Mo | 230 269 params | 172.3 MFLOPs |

## Détail du temps d'inférence (prétraitement vs modèle)

| Modèle | Prétraitement | Prédiction modèle | Total par audio |
| :--- | :---: | :---: | :---: |
| **SVM RBF (MFCC)** | 87.1 ms | 1.2 ms | **88.2 ms** |
| **PANNs CNN14 (Transfer)** | 21.0 ms | 263.1 ms | **284.1 ms** |
| **Random Forest (MFCC)** | 87.1 ms | 172.8 ms | **259.8 ms** |
| **CNN 2D Maison (Mel)** | 20.8 ms | 6.1 ms | **26.9 ms** |
