# Comparaison des Performances et Coûts de Calcul

- **Machine de benchmark :** Intel64 Family 6 Model 140 Stepping 1, GenuineIntel (8 cœurs logiques, 7.7 Go RAM, device=`cpu`)
- **Évaluation :** jeu de test commun de **119 fichiers uniques** (13 espèces animales), inférence mesurée sur **20 extraits** (prétraitement + prédiction inclus).

## Tableau synthétique

| Modèle | Accuracy | F1-macro | Entraînement | Inférence / audio | Débit | Poids disque | Complexité | FLOPs / audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **SVM RBF (MFCC)** | 84.03% | 84.05% | 8.5 s | 41.3 ms | 24.2 /s | 0.99 Mo | 445 vecteurs support | Non-neuronal |
| **PANNs CNN14 (Transfer)** | 80.67% | 80.87% | 278.4 s | 264.9 ms | 3.8 /s | 314.29 Mo | 80.2M params (532k entraînés) | 19.91 GFLOPs |
| **Random Forest (MFCC)** | 77.31% | 77.31% | 96.4 s | 106.7 ms | 9.4 /s | 15.30 Mo | 400 arbres (94 354 nœuds) | Non-neuronal |
| **CNN 2D Maison (Mel)** | 56.30% | 56.45% | 386.2 s | 24.1 ms | 41.5 /s | 0.89 Mo | 230 269 params | 172.3 MFLOPs |
| **CRNN (CNN + BiGRU)** | 53.78% | 54.01% | 422.2 s | 29.3 ms | 34.1 /s | 2.53 Mo | 659 325 params | 275.0 MFLOPs |

## Détail du temps d'inférence (prétraitement vs modèle)

| Modèle | Prétraitement | Prédiction modèle | Total par audio |
| :--- | :---: | :---: | :---: |
| **SVM RBF (MFCC)** | 40.8 ms | 0.6 ms | **41.3 ms** |
| **PANNs CNN14 (Transfer)** | 15.6 ms | 249.3 ms | **264.9 ms** |
| **Random Forest (MFCC)** | 40.8 ms | 65.9 ms | **106.7 ms** |
| **CNN 2D Maison (Mel)** | 18.2 ms | 6.0 ms | **24.1 ms** |
| **CRNN (CNN + BiGRU)** | 14.7 ms | 14.6 ms | **29.3 ms** |
