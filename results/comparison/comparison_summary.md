# Comparaison des Performances et Coûts de Calcul

- **Machine de benchmark :** Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (20 cœurs logiques, 15.7 Go RAM, device=`cpu`)
- **Évaluation :** jeu de test commun de **119 fichiers uniques** (13 espèces animales), inférence mesurée sur **20 extraits** (prétraitement + prédiction inclus).

## Tableau synthétique

| Modèle | Accuracy | F1-macro | Entraînement | Inférence / audio | Débit | Poids disque | Δ RAM | Complexité | FLOPs / audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **SVM RBF (MFCC)** | 84.03% | 84.05% | 2.3 s | 30.2 ms | 33.1 /s | 0.99 Mo | +2.3 Mo | 445 vecteurs support | Non-neuronal |
| **PANNs CNN14 (Transfer)** | 83.19% | 83.52% | 102.4 s | 105.1 ms | 9.5 /s | 314.29 Mo | +481.2 Mo | 80.2M params (532k entraînés) | 19.91 GFLOPs |
| **Random Forest (MFCC)** | 77.31% | 77.23% | 19.7 s | 83.1 ms | 12.0 /s | 10.84 Mo | +25.7 Mo | 400 arbres (66 464 nœuds) | Non-neuronal |
| **CNN 2D Maison (Mel)** | 56.30% | 56.45% | 386.2 s | 10.9 ms | 91.4 /s | 0.89 Mo | +23.8 Mo | 230 269 params | 172.3 MFLOPs |
| **CRNN (CNN + BiGRU)** | 53.78% | 54.01% | 422.2 s | 16.0 ms | 62.6 /s | 2.53 Mo | +12.0 Mo | 659 325 params | 275.0 MFLOPs |

## Détail du temps d'inférence (prétraitement vs modèle)

| Modèle | Prétraitement | Prédiction modèle | Total par audio |
| :--- | :---: | :---: | :---: |
| **SVM RBF (MFCC)** | 29.8 ms | 0.4 ms | **30.2 ms** |
| **PANNs CNN14 (Transfer)** | 7.7 ms | 97.4 ms | **105.1 ms** |
| **Random Forest (MFCC)** | 29.8 ms | 53.2 ms | **83.1 ms** |
| **CNN 2D Maison (Mel)** | 8.4 ms | 2.5 ms | **10.9 ms** |
| **CRNN (CNN + BiGRU)** | 7.7 ms | 8.2 ms | **16.0 ms** |
