# Comparaison des Performances et Coûts de Calcul

- **Machine de benchmark :** Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (20 cœurs logiques, 15.7 Go RAM, device=`cpu`)
- **Évaluation :** jeu de test commun de **119 fichiers uniques** (13 espèces animales), inférence mesurée sur **20 extraits** (prétraitement + prédiction inclus).

## Tableau synthétique

| Modèle | Accuracy | F1-macro | Entraînement | Inférence / audio | Débit | Poids disque | Complexité | FLOPs / audio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **SVM RBF (MFCC)** | 84.03% | 84.05% | 2.3 s | 28.5 ms | 35.1 /s | 0.99 Mo | 445 vecteurs support | Non-neuronal |
| **PANNs CNN14 (Transfer)** | 83.19% | 83.52% | 102.4 s | 103.3 ms | 9.7 /s | 314.29 Mo | 80.2M params (532k entraînés) | 19.91 GFLOPs |
| **Random Forest (MFCC)** | 77.31% | 77.23% | 19.7 s | 91.7 ms | 10.9 /s | 10.84 Mo | 400 arbres (66 464 nœuds) | Non-neuronal |
| **CNN 2D Maison (Mel)** | 73.11% | 73.34% | 250.1 s | 10.3 ms | 96.8 /s | 0.89 Mo | 230 269 params | 172.3 MFLOPs |
| **CRNN (CNN + GRU/LSTM)** | 57.14% | 55.72% | 617.9 s | 18.3 ms | 54.7 /s | 2.53 Mo | 659 325 params | 275.0 MFLOPs |

## Détail du temps d'inférence (prétraitement vs modèle)

| Modèle | Prétraitement | Prédiction modèle | Total par audio |
| :--- | :---: | :---: | :---: |
| **SVM RBF (MFCC)** | 28.1 ms | 0.3 ms | **28.5 ms** |
| **PANNs CNN14 (Transfer)** | 7.3 ms | 96.1 ms | **103.3 ms** |
| **Random Forest (MFCC)** | 28.1 ms | 63.6 ms | **91.7 ms** |
| **CNN 2D Maison (Mel)** | 7.9 ms | 2.5 ms | **10.3 ms** |
| **CRNN (CNN + GRU/LSTM)** | 8.2 ms | 10.0 ms | **18.3 ms** |
