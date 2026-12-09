# Projet IA 5A

Groupe : LITRA Aurélien & PEYRONNET Emmanuel

---

## Identification de Sons d'Animaux par Intelligence Artificielle

Projet de classification audio dédié à l'identification d'espèces animales à partir de leurs cris et chants, comparant plusieurs approches allant du Machine Learning classique au Deep Learning et au Transfer Learning.

---

## Objectifs du projet

- Constituer et prétraiter un jeu de données audio dédié aux sons d'animaux.
- Mettre en place un pipeline de traitement du signal audio adapté aux spécificités acoustiques animales (hautes fréquences, silences, bruits ambiants).
- Comparer les performances, forces et limites de **4 familles de modèles** sur la même tâche de classification.
- Analyser les résultats afin de justifier le comportement de chaque architecture lors de la soutenance.

---

## Jeu de données (Dataset)

Pour cette première version du projet, nous utilisons exclusivement le jeu de données Kaggle suivant :

- **Nom :** [Sound Classification of Animal Voice](https://www.kaggle.com/datasets/rushibalajiputthewad/sound-classification-of-animal-voice/data) *(par Rushi Balaji Putthewad)*
- **Contenu :** 650 fichiers `.wav` répartis en **13 classes** (50 fichiers bruts par classe) : `Bear`, `Cat`, `Chicken`, `Cow`, `Dog`, `Dolphin`, `Donkey`, `Elephant`, `Frog`, `Horse`, `Lion` *(dossier `Aslan`)*, `Monkey`, `Sheep`.
- **Audit & déduplication :** L'empreinte SHA-256 révèle **59 copies exactement identiques** au sein des classes → **591 fichiers uniques** retenus avant le découpage stratifié 80/20 (**472 train / 119 test**, sauvegardé dans `results/dataset_split.csv`) afin d'éliminer tout *Data Leakage* et d'évaluer les 4 modèles sur exactement le même jeu de test.
- **Téléchargement :**
  - Depuis la page [Kaggle](https://www.kaggle.com/datasets/rushibalajiputthewad/sound-classification-of-animal-voice/data), puis extraction dans un dossier `data/`.
  - Ou directement en Python via `kagglehub` :
    ```python
    import kagglehub

    path = kagglehub.dataset_download("rushibalajiputthewad/sound-classification-of-animal-voice")
    print("Path to dataset files:", path)
    ```

---

## Modèles comparés

Le projet compare quatre architectures afin de mettre en évidence l'impact de la représentation audio et du type de modèle sur la reconnaissance animale :

### 1. Random Forest / SVM (sur caractéristiques MFCC)
- **Principe :** Classification supervisée classique à partir de descripteurs spectraux (MFCC).
- **Forces :** Très efficace pour séparer des animaux aux timbres très distincts (ex. meuglement grave d'une vache vs cri strident d'un coq).
- **Limites :** Peine à discriminer des espèces proches (ex. deux espèces d'oiseaux aux timbres similaires) et ne modélise pas la structure temporelle fine.

### 2. CNN 2D « Maison » (sur Spectrogramme Mel)
- **Principe :** Traitement du spectrogramme Mel comme une image 2D par un réseau de neurones convolutifs.
- **Forces :** Capte efficacement les motifs visuels temps-fréquence (harmoniques d'un miaulement de chat, impulsions verticales d'un aboiement de chien).
- **Paramétrage clé :** Augmenter la fréquence maximale (`fmax`) du spectrogramme jusqu'à **16 000 Hz** (voire **22 050 Hz**), car de nombreux oiseaux et insectes émettent dans des très hautes fréquences habituellement filtrées pour la voix humaine.

### 3. CRNN (CNN + GRU / LSTM)
- **Principe :** Combinaison d'extracteurs convolutifs (CNN) et de couches récurrentes (GRU ou LSTM).
- **Forces :** Architecture de référence pour capturer le **rythme**, la **mélodie** et la dynamique temporelle. Particulièrement adaptée aux chants d'oiseaux ou aux coassements de grenouilles, composés d'enchaînements de syllabes dans le temps.
- **Choix retenu : BiGRU plutôt que LSTM** (`models/model3_crnn.py`) :
  - **Moins de paramètres** : le GRU utilise 2 portes (*reset* et *update*) au lieu des 3 portes + état cellule du LSTM, ce qui réduit le risque de surapprentissage sur un petit jeu de données (~401 fichiers d'entraînement après déduplication).
  - **Plus rapide sur CPU** tout en modélisant efficacement la dynamique temporelle sur des fenêtres de `3 s` (~47 pas de temps après pooling CNN).
  - Un **LSTM** ne se justifierait que sur des séquences nettement plus longues et avec un volume de données beaucoup plus élevé.

### 4. Transfer Learning — BirdNET ou PANNs (CNN14)
- **Principe :** Réutilisation de modèles pré-entraînés à grande échelle sur des données audio :
  - **BirdNET** *(Cornell Lab of Ornithology)* : modèle open-source spécialisé dans les chants d'oiseaux et sons d'animaux.
  - **PANNs (CNN14)** : modèle audio pré-entraîné sur AudioSet.
- **Intérêt :** Permet de comparer les performances d'un modèle spécialisé pré-entraîné face au CNN 2D conçu from scratch, notamment sur des jeux de données de taille limitée.

### Synthèse comparative

| Modèle | Entrée | Points forts | Limites principales |
| :--- | :--- | :--- | :--- |
| **Random Forest / SVM** | MFCC | Rapide, efficace sur timbres opposés | Faible sur espèces proches (oiseaux) |
| **CNN 2D Maison** | Spectrogramme Mel (`fmax` élevé) | Détecte formes harmoniques et impulsions | Capture limitée des séquences longues |
| **CRNN (CNN + GRU/LSTM)** | Spectrogramme Mel | Modélise rythme, mélodie et syllabes | Entraînement plus coûteux |
| **BirdNET / PANNs (CNN14)** | Audio / Spectrogramme | Très hautes performances par Transfer Learning | Moins léger, dépend du domaine pré-entraîné |

---

## Défis acoustiques et bonnes pratiques de prétraitement

Les enregistrements de faune présentent deux pièges majeurs pris en compte dans le pipeline :

### 1. Les longs moments de silence
- **Problème :** Un extrait de 10 secondes en extérieur contient souvent plusieurs secondes de vent ou de silence pour seulement quelques secondes de cri. Un découpage naïf entraîne le modèle sur des segments vides.
- **Solution :** Filtrer les zones inactives à l'aide de `librosa.effects.trim` ou d'un **filtre d'énergie** afin de ne conserver que les fenêtres temporelles où l'animal vocalise réellement.

### 2. Le bruit de fond environnemental (*Data Leakage*)
- **Problème :** Si une espèce est systématiquement enregistrée dans un contexte sonore particulier (ex. loups la nuit avec du vent, poules à la ferme avec un tracteur), le modèle risque d'apprendre à reconnaître le bruit ambiant plutôt que l'animal.
- **Solution :** Appliquer de la **Data Augmentation** durant l'entraînement (injection aléatoire de bruit blanc, vent, pluie, décalages temporels) pour forcer les modèles à se focaliser exclusivement sur la signature acoustique de l'animal.

---

## Pipeline envisagé

```text
Fichiers Audio (.wav / .ogg)
        │
        ▼
Prétraitement (rééchantillonnage, suppression des silences via librosa.effects.trim / filtre d'énergie)
        │
        ▼
Data Augmentation (ajout de bruit aléatoire : vent, pluie, bruit blanc)
        │
        ├──► Extraction MFCC ──────────────► Random Forest / SVM
        │
        ├──► Spectrogramme Mel (fmax haut) ─► CNN 2D Maison & CRNN (CNN + GRU/LSTM)
        │
        └──► Prétraitement dédié ──────────► Transfer Learning (BirdNET / PANNs CNN14)
        │
        ▼
Évaluation & Comparaison (Accuracy, F1-score, Matrice de confusion)
```

---

## Stack technique

- **Langage :** Python 3.12
- **Traitement audio :** `librosa`, `soundfile`, `numpy`
- **Machine Learning :** `scikit-learn`, `joblib`
- **Deep Learning :** PyTorch / TensorFlow *(pour les modèles 2, 3 et 4)*
- **Visualisation :** `matplotlib`, `seaborn`

---

## Résultats — Modèle 1 (Random Forest & SVM sur MFCC)

Pipeline implémenté dans `src/` et `models/model1_rf_svm.py` :
- **Prétraitement :** rééchantillonnage à `22 050 Hz` (mono), suppression des silences (`librosa.effects.trim`, `top_db=25`), normalisation crête.
- **Features (264) :** 40 MFCC + dérivées Δ et ΔΔ (moyenne & écart-type) + centroïde, bande passante, rolloff, ZCR, RMS et contraste spectral.
- **Validation :** `StratifiedGroupKFold` (5 folds groupés par fichier source pour empêcher toute fuite des variantes augmentées).

| Variante | CV F1-macro (5-fold) | Test Accuracy | Test F1-macro | Temps d'entraînement |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (brut)** | 73,00 % | 77,31 % | 77,31 % | 96,4 s |
| **Random Forest (+Aug)** | 70,46 % | 78,15 % | 78,70 % | 218,3 s |
| **SVM RBF (brut)** | **73,12 %** | **84,03 %** | **84,05 %** | **8,5 s** |
| **SVM RBF (+Aug)** | 71,08 % | 81,51 % | 82,11 % | 49,5 s |

**Observations clés pour la soutenance :**
- Le **SVM RBF** surpasse le Random Forest (**84,03 %** vs **78,15 %**) tout en étant beaucoup plus rapide à entraîner sur un espace de 264 features continues standardisées.
- Les timbres très distinctifs atteignent **100 % de F1-score** (`Cow`, `Donkey`, `Sheep`) et **90 %** sur `Lion`.
- Les principales confusions concernent des timbres proches (`Bear` confondu avec `Lion`) ou des cris à forte dynamique temporelle (`Horse`, `Dog`, `Monkey`, `Dolphin`), ce qui motive le passage aux modèles **CNN 2D** et **CRNN**.

### Lancer le Modèle 1

```bash
pip install -r requirements.txt
python models/model1_rf_svm.py
```

Les graphiques et métriques complets sont générés dans `results/model1_rf_svm/` (`confusion_matrix_svm.png`, `confusion_matrix_rf.png`, `model1_comparison.png`, `feature_importance_rf.png`, `metrics.json`).

---

## Résultats obtenus (split commun dédupliqué — 119 fichiers de test, 13 classes)

| Modèle | Script | Test Accuracy | F1-score macro | F1-score pondéré | Dossier résultats |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CNN 2D Maison** *(25 époques)* | `models/model2_cnn.py` | `0.5462` | `0.5348` | `0.5384` | `results/model2_cnn/` |
| **CRNN (CNN + BiGRU)** *(25 époques)* | `models/model3_crnn.py` | `0.4202` | `0.4043` | `0.4046` | `results/model3_crnn/` |

- **Analyse CNN vs CRNN :** À budget égal (25 époques sur 401 échantillons d'entraînement), le CNN 2D converge plus vite et préserve mieux la répartition en bandes de fréquences (`AdaptiveAvgPool2d((4, 2))`). Le CRNN (BiGRU 2 couches) possède davantage de paramètres récurrents et nécessite plus d'époques ou un jeu de données plus grand pour exprimer son avantage séquentiel.

### Analyse des courbes d'apprentissage 
- **CNN 2D (`results/model2_cnn/training_curves_cnn.png`, ~70 époques) :** Convergence régulière (loss de `~2.58` à `~1.00`, accuracy jusqu'à **~75–78 %** en train et validation). Aucun surapprentissage notable ; les pics ponctuels en validation (ex. époque 30) disparaissent après réduction du learning rate par `ReduceLROnPlateau` (~époque 40).
- **CRNN (`results/model3_crnn/training_curves_crnn.png`, ~100 époques) :** Convergence plus lente avec un plateau plus bas (loss à `~1.55–1.60`, accuracy plafonnant autour de **~53–58 %** à partir de l'époque 60). Pas de surapprentissage mais un léger sous-apprentissage relatif par rapport au CNN 2D, lié au nombre plus élevé de paramètres récurrents sur un petit dataset (`401` fichiers) et à l'agrégation fréquentielle avant le `BiGRU`.

---
