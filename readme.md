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
- **Contenu :** Collection d'enregistrements audio de vocalisations animales variées (mammifères, oiseaux, reptiles, amphibiens : appels, chants, rugissements, grognements, etc.) structurée par classe pour la classification supervisée.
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

## Stack technique *(à finaliser)*

- **Langage :** Python 3.x
- **Traitement audio :** `librosa`, `soundfile`, `numpy`
- **Machine Learning :** `scikit-learn`
- **Deep Learning :** PyTorch *ou* TensorFlow / Keras *(selon choix du projet)*
- **Visualisation :** `matplotlib`, `seaborn`

---

