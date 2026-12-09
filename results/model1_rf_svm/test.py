"""Script de test / démo pour prédire des sons d'animaux avec le Modèle 1 (SVM & RF).

Exemples d'utilisation :
  1) Tester 10 extraits pris au hasard dans le jeu de test (jamais vus à l'entraînement) :
       python results/model1_rf_svm/test.py

  2) Tester 1 extrait par espèce (les 13 classes) :
       python results/model1_rf_svm/test.py --all-classes

  3) Tester votre propre fichier audio (.wav, .mp3, .ogg) :
       python results/model1_rf_svm/test.py "Data_set/Animal-Soundprepros/Aslan/Lion_1.wav"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_preprocessing import DEFAULT_SR, load_and_trim_audio
from src.data_utils import DEFAULT_SPLIT_PATH, resolve_audio_path
from src.features import extract_mfcc_features


def load_models() -> tuple[dict, dict]:
    """Charge les deux meilleurs modèles entraînés (SVM et Random Forest)."""
    svm_bundle = joblib.load(SCRIPT_DIR / "best_svm.joblib")
    rf_bundle = joblib.load(SCRIPT_DIR / "best_rf.joblib")
    return svm_bundle, rf_bundle


def predict_audio(audio_path: Path, bundle: dict, top_k: int = 3) -> list[tuple[str, float]]:
    """Extrait les MFCC d'un fichier audio et renvoie le Top-K des espèces prédites."""
    y_sig, sr = load_and_trim_audio(audio_path, sr=DEFAULT_SR)
    features = extract_mfcc_features(y_sig, sr=sr, include_spectral=True).reshape(1, -1)

    model = bundle["model"]
    le = bundle["label_encoder"]

    probs = model.predict_proba(features)[0]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(str(le.inverse_transform([i])[0]), float(probs[i])) for i in top_idx]


def format_top_k(preds: list[tuple[str, float]]) -> str:
    return " | ".join(f"{cls} ({prob:.1%})" for cls, prob in preds)


def test_single_file(audio_path: Path, svm_bundle: dict, rf_bundle: dict, true_label: str | None = None) -> tuple[bool, bool]:
    """Affiche la prédiction SVM + RF pour un fichier audio."""
    svm_preds = predict_audio(audio_path, svm_bundle, top_k=3)
    rf_preds = predict_audio(audio_path, rf_bundle, top_k=3)

    svm_top1 = svm_preds[0][0]
    rf_top1 = rf_preds[0][0]

    header = f"Fichier : {audio_path.name}"
    if true_label is not None:
        header += f"  (Vrai animal : {true_label})"
    print(header)

    svm_mark = (" [OK]" if svm_top1 == true_label else " [ERREUR]") if true_label else ""
    rf_mark = (" [OK]" if rf_top1 == true_label else " [ERREUR]") if true_label else ""

    print(f"  SVM : {format_top_k(svm_preds)}{svm_mark}")
    print(f"  RF  : {format_top_k(rf_preds)}{rf_mark}")
    print("-" * 70)

    return (svm_top1 == true_label, rf_top1 == true_label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tester les modèles SVM & RF sur des sons d'animaux.")
    parser.add_argument(
        "audio_file",
        nargs="?",
        default=None,
        help="Chemin vers un fichier audio (.wav, .mp3, .ogg) à classifier.",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=10,
        help="Nombre d'extraits aléatoires du jeu de test à évaluer (défaut: 10).",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Teste un extrait du jeu de test pour chacune des 13 classes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine aléatoire optionnelle pour reproduire le tirage.",
    )
    args = parser.parse_args()

    svm_bundle, rf_bundle = load_models()

    # Mode 1 : prédiction sur un fichier audio précis
    if args.audio_file is not None:
        audio_path = Path(args.audio_file)
        if not audio_path.exists():
            audio_path = PROJECT_ROOT / args.audio_file
        if not audio_path.exists():
            print(f"Erreur : fichier introuvable -> {args.audio_file}")
            sys.exit(1)

        print("=" * 70)
        print("PRÉDICTION SUR FICHIER AUDIO")
        print("=" * 70)
        test_single_file(audio_path, svm_bundle, rf_bundle)
        return

    # Mode 2 : démo sur des extraits du jeu de test (jamais vus pendant l'entraînement)
    split_df = pd.read_csv(DEFAULT_SPLIT_PATH)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    if args.all_classes:
        sample_df = pd.concat(
            [g.sample(1, random_state=args.seed) for _, g in test_df.groupby("label")],
            ignore_index=True,
        )
        title = "TEST SUR 1 EXTRAIT PAR ESPÈCE (13 CLASSES — JEU DE TEST)"
    else:
        n_samples = min(args.n, len(test_df))
        sample_df = test_df.sample(n=n_samples, random_state=args.seed).reset_index(drop=True)
        title = f"TEST SUR {n_samples} EXTRAITS ALÉATOIRES DU JEU DE TEST"

    print("=" * 70)
    print(title)
    print("=" * 70)

    svm_correct = 0
    rf_correct = 0
    for _, row in sample_df.iterrows():
        audio_path = resolve_audio_path(row["rel_path"])
        ok_svm, ok_rf = test_single_file(audio_path, svm_bundle, rf_bundle, true_label=row["label"])
        svm_correct += int(ok_svm)
        rf_correct += int(ok_rf)

    total = len(sample_df)
    print(f"Bilan sur cet échantillon ({total} extraits) :")
    print(f"  SVM           : {svm_correct}/{total} ({svm_correct / total:.1%})")
    print(f"  Random Forest : {rf_correct}/{total} ({rf_correct / total:.1%})")


if __name__ == "__main__":
    main()