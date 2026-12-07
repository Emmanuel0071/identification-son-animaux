"""Modèle 1 : Classification de sons d'animaux par Random Forest et SVM sur MFCC.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_preprocessing import DEFAULT_SR, augment_audio, load_and_trim_audio
from src.data_utils import get_or_create_splits, resolve_audio_path
from src.features import extract_mfcc_features, get_feature_names

RESULTS_DIR = PROJECT_ROOT / "results" / "model1_rf_svm"
RANDOM_STATE = 42
N_AUGMENTATIONS = 2


def build_feature_matrices(
    split_df: pd.DataFrame,
    n_augmentations: int = N_AUGMENTATIONS,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Extrait les features MFCC pour le train (brut + augmenté) et le test (brut uniquement)."""
    rng = np.random.default_rng(random_state)

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    X_train_raw, y_train_raw, groups_raw = [], [], []
    X_train_aug, y_train_aug, groups_aug = [], [], []

    print(f"[Extraction] Train : {len(train_df)} fichiers uniques (+ {n_augmentations}x augmentation)...")
    for idx, (_, row) in enumerate(train_df.iterrows(), start=1):
        audio_path = resolve_audio_path(row["rel_path"])
        y_sig, sr = load_and_trim_audio(audio_path, sr=DEFAULT_SR)
        feat = extract_mfcc_features(y_sig, sr=sr, include_spectral=True)

        X_train_raw.append(feat)
        y_train_raw.append(row["label"])
        groups_raw.append(int(row["file_id"]))

        X_train_aug.append(feat)
        y_train_aug.append(row["label"])
        groups_aug.append(int(row["file_id"]))

        for _ in range(n_augmentations):
            y_var = augment_audio(y_sig, sr=sr, rng=rng)
            feat_var = extract_mfcc_features(y_var, sr=sr, include_spectral=True)
            X_train_aug.append(feat_var)
            y_train_aug.append(row["label"])
            groups_aug.append(int(row["file_id"]))

        if idx % 100 == 0 or idx == len(train_df):
            print(f"  -> Train traité : {idx}/{len(train_df)}")

    X_test, y_test = [], []
    print(f"[Extraction] Test  : {len(test_df)} fichiers uniques (sans augmentation)...")
    for _, row in test_df.iterrows():
        audio_path = resolve_audio_path(row["rel_path"])
        y_sig, sr = load_and_trim_audio(audio_path, sr=DEFAULT_SR)
        feat = extract_mfcc_features(y_sig, sr=sr, include_spectral=True)
        X_test.append(feat)
        y_test.append(row["label"])

    return {
        "X_train_raw": np.vstack(X_train_raw),
        "y_train_raw": np.array(y_train_raw),
        "groups_raw": np.array(groups_raw),
        "X_train_aug": np.vstack(X_train_aug),
        "y_train_aug": np.array(y_train_aug),
        "groups_aug": np.array(groups_aug),
        "X_test": np.vstack(X_test),
        "y_test": np.array(y_test),
    }


def train_and_evaluate(
    name: str,
    estimator,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
) -> dict:
    """Optimise les hyperparamètres par StratifiedGroupKFold (5 folds) et évalue sur le test set."""
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train, groups=groups)
    elapsed = time.perf_counter() - t0

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, target_names=class_names, digits=3)
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )

    # Top paires confondues (hors diagonale)
    confusions = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confusions.append(
                    {
                        "true": class_names[i],
                        "predicted": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    confusions.sort(key=lambda x: x["count"], reverse=True)

    print(
        f"  -> {name:<28} | CV F1-macro: {grid.best_score_:.4f} | "
        f"Test Acc: {acc:.4f} | Test F1-macro: {f1_macro:.4f} ({elapsed:.1f}s)"
    )
    print(f"     Meilleurs hyperparamètres : {grid.best_params_}")

    return {
        "name": name,
        "best_model": best_model,
        "best_params": grid.best_params_,
        "cv_f1_macro": float(grid.best_score_),
        "test_accuracy": acc,
        "test_f1_macro": f1_macro,
        "test_f1_weighted": f1_weighted,
        "train_time_sec": round(elapsed, 2),
        "confusion_matrix": cm,
        "classification_report_str": report_str,
        "classification_report_dict": report_dict,
        "top_confusions": confusions[:10],
        "y_pred": y_pred,
    }


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, out_path: Path) -> None:
    """Sauvegarde la matrice de confusion sous forme de heatmap lisible."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_comparison(results: list[dict], out_path: Path) -> None:
    """Trace un comparatif visuel Accuracy / F1-macro entre les variantes de Modèle 1."""
    labels = [r["name"] for r in results]
    cv_f1 = [r["cv_f1_macro"] for r in results]
    test_acc = [r["test_accuracy"] for r in results]
    test_f1 = [r["test_f1_macro"] for r in results]

    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(10, 5.5))
    b1 = plt.bar(x - width, cv_f1, width, label="CV F1-macro (5-fold)", color="#4C72B0")
    b2 = plt.bar(x, test_acc, width, label="Test Accuracy", color="#55A868")
    b3 = plt.bar(x + width, test_f1, width, label="Test F1-macro", color="#DD8452")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2%}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("Modèle 1 (MFCC) : Random Forest vs SVM — Comparatif", fontsize=13, fontweight="bold")
    plt.xticks(x, labels, rotation=15, ha="right")
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(rf_model, feature_names: list[str], out_path: Path, top_k: int = 15) -> None:
    """Trace les top-k caractéristiques les plus discriminantes selon Random Forest."""
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[-top_k:]

    plt.figure(figsize=(9, 6))
    plt.barh([feature_names[i] for i in idx], importances[idx], color="#4C72B0")
    plt.xlabel("Importance (Gini)")
    plt.title(f"Top {top_k} caractéristiques audio (Random Forest)", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MODÈLE 1 : RANDOM FOREST & SVM SUR CARACTÉRISTIQUES MFCC")
    print("=" * 72)

    split_df, audit_info = get_or_create_splits()
    print(
        f"[Dataset] {audit_info['total_files']} fichiers bruts -> "
        f"{audit_info['exact_duplicates_removed']} doublons exacts retirés -> "
        f"{audit_info['unique_files']} fichiers uniques ({audit_info['num_classes']} classes)."
    )
    print(f"[Classes] {', '.join(audit_info['classes'])}")

    data = build_feature_matrices(split_df)
    feature_names = get_feature_names(n_mfcc=40, include_spectral=True)
    print(f"[Features] {data['X_train_raw'].shape[1]} caractéristiques extraites par extrait.")

    le = LabelEncoder()
    le.fit(audit_info["classes"])
    class_names = le.classes_.tolist()

    y_train_raw = le.transform(data["y_train_raw"])
    y_train_aug = le.transform(data["y_train_aug"])
    y_test = le.transform(data["y_test"])

    rf_estimator = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    rf_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"],
        "class_weight": [None, "balanced"],
    }

    svm_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]
    )
    svm_grid = {
        "svm__C": [1.0, 3.0, 10.0, 30.0],
        "svm__gamma": ["scale", 0.005, 0.01],
        "svm__class_weight": [None, "balanced"],
    }

    print("\n[Entraînement & Validation Croisée 5-fold (StratifiedGroupKFold)]")
    experiments = [
        train_and_evaluate(
            name="Random Forest (brut)",
            estimator=rf_estimator,
            param_grid=rf_grid,
            X_train=data["X_train_raw"],
            y_train=y_train_raw,
            groups=data["groups_raw"],
            X_test=data["X_test"],
            y_test=y_test,
            class_names=class_names,
        ),
        train_and_evaluate(
            name="Random Forest (+Aug)",
            estimator=rf_estimator,
            param_grid=rf_grid,
            X_train=data["X_train_aug"],
            y_train=y_train_aug,
            groups=data["groups_aug"],
            X_test=data["X_test"],
            y_test=y_test,
            class_names=class_names,
        ),
        train_and_evaluate(
            name="SVM RBF (brut)",
            estimator=svm_pipeline,
            param_grid=svm_grid,
            X_train=data["X_train_raw"],
            y_train=y_train_raw,
            groups=data["groups_raw"],
            X_test=data["X_test"],
            y_test=y_test,
            class_names=class_names,
        ),
        train_and_evaluate(
            name="SVM RBF (+Aug)",
            estimator=svm_pipeline,
            param_grid=svm_grid,
            X_train=data["X_train_aug"],
            y_train=y_train_aug,
            groups=data["groups_aug"],
            X_test=data["X_test"],
            y_test=y_test,
            class_names=class_names,
        ),
    ]

    # Sélection du meilleur RF et du meilleur SVM selon le score CV F1-macro
    best_rf = max(experiments[:2], key=lambda r: r["cv_f1_macro"])
    best_svm = max(experiments[2:], key=lambda r: r["cv_f1_macro"])

    print(f"\n[Meilleur Random Forest : {best_rf['name']}]")
    print(best_rf["classification_report_str"])
    print(f"[Meilleur SVM : {best_svm['name']}]")
    print(best_svm["classification_report_str"])

    # Sauvegarde des rapports texte
    (RESULTS_DIR / "classification_report_rf.txt").write_text(
        f"{best_rf['name']}\nBest params: {best_rf['best_params']}\n\n"
        + best_rf["classification_report_str"],
        encoding="utf-8",
    )
    (RESULTS_DIR / "classification_report_svm.txt").write_text(
        f"{best_svm['name']}\nBest params: {best_svm['best_params']}\n\n"
        + best_svm["classification_report_str"],
        encoding="utf-8",
    )

    # Sauvegarde des visualisations
    plot_confusion_matrix(
        best_rf["confusion_matrix"],
        class_names,
        title=f"Matrice de confusion — {best_rf['name']} (Acc={best_rf['test_accuracy']:.1%})",
        out_path=RESULTS_DIR / "confusion_matrix_rf.png",
    )
    plot_confusion_matrix(
        best_svm["confusion_matrix"],
        class_names,
        title=f"Matrice de confusion — {best_svm['name']} (Acc={best_svm['test_accuracy']:.1%})",
        out_path=RESULTS_DIR / "confusion_matrix_svm.png",
    )
    plot_comparison(experiments, RESULTS_DIR / "model1_comparison.png")
    plot_feature_importance(
        best_rf["best_model"],
        feature_names,
        RESULTS_DIR / "feature_importance_rf.png",
        top_k=15,
    )

    # Sauvegarde des modèles entraînés + LabelEncoder
    joblib.dump({"model": best_rf["best_model"], "label_encoder": le}, RESULTS_DIR / "best_rf.joblib")
    joblib.dump({"model": best_svm["best_model"], "label_encoder": le}, RESULTS_DIR / "best_svm.joblib")

    # Sauvegarde structurée des métriques JSON
    summary = {
        "audit": audit_info,
        "split_sizes": {
            "train_unique": int(len(y_train_raw)),
            "train_augmented": int(len(y_train_aug)),
            "test_unique": int(len(y_test)),
        },
        "num_features": int(data["X_train_raw"].shape[1]),
        "experiments": [
            {
                "name": r["name"],
                "best_params": r["best_params"],
                "cv_f1_macro": round(r["cv_f1_macro"], 4),
                "test_accuracy": round(r["test_accuracy"], 4),
                "test_f1_macro": round(r["test_f1_macro"], 4),
                "test_f1_weighted": round(r["test_f1_weighted"], 4),
                "train_time_sec": r["train_time_sec"],
                "top_confusions": r["top_confusions"],
            }
            for r in experiments
        ],
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Terminé] Résultats sauvegardés dans : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
