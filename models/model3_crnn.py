"""Modèle 3 : Classification de sons d'animaux par CRNN (CNN 2D + BiGRU) sur spectrogrammes Mel."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model2_cnn import (
    DURATION,
    F_MAX,
    F_MIN,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SEED,
    AnimalSoundDataset,
    build_mel_filterbank,
    evaluate,
    set_seed,
)
from src.data_utils import get_or_create_splits, resolve_audio_path

RESULTS_DIR = PROJECT_ROOT / "results" / "model3_crnn"


class CRNNConvBlock(nn.Module):
    """Bloc convolutif 2D avec pooling asymétrique possible pour préserver l'axe temporel."""

    def __init__(self, in_ch: int, out_ch: int, pool_size: tuple[int, int]) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnimalSoundCRNN(nn.Module):
    """CRNN (CNN 2D + BiGRU) pour modéliser les motifs spectraux et leur dynamique temporelle."""

    def __init__(self, num_classes: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            CRNNConvBlock(1, 16, pool_size=(2, 2)),
            CRNNConvBlock(16, 32, pool_size=(2, 2)),
            CRNNConvBlock(32, 64, pool_size=(2, 1)),
            CRNNConvBlock(64, 128, pool_size=(2, 1)),
        )
        self.gru = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, 1, F, T) -> (B, C, F', T')
        feat = self.cnn(x)
        # Agrégation sur l'axe fréquentiel -> séquence temporelle (B, T', C)
        seq = feat.mean(dim=2).permute(0, 2, 1)
        gru_out, _ = self.gru(seq)  # (B, T', 2 * hidden_size)

        # Pooling temporel combiné (moyenne + max)
        mean_pool = gru_out.mean(dim=1)
        max_pool = gru_out.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(pooled)


def save_crnn_plots(
    history: dict[str, list[float]],
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    out_dir: Path,
) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Époque")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Époque")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "training_curves_crnn.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title("Matrice de confusion - CRNN (CNN + BiGRU)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_crnn.png", dpi=150)
    plt.close(fig)
    return cm


def train_and_evaluate(args: argparse.Namespace) -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilisé : {device}")

    split_df, audit_info = get_or_create_splits()
    class_names: list[str] = audit_info["classes"]
    label_to_idx = {name: i for i, name in enumerate(class_names)}

    train_full_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    train_paths_all = [resolve_audio_path(p) for p in train_full_df["rel_path"]]
    train_labels_all = [label_to_idx[lbl] for lbl in train_full_df["label"]]

    x_train, x_val, y_train, y_val = train_test_split(
        train_paths_all,
        train_labels_all,
        test_size=0.15,
        stratify=train_labels_all,
        random_state=SEED,
    )
    x_test = [resolve_audio_path(p) for p in test_df["rel_path"]]
    y_test = [label_to_idx[lbl] for lbl in test_df["label"]]

    print(
        f"Dataset commun (dédupliqué) : {audit_info['unique_files']} fichiers, "
        f"{len(class_names)} classes"
    )
    print(f"Splits -> Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")

    mel_fb = build_mel_filterbank()
    train_ds = AnimalSoundDataset(x_train, y_train, mel_fb, augment=True)
    val_ds = AnimalSoundDataset(x_val, y_val, mel_fb, augment=False)
    test_ds = AnimalSoundDataset(x_test, y_test, mel_fb, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = AnimalSoundCRNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.out_dir / "best_crnn.pt"
    best_val_acc = -1.0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss = running_loss / len(train_ds)
        train_acc = correct / len(train_ds)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "sample_rate": SAMPLE_RATE,
                    "n_mels": N_MELS,
                    "f_max": F_MAX,
                    "rnn_type": "BiGRU",
                },
                best_model_path,
            )

        print(
            f"Époque {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}"
        )

    train_time_sec = round(time.perf_counter() - t0, 2)

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print("\n--- Résultats CRNN sur le jeu de test ---")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"F1-score macro: {macro_f1:.4f}")
    print(f"F1-score pond.: {weighted_f1:.4f}\n")
    print(report)

    (args.out_dir / "classification_report_crnn.txt").write_text(report, encoding="utf-8")
    cm = save_crnn_plots(history, y_true, y_pred, class_names, args.out_dir)

    top_confusions = []
    for i, true_cls in enumerate(class_names):
        for j, pred_cls in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                top_confusions.append(
                    {"true": true_cls, "predicted": pred_cls, "count": int(cm[i, j])}
                )
    top_confusions.sort(key=lambda d: d["count"], reverse=True)

    metrics = {
        "audit": audit_info,
        "architecture": "CRNN (CNN 2D + BiGRU 2 couches)",
        "split_sizes": {
            "train": len(x_train),
            "val": len(x_val),
            "test_unique": len(x_test),
        },
        "hyperparameters": {
            "sample_rate": SAMPLE_RATE,
            "duration_sec": DURATION,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "rnn_type": "BiGRU",
            "gru_hidden_size": 128,
            "gru_num_layers": 2,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
        },
        "best_val_accuracy": round(float(best_val_acc), 4),
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_f1_macro": round(float(macro_f1), 4),
        "test_f1_weighted": round(float(weighted_f1), 4),
        "train_time_sec": train_time_sec,
        "top_confusions": top_confusions[:10],
    }
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Résultats enregistrés dans : {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Modèle 3 : CRNN (CNN + BiGRU) pour la classification de sons d'animaux"
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
