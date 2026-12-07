"""Modèle 2 : Classification de sons d'animaux par CNN 2D sur spectrogrammes Mel."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import resample
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import get_or_create_splits, resolve_audio_path

RESULTS_DIR = PROJECT_ROOT / "results" / "model2_cnn"
SAMPLE_RATE = 32000  # Nyquist = 16 000 Hz, adapté aux hautes fréquences animales
DURATION = 3.0       # Durée fixe en secondes après trim/padding
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 20.0
F_MAX = 16000.0
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_wav_mono(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Charge un fichier .wav, le convertit en mono float32 [-1, 1] et le rééchantillonne."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, audio = wavfile.read(str(path))

    if audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128.0) / 128.0
    elif audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float32) / 2147483648.0
    else:
        audio = audio.astype(np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sr != target_sr and len(audio) > 0:
        target_len = max(1, int(round(len(audio) * target_sr / sr)))
        audio = resample(audio, target_len).astype(np.float32)

    return audio


def trim_silence(
    audio: np.ndarray,
    top_db: float = 25.0,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Supprime les silences en début et fin de signal par seuillage d'énergie RMS."""
    if len(audio) < frame_length:
        return audio

    if 1 + (len(audio) - frame_length) // hop_length <= 0:
        return audio

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms / (np.max(rms) + 1e-12) + 1e-12)

    active = np.where(rms_db > -top_db)[0]
    if len(active) == 0:
        return audio

    start = max(0, active[0] * hop_length)
    end = min(len(audio), active[-1] * hop_length + frame_length)
    trimmed = audio[start:end]
    return trimmed if len(trimmed) >= hop_length else audio


def fix_length(audio: np.ndarray, target_len: int, random_crop: bool) -> np.ndarray:
    """Ajuste le signal à une longueur fixe par découpage ou padding."""
    n = len(audio)
    if n == target_len:
        return audio
    if n > target_len:
        start = np.random.randint(0, n - target_len + 1) if random_crop else (n - target_len) // 2
        return audio[start : start + target_len]

    pad_total = target_len - n
    pad_left = np.random.randint(0, pad_total + 1) if random_crop else pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(audio, (pad_left, pad_right), mode="constant")


def augment_waveform(audio: np.ndarray) -> np.ndarray:
    """Applique des augmentations audio (décalage, gain, bruit blanc/coloré)."""
    if random.random() < 0.5:
        shift = np.random.randint(-len(audio) // 8, len(audio) // 8 + 1)
        audio = np.roll(audio, shift)

    if random.random() < 0.5:
        gain = np.random.uniform(0.75, 1.25)
        audio = audio * gain

    if random.random() < 0.4:
        noise = np.random.randn(len(audio)).astype(np.float32)
        if random.random() < 0.5:
            kernel = np.ones(15, dtype=np.float32) / 15.0
            noise = np.convolve(noise, kernel, mode="same")
        sig_power = np.mean(audio ** 2) + 1e-9
        noise_power = np.mean(noise ** 2) + 1e-9
        snr_db = np.random.uniform(15.0, 30.0)
        scale = np.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
        audio = audio + scale * noise

    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio = audio / peak
    return audio.astype(np.float32)


def build_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> torch.Tensor:
    """Construit la matrice de banc de filtres Mel (échelle HTK)."""
    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    f_max = min(f_max, sr / 2.0)
    mel_points = np.linspace(hz_to_mel(np.array(f_min)), hz_to_mel(np.array(f_max)), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            fbank[m - 1, f_left:f_center] = (np.arange(f_left, f_center) - f_left) / (f_center - f_left)
        if f_right > f_center:
            fbank[m - 1, f_center:f_right] = (f_right - np.arange(f_center, f_right)) / (f_right - f_center)

    return torch.from_numpy(fbank)


class AnimalSoundDataset(Dataset):
    """Dataset PyTorch préchargeant les formes d'onde nettoyées et générant les spectrogrammes Mel."""

    def __init__(
        self,
        file_paths: list[Path],
        labels: list[int],
        mel_fb: torch.Tensor,
        augment: bool = False,
    ) -> None:
        self.labels = labels
        self.mel_fb = mel_fb
        self.augment = augment
        self.target_len = int(SAMPLE_RATE * DURATION)
        self.window = torch.hann_window(N_FFT)

        self.waveforms: list[np.ndarray] = []
        for path in tqdm(file_paths, desc="Chargement audio", leave=False):
            wav = load_wav_mono(path, SAMPLE_RATE)
            wav = trim_silence(wav)
            peak = np.max(np.abs(wav))
            if peak > 0:
                wav = wav / peak
            self.waveforms.append(wav)

    def __len__(self) -> int:
        return len(self.waveforms)

    def _compute_log_mel(self, wav: np.ndarray) -> torch.Tensor:
        tensor_wav = torch.from_numpy(wav)
        stft = torch.stft(
            tensor_wav,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window=self.window,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2)
        mel_spec = torch.matmul(self.mel_fb, power_spec)
        log_mel = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))

        mean = log_mel.mean()
        std = log_mel.std() + 1e-6
        log_mel = (log_mel - mean) / std

        if self.augment:
            log_mel = self._spec_augment(log_mel)

        return log_mel.unsqueeze(0)

    @staticmethod
    def _spec_augment(spec: torch.Tensor, freq_mask: int = 16, time_mask: int = 24) -> torch.Tensor:
        n_mels, n_frames = spec.shape
        if random.random() < 0.5 and n_mels > freq_mask:
            f = random.randint(1, freq_mask)
            f0 = random.randint(0, n_mels - f)
            spec[f0 : f0 + f, :] = 0.0
        if random.random() < 0.5 and n_frames > time_mask:
            t = random.randint(1, time_mask)
            t0 = random.randint(0, n_frames - t)
            spec[:, t0 : t0 + t] = 0.0
        return spec

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        wav = self.waveforms[idx]
        wav = fix_length(wav, self.target_len, random_crop=self.augment)
        if self.augment:
            wav = augment_waveform(wav)
        spec = self._compute_log_mel(wav)
        return spec, self.labels[idx]


class ConvBlock(nn.Module):
    """Bloc convolutif 2D : Conv -> BN -> ReLU -> MaxPool."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AnimalSoundCNN(nn.Module):
    """CNN 2D maison pour la classification de spectrogrammes Mel."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 16),
            ConvBlock(16, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    preds_all: list[int] = []
    targets_all: list[int] = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds_all.extend(logits.argmax(dim=1).cpu().tolist())
            targets_all.extend(y.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(targets_all, preds_all)
    return avg_loss, acc, targets_all, preds_all


def save_plots(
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
    plt.savefig(out_dir / "training_curves_cnn.png", dpi=150)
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
    ax.set_title("Matrice de confusion - CNN 2D")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_cnn.png", dpi=150)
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

    model = AnimalSoundCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.out_dir / "best_cnn.pt"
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
    print("\n--- Résultats sur le jeu de test ---")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"F1-score macro: {macro_f1:.4f}")
    print(f"F1-score pond.: {weighted_f1:.4f}\n")
    print(report)

    (args.out_dir / "classification_report_cnn.txt").write_text(report, encoding="utf-8")
    cm = save_plots(history, y_true, y_pred, class_names, args.out_dir)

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
    parser = argparse.ArgumentParser(description="Modèle 2 : CNN 2D pour la classification de sons d'animaux")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
