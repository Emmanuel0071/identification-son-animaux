"""Modèle 4 : Classification de sons d'animaux par Transfer Learning avec PANNs (CNN14)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import get_or_create_splits, resolve_audio_path

RESULTS_DIR = PROJECT_ROOT / "results" / "model4_panns"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "Cnn14_mAP=0.431.pth"
CNN14_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"

# Paramètres acoustiques officiels de PANNs (CNN14 pré-entraîné sur AudioSet)
SAMPLE_RATE = 32000  # Fréquence native de CNN14 (Nyquist = 16 000 Hz)
DURATION = 5.0       # Durée fixe (secondes) après trim/padding
WINDOW_SIZE = 1024
HOP_SIZE = 320
MEL_BINS = 64
F_MIN = 50.0
F_MAX = 14000.0
EMBEDDING_DIM = 2048
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    """Applique des augmentations audio (décalage temporel, gain, bruit blanc/coloré)."""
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


def ensure_cnn14_checkpoint(checkpoint_path: Path = CHECKPOINT_PATH) -> Path:
    """Télécharge automatiquement les poids pré-entraînés PANNs CNN14 si absents."""
    if checkpoint_path.exists() and checkpoint_path.stat().st_size > 100_000_000:
        return checkpoint_path

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(".pth.tmp")
    print(f"[PANNs] Téléchargement des poids pré-entraînés CNN14 (~327 Mo)...")
    print(f"  Source      : {CNN14_URL}")
    print(f"  Destination : {checkpoint_path}")

    try:
        with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc="Téléchargement CNN14") as pbar:
            def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
                if total_size > 0 and pbar.total != total_size:
                    pbar.total = total_size
                pbar.update(block_size)

            urllib.request.urlretrieve(CNN14_URL, tmp_path, reporthook=_reporthook)
        tmp_path.replace(checkpoint_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            "Impossible de télécharger le checkpoint PANNs CNN14 automatiquement.\n"
            f"Téléchargez-le manuellement depuis :\n  {CNN14_URL}\n"
            f"et placez-le ici :\n  {checkpoint_path}"
        ) from exc

    return checkpoint_path


class PANNsConvBlock(nn.Module):
    """Bloc convolutif officiel de PANNs CNN14 (2x Conv2d + BatchNorm + ReLU + AvgPool)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_size != (1, 1):
            x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


def build_slaney_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = WINDOW_SIZE,
    n_mels: int = MEL_BINS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> torch.Tensor:
    """Construit le banc de filtres Mel Slaney (identique à librosa.filters.mel(...).T)."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        hz = np.asarray(hz, dtype=np.float64)
        mel = hz / f_sp
        log_mask = hz >= min_log_hz
        mel = np.where(log_mask, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, mel)
        return mel

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        mel = np.asarray(mel, dtype=np.float64)
        hz = f_sp * mel
        log_mask = mel >= min_log_mel
        hz = np.where(log_mask, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)
        return hz

    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Normalisation Slaney (aire constante par filtre)
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return torch.from_numpy(weights.T.astype(np.float32))


class Cnn14Backbone(nn.Module):
    """Implémentation PyTorch pure du backbone PANNs CNN14 (sans dépendance torchlibrosa/wget).

    Produit des embeddings audio de dimension 2048 compatibles avec les poids officiels
    `Cnn14_mAP=0.431.pth` entraînés sur AudioSet (32 kHz, 64 bandes Mel).
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        window_size: int = WINDOW_SIZE,
        hop_size: int = HOP_SIZE,
        mel_bins: int = MEL_BINS,
        fmin: float = F_MIN,
        fmax: float = F_MAX,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.hop_size = hop_size

        self.register_buffer("stft_window", torch.hann_window(window_size, periodic=True))
        mel_basis = build_slaney_mel_filterbank(
            sr=sample_rate,
            n_fft=window_size,
            n_mels=mel_bins,
            f_min=fmin,
            f_max=fmax,
        )
        self.register_buffer("mel_filterbank", mel_basis)

        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = PANNsConvBlock(1, 64)
        self.conv_block2 = PANNsConvBlock(64, 128)
        self.conv_block3 = PANNsConvBlock(128, 256)
        self.conv_block4 = PANNsConvBlock(256, 512)
        self.conv_block5 = PANNsConvBlock(512, 1024)
        self.conv_block6 = PANNsConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, EMBEDDING_DIM, bias=True)

    def load_pretrained(self, checkpoint_path: Path) -> None:
        """Charge les poids officiels AudioSet dans le backbone et vérifie l'intégrité."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        # Récupère exactement le banc de filtres Mel du checkpoint si présent
        ckpt_mel = state_dict.get("logmel_extractor.melW")
        if ckpt_mel is not None and tuple(ckpt_mel.shape) == tuple(self.mel_filterbank.shape):
            self.mel_filterbank.copy_(ckpt_mel)

        expected_prefixes = (
            "bn0.",
            "conv_block1.",
            "conv_block2.",
            "conv_block3.",
            "conv_block4.",
            "conv_block5.",
            "conv_block6.",
            "fc1.",
        )
        filtered_state = {
            k: v for k, v in state_dict.items() if k.startswith(expected_prefixes)
        }
        missing, _ = self.load_state_dict(filtered_state, strict=False)
        missing_trainable = [k for k in missing if k not in {"stft_window", "mel_filterbank"}]
        if missing_trainable:
            raise RuntimeError(
                f"Clés manquantes lors du chargement de CNN14 : {missing_trainable[:10]}"
            )

    def _compute_log_mel(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convertit un batch de formes d'onde (B, T) en spectrogrammes Log-Mel (B, 1, Frames, 64)."""
        stft = torch.stft(
            waveform,
            n_fft=self.window_size,
            hop_length=self.hop_size,
            win_length=self.window_size,
            window=self.stft_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        # stft: (B, F, Frames) -> power: (B, 1, Frames, F)
        power = stft.abs().pow(2).transpose(1, 2).unsqueeze(1)
        mel = torch.matmul(power, self.mel_filterbank)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        return log_mel

    @staticmethod
    def _spec_augment(x: torch.Tensor, freq_mask: int = 8, time_mask: int = 32) -> torch.Tensor:
        """Masquage SpecAugment léger sur le spectrogramme lors du fine-tuning."""
        _, _, n_frames, n_mels = x.shape
        x = x.clone()
        if random.random() < 0.5 and n_mels > freq_mask:
            f = random.randint(1, freq_mask)
            f0 = random.randint(0, n_mels - f)
            x[:, :, :, f0 : f0 + f] = 0.0
        if random.random() < 0.5 and n_frames > time_mask:
            t = random.randint(1, time_mask)
            t0 = random.randint(0, n_frames - t)
            x[:, :, t0 : t0 + t, :] = 0.0
        return x

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self._compute_log_mel(waveform)  # (B, 1, Frames, 64)

        x = x.transpose(1, 3)  # (B, 64, Frames, 1)
        x = self.bn0(x)
        x = x.transpose(1, 3)  # (B, 1, Frames, 64)

        if self.training:
            x = self._spec_augment(x)

        x = self.conv_block1(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2))
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1))
        x = F.dropout(x, p=0.2, training=self.training)

        # Pooling global temps-fréquence identique à PANNs
        x = torch.mean(x, dim=3)       # moyenne sur l'axe fréquentiel -> (B, 2048, T')
        x1, _ = torch.max(x, dim=2)    # max temporel
        x2 = torch.mean(x, dim=2)      # moyenne temporelle
        x = x1 + x2

        x = F.dropout(x, p=0.5, training=self.training)
        embedding = F.relu_(self.fc1(x))  # (B, 2048)
        return embedding


class EmbeddingClassifier(nn.Module):
    """Tête de classification MLP entraînée sur les embeddings 2048-D de PANNs."""

    def __init__(self, num_classes: int, hidden_dim: int = 256, dropout: float = 0.35) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(EMBEDDING_DIM),
            nn.Dropout(dropout),
            nn.Linear(EMBEDDING_DIM, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)


class PANNsEndToEnd(nn.Module):
    """Modèle complet (Cnn14Backbone + tête de classification) pour le mode fine-tuning."""

    def __init__(self, backbone: Cnn14Backbone, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = EmbeddingClassifier(num_classes=num_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        emb = self.backbone(waveform)
        return self.classifier(emb)


class AnimalWaveformDataset(Dataset):
    """Dataset PyTorch préchargeant les formes d'onde nettoyées à 32 kHz pour PANNs."""

    def __init__(
        self,
        file_paths: list[Path],
        labels: list[int],
        duration: float = DURATION,
        augment: bool = False,
    ) -> None:
        self.labels = labels
        self.augment = augment
        self.target_len = int(SAMPLE_RATE * duration)

        self.waveforms: list[np.ndarray] = []
        for path in tqdm(file_paths, desc="Chargement audio (32 kHz)", leave=False):
            wav = load_wav_mono(path, SAMPLE_RATE)
            wav = trim_silence(wav)
            peak = np.max(np.abs(wav))
            if peak > 0:
                wav = wav / peak
            self.waveforms.append(wav)

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        wav = fix_length(self.waveforms[idx], self.target_len, random_crop=self.augment)
        if self.augment:
            wav = augment_waveform(wav)
        return torch.from_numpy(wav.copy()), self.labels[idx]


@torch.no_grad()
def extract_embeddings(
    backbone: Cnn14Backbone,
    waveforms: list[np.ndarray],
    labels: list[int],
    target_len: int,
    device: torch.device,
    batch_size: int = 16,
    n_augmentations: int = 0,
    desc: str = "Extraction embeddings PANNs",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrait les embeddings 2048-D via CNN14 gelé (avec augmentations optionnelles sur le train)."""
    backbone.eval()

    all_clips: list[np.ndarray] = []
    all_labels: list[int] = []
    for wav, lbl in zip(waveforms, labels):
        base_wav = fix_length(wav, target_len, random_crop=False)
        all_clips.append(base_wav)
        all_labels.append(lbl)

        for _ in range(n_augmentations):
            aug_wav = fix_length(wav, target_len, random_crop=True)
            aug_wav = augment_waveform(aug_wav)
            all_clips.append(aug_wav)
            all_labels.append(lbl)

    embeddings_chunks: list[torch.Tensor] = []
    for start in tqdm(range(0, len(all_clips), batch_size), desc=desc, leave=False):
        batch_np = np.stack(all_clips[start : start + batch_size]).astype(np.float32)
        batch_tensor = torch.from_numpy(batch_np).to(device)
        emb = backbone(batch_tensor).cpu()
        embeddings_chunks.append(emb)

    return torch.cat(embeddings_chunks, dim=0), torch.tensor(all_labels, dtype=torch.long)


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
    mode: str,
) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title(f"Loss — PANNs CNN14 ({mode})")
    axes[0].set_xlabel("Époque")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Validation")
    axes[1].set_title(f"Accuracy — PANNs CNN14 ({mode})")
    axes[1].set_xlabel("Époque")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / "training_curves_panns.png", dpi=150)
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
    ax.set_title(f"Matrice de confusion — PANNs CNN14 ({mode})")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_panns.png", dpi=150)
    plt.close(fig)
    return cm


def train_and_evaluate(args: argparse.Namespace) -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print(f"MODÈLE 4 : TRANSFER LEARNING PANNs (CNN14) — mode={args.mode}")
    print("=" * 72)
    print(f"Device utilisé : {device}")

    checkpoint_path = ensure_cnn14_checkpoint(args.checkpoint_path)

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

    backbone = Cnn14Backbone().to(device)
    backbone.load_pretrained(checkpoint_path)
    print(f"[PANNs] Poids pré-entraînés chargés depuis : {checkpoint_path.name}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.out_dir / "best_panns.pt"
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.perf_counter()

    if args.mode == "frozen":
        # Mode Feature Extraction : on extrait une seule fois les embeddings 2048-D
        train_raw_ds = AnimalWaveformDataset(x_train, y_train, duration=args.duration, augment=False)
        val_raw_ds = AnimalWaveformDataset(x_val, y_val, duration=args.duration, augment=False)
        test_raw_ds = AnimalWaveformDataset(x_test, y_test, duration=args.duration, augment=False)

        target_len = int(SAMPLE_RATE * args.duration)
        print(
            f"[Embeddings] Extraction PANNs CNN14 (train +{args.n_augmentations}x aug, val, test)..."
        )
        emb_train, lbl_train = extract_embeddings(
            backbone,
            train_raw_ds.waveforms,
            y_train,
            target_len=target_len,
            device=device,
            batch_size=args.extract_batch_size,
            n_augmentations=args.n_augmentations,
            desc="Embeddings Train",
        )
        emb_val, lbl_val = extract_embeddings(
            backbone,
            val_raw_ds.waveforms,
            y_val,
            target_len=target_len,
            device=device,
            batch_size=args.extract_batch_size,
            n_augmentations=0,
            desc="Embeddings Val",
        )
        emb_test, lbl_test = extract_embeddings(
            backbone,
            test_raw_ds.waveforms,
            y_test,
            target_len=target_len,
            device=device,
            batch_size=args.extract_batch_size,
            n_augmentations=0,
            desc="Embeddings Test",
        )
        print(
            f"[Embeddings] Formes -> Train: {tuple(emb_train.shape)}, "
            f"Val: {tuple(emb_val.shape)}, Test: {tuple(emb_test.shape)}"
        )

        train_ds: Dataset = TensorDataset(emb_train, lbl_train)
        val_ds: Dataset = TensorDataset(emb_val, lbl_val)
        test_ds: Dataset = TensorDataset(emb_test, lbl_test)

        model: nn.Module = EmbeddingClassifier(num_classes=len(class_names)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    else:
        # Mode Fine-tuning : on dégèle conv_block6 + fc1 avec un LR plus faible
        train_ds = AnimalWaveformDataset(x_train, y_train, duration=args.duration, augment=True)
        val_ds = AnimalWaveformDataset(x_val, y_val, duration=args.duration, augment=False)
        test_ds = AnimalWaveformDataset(x_test, y_test, duration=args.duration, augment=False)

        for param in backbone.parameters():
            param.requires_grad = False
        for module in (backbone.conv_block6, backbone.fc1):
            for param in module.parameters():
                param.requires_grad = True

        model = PANNsEndToEnd(backbone=backbone, num_classes=len(class_names)).to(device)
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": args.lr * 0.1},
                {"params": model.classifier.parameters(), "lr": args.lr},
            ],
            weight_decay=1e-3,
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    best_val_acc = -1.0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        # En fine-tuning, on garde les BatchNorm gelées en mode eval pour préserver les stats AudioSet
        if args.mode == "finetune":
            backbone.bn0.eval()
            for blk in (
                backbone.conv_block1,
                backbone.conv_block2,
                backbone.conv_block3,
                backbone.conv_block4,
                backbone.conv_block5,
            ):
                blk.eval()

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
                    "mode": args.mode,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "sample_rate": SAMPLE_RATE,
                    "duration_sec": args.duration,
                    "checkpoint_used": checkpoint_path.name,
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
    print("\n--- Résultats sur le jeu de test (PANNs CNN14) ---")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"F1-score macro: {macro_f1:.4f}")
    print(f"F1-score pond.: {weighted_f1:.4f}\n")
    print(report)

    (args.out_dir / "classification_report_panns.txt").write_text(report, encoding="utf-8")
    cm = save_plots(history, y_true, y_pred, class_names, args.out_dir, mode=args.mode)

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
            "train_embeddings": len(train_ds) if args.mode == "frozen" else len(x_train),
            "val": len(x_val),
            "test_unique": len(x_test),
        },
        "hyperparameters": {
            "backbone": "PANNs CNN14 (AudioSet, mAP=0.431)",
            "mode": args.mode,
            "sample_rate": SAMPLE_RATE,
            "duration_sec": args.duration,
            "window_size": WINDOW_SIZE,
            "hop_size": HOP_SIZE,
            "mel_bins": MEL_BINS,
            "f_min": F_MIN,
            "f_max": F_MAX,
            "embedding_dim": EMBEDDING_DIM,
            "n_augmentations": args.n_augmentations if args.mode == "frozen" else "on-the-fly",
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
        description="Modèle 4 : Transfer Learning PANNs (CNN14) pour la classification de sons d'animaux"
    )
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument(
        "--mode",
        choices=["frozen", "finetune"],
        default="frozen",
        help="frozen: extraction d'embeddings 2048-D + MLP (rapide sur CPU) ; finetune: dégel conv_block6+fc1.",
    )
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--n-augmentations", type=int, default=2)
    parser.add_argument("--extract-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
