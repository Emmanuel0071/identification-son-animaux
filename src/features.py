"""Extraction de caractéristiques audio (MFCC, dérivées et descripteurs spectraux)."""

from __future__ import annotations

import librosa
import numpy as np

from src.audio_preprocessing import DEFAULT_SR


def _safe_delta(features: np.ndarray, order: int = 1) -> np.ndarray:
    """Calcule les dérivées temporelles (delta / delta-delta) même sur des clips très courts."""
    n_frames = features.shape[1]
    if n_frames < 3:
        return np.zeros_like(features)
    width = min(9, n_frames)
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return np.zeros_like(features)
    return librosa.feature.delta(features, width=width, order=order)


def _aggregate_stats(matrix: np.ndarray) -> np.ndarray:
    """Agrège une matrice (n_features, n_frames) en vecteur [mean, std]."""
    mean = np.mean(matrix, axis=1)
    std = np.std(matrix, axis=1)
    return np.concatenate([mean, std])


def extract_mfcc_features(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    n_mfcc: int = 40,
    n_fft: int = 1024,
    hop_length: int = 256,
    include_spectral: bool = True,
) -> np.ndarray:
    """Extrait un vecteur fixe de caractéristiques basé sur les MFCC.

    Par défaut (sr=22050 Hz, fmax=11025 Hz) :
    - 40 MFCC (mean + std)                  -> 80 features
    - 40 Delta MFCC (mean + std)            -> 80 features
    - 40 Delta-Delta MFCC (mean + std)      -> 80 features
    - Optionnel (`include_spectral=True`) :
      Centroïde, bande passante, rolloff, ZCR, RMS et contraste spectral (7 bandes)
      en mean + std                         -> 24 features
    Total : 240 features (MFCC seuls) ou 264 features (MFCC + descripteurs spectraux).
    """
    # Garantit au moins une fenêtre FFT complète
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)), mode="constant")

    fmax = sr / 2.0
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
    )
    delta1 = _safe_delta(mfcc, order=1)
    delta2 = _safe_delta(mfcc, order=2)

    feature_blocks = [
        _aggregate_stats(mfcc),
        _aggregate_stats(delta1),
        _aggregate_stats(delta2),
    ]

    if include_spectral:
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
        zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
        rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
        contrast = librosa.feature.spectral_contrast(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, fmin=100.0
        )

        for desc in (centroid, bandwidth, rolloff, zcr, rms, contrast):
            feature_blocks.append(_aggregate_stats(desc))

    vec = np.concatenate(feature_blocks).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def get_feature_names(n_mfcc: int = 40, include_spectral: bool = True) -> list[str]:
    """Renvoie le nom lisible de chaque feature produite par `extract_mfcc_features`."""
    names: list[str] = []
    for prefix in ("mfcc", "delta_mfcc", "delta2_mfcc"):
        for stat in ("mean", "std"):
            for i in range(1, n_mfcc + 1):
                names.append(f"{prefix}_{i}_{stat}")

    if include_spectral:
        for desc in ("spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "zcr", "rms"):
            names.extend([f"{desc}_mean", f"{desc}_std"])
        for stat in ("mean", "std"):
            for band in range(1, 8):
                names.append(f"spectral_contrast_b{band}_{stat}")
    return names
