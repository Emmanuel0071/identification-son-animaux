"""Prétraitement audio : chargement, suppression des silences et data augmentation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(__file__).resolve().parent.parent / ".numba_cache"),
)

import librosa
import numpy as np

DEFAULT_SR = 22050


def load_and_trim_audio(
    filepath: str | Path,
    sr: int = DEFAULT_SR,
    top_db: float = 25.0,
    min_duration_sec: float = 0.15,
    max_duration_sec: Optional[float] = 15.0,
) -> tuple[np.ndarray, int]:
    """Charge un fichier audio en mono, supprime les silences et normalise son amplitude.

    - Rééchantillonne à `sr` Hz (22 050 Hz par défaut pour préserver les hautes fréquences).
    - Applique `librosa.effects.trim` pour retirer les longs silences en début/fin.
    - Si le découpage rend l'extrait trop court (< min_duration_sec), conserve le signal brut.
    - Limite les extraits exceptionnellement longs à `max_duration_sec` secondes autour du pic d'énergie.
    - Normalise l'amplitude crête dans [-1, 1].
    """
    y, loaded_sr = librosa.load(str(filepath), sr=sr, mono=True)

    if y.size == 0:
        return np.zeros(int(sr * min_duration_sec), dtype=np.float32), loaded_sr

    # Suppression des silences de début et de fin
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trimmed) >= int(loaded_sr * min_duration_sec):
        y = y_trimmed

    # Si un extrait est très long (ex. > 15s), on conserve la fenêtre la plus énergique
    if max_duration_sec is not None:
        max_samples = int(loaded_sr * max_duration_sec)
        if len(y) > max_samples:
            hop = loaded_sr // 2
            rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
            peak_frame = int(np.argmax(rms))
            center = peak_frame * hop
            start = max(0, min(center - max_samples // 2, len(y) - max_samples))
            y = y[start : start + max_samples]

    # Normalisation de l'amplitude (crête)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = y / peak

    return y.astype(np.float32), loaded_sr


def _generate_colored_noise(length: int, rng: np.random.Generator, beta: float = 1.0) -> np.ndarray:
    """Génère un bruit coloré (beta=0: blanc, beta=1: rose, beta=2: brun/vent)."""
    white = rng.standard_normal(length)
    if beta == 0.0:
        noise = white
    else:
        freqs = np.fft.rfftfreq(length)
        spectrum = np.fft.rfft(white)
        scale = np.ones_like(freqs)
        scale[1:] = freqs[1:] ** (-beta / 2.0)
        noise = np.fft.irfft(spectrum * scale, n=length)
    std = float(np.std(noise))
    return (noise / (std + 1e-8)).astype(np.float32)


def add_ambient_noise(
    y: np.ndarray,
    rng: np.random.Generator,
    snr_db_range: tuple[float, float] = (10.0, 25.0),
) -> np.ndarray:
    """Ajoute un bruit ambiant aléatoire (blanc, rose ou type vent/pluie) à un SNR donné.

    Permet d'éviter le Data Leakage lié au bruit de fond de l'environnement d'enregistrement.
    """
    beta = float(rng.choice([0.0, 1.0, 1.5]))  # blanc, rose ou vent/pluie
    noise = _generate_colored_noise(len(y), rng, beta=beta)

    signal_rms = float(np.sqrt(np.mean(y**2)) + 1e-8)
    snr_db = float(rng.uniform(*snr_db_range))
    target_noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))

    augmented = y + noise * target_noise_rms
    peak = float(np.max(np.abs(augmented)))
    if peak > 1e-8:
        augmented = augmented / peak
    return augmented.astype(np.float32)


def augment_audio(
    y: np.ndarray,
    sr: int = DEFAULT_SR,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Génère une variante augmentée d'un signal audio pour l'entraînement uniquement.

    Combine :
    - ajout de bruit ambiant (blanc / rose / vent) pour la robustesse environnementale,
    - légère variation de hauteur (pitch shift) ou de vitesse (time stretch).
    """
    if rng is None:
        rng = np.random.default_rng()

    y_aug = y.copy()

    # 1. Perturbation acoustique légère (pitch shift ou time stretch)
    choice = float(rng.random())
    if choice < 0.45 and len(y_aug) >= 2048:
        n_steps = float(rng.uniform(-1.5, 1.5))
        y_aug = librosa.effects.pitch_shift(y=y_aug, sr=sr, n_steps=n_steps)
    elif choice < 0.80 and len(y_aug) >= 2048:
        rate = float(rng.uniform(0.90, 1.10))
        y_aug = librosa.effects.time_stretch(y=y_aug, rate=rate)

    # 2. Ajout systématique d'un bruit ambiant contrôlé (anti-leakage d'arrière-plan)
    y_aug = add_ambient_noise(y_aug, rng=rng, snr_db_range=(10.0, 25.0))
    return y_aug.astype(np.float32)
