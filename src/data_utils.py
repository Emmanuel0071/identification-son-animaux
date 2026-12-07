"""Chargement, audit, déduplication et découpage stratifié du dataset audio."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data_set" / "Animal-Soundprepros"
DEFAULT_SPLIT_PATH = PROJECT_ROOT / "results" / "dataset_split.csv"

# Le dossier 'Aslan' correspond au lion en turc (fichiers Lion_1.wav .. Lion_50.wav)
DISPLAY_NAME_MAP = {
    "Aslan": "Lion",
}


def compute_sha256(filepath: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier audio pour détecter les doublons exacts."""
    hasher = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Parcourt le dossier du dataset et renvoie un DataFrame complet avec détection des doublons."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dossier dataset introuvable : {data_dir}")

    records = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        folder_label = class_dir.name
        display_label = DISPLAY_NAME_MAP.get(folder_label, folder_label)
        for audio_file in sorted(class_dir.glob("*.wav")):
            rel_path = audio_file.relative_to(PROJECT_ROOT).as_posix()
            records.append(
                {
                    "filename": audio_file.name,
                    "rel_path": rel_path,
                    "folder_label": folder_label,
                    "label": display_label,
                    "sha256": compute_sha256(audio_file),
                }
            )

    df = pd.DataFrame(records)
    df["is_duplicate"] = df.duplicated(subset=["sha256"], keep="first")
    return df


def get_or_create_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    split_path: Path = DEFAULT_SPLIT_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    force_recreate: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Crée (ou recharge) un split train/test stratifié et dédupliqué commun à tous les modèles.

    La déduplication avant le split garantit l'absence de fuite de données (Data Leakage)
    entre l'ensemble d'entraînement et l'ensemble de test.
    """
    full_df = scan_dataset(data_dir)
    n_total = len(full_df)
    n_duplicates = int(full_df["is_duplicate"].sum())
    n_unique = n_total - n_duplicates

    audit_info = {
        "total_files": n_total,
        "exact_duplicates_removed": n_duplicates,
        "unique_files": n_unique,
        "num_classes": int(full_df["label"].nunique()),
        "classes": sorted(full_df["label"].unique().tolist()),
    }

    if split_path.exists() and not force_recreate:
        split_df = pd.read_csv(split_path)
        return split_df, audit_info

    unique_df = full_df[~full_df["is_duplicate"]].copy().reset_index(drop=True)
    unique_df["file_id"] = unique_df.index

    train_idx, test_idx = train_test_split(
        unique_df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=unique_df["label"],
    )

    unique_df["split"] = "train"
    unique_df.loc[test_idx, "split"] = "test"

    split_path.parent.mkdir(parents=True, exist_ok=True)
    unique_df.to_csv(split_path, index=False)
    return unique_df, audit_info


def resolve_audio_path(rel_path: str) -> Path:
    """Reconstruit le chemin absolu d'un fichier audio à partir de son chemin relatif."""
    return PROJECT_ROOT / rel_path
