"""Comparaison globale des performances et des coûts de calcul des modèles du projet.

Ce script regroupe automatiquement les métriques de tous les modèles disponibles :
  - Modèle 1 : Random Forest & SVM (MFCC)
  - Modèle 2 : CNN 2D Maison (Spectrogramme Mel)
  - Modèle 3 : CRNN (si results/model3_crnn/metrics.json est présent)
  - Modèle 4 : Transfer Learning PANNs (CNN14)

Il mesure sur les mêmes extraits du jeu de test :
  - Performances : Accuracy, F1-macro, F1-pondéré
  - Coûts de calcul : temps d'entraînement, temps d'inférence par audio (prétraitement + modèle),
    débit (audios/s), poids sur disque (Mo), nombre de paramètres, complexité (MFLOPs) et RAM (Mo).

Résultats générés dans `results/comparison/` :
  - comparison_table.csv
  - comparison_summary.md
  - comparison_metrics.json
  - performance_comparison.png
  - cost_vs_performance.png
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

# Assure le cache Numba local avant tout import librosa (évite les lenteurs sous Windows)
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT_ROOT / ".numba_cache"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn

from src.audio_preprocessing import DEFAULT_SR, load_and_trim_audio
from src.data_utils import DEFAULT_SPLIT_PATH, resolve_audio_path
from src.features import extract_mfcc_features

RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = RESULTS_DIR / "comparison"


def get_rss_mb() -> float:
    """Renvoie la mémoire RAM (RSS) utilisée par le processus Python en Mo."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def count_pytorch_flops(model: nn.Module, sample_input: torch.Tensor) -> float:
    """Estime le nombre de FLOPs (2 * MACs) d'un forward PyTorch via hooks (Conv2d, Linear, GRU, LSTM)."""
    total_macs = 0.0
    hooks = []

    def _conv2d_hook(module: nn.Conv2d, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal total_macs
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size
        in_c = module.in_channels // module.groups
        total_macs += float(batch * out_c * out_h * out_w * in_c * k_h * k_w)

    def _linear_hook(module: nn.Linear, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal total_macs
        n_vecs = out.numel() // module.out_features
        total_macs += float(n_vecs * module.in_features * module.out_features)

    def _rnn_hook(module: nn.Module, inp: tuple, _out: Any) -> None:
        nonlocal total_macs
        x = inp[0]
        if getattr(module, "batch_first", False):
            batch, seq_len, _ = x.shape
        else:
            seq_len, batch, _ = x.shape
        gates = 4 if isinstance(module, nn.LSTM) else 3
        dirs = 2 if module.bidirectional else 1
        in_sz = module.input_size
        hid_sz = module.hidden_size
        for layer in range(module.num_layers):
            layer_in = in_sz if layer == 0 else hid_sz * dirs
            total_macs += float(batch * seq_len * dirs * gates * (layer_in * hid_sz + hid_sz * hid_sz))

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_conv2d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(_linear_hook))
        elif isinstance(m, (nn.GRU, nn.LSTM)):
            hooks.append(m.register_forward_hook(_rnn_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(sample_input)
    if was_training:
        model.train()

    for h in hooks:
        h.remove()

    # 1 MAC (multiplication + addition) = 2 FLOPs ; renvoyé en MFLOPs par échantillon
    batch_size = max(1, int(sample_input.shape[0]))
    return (2.0 * total_macs) / batch_size / 1e6


def estimate_state_dict_size_mb(model: nn.Module) -> float:
    """Calcule la taille exacte (Mo) d'un state_dict PyTorch sérialisé."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024.0 * 1024.0)


def load_test_paths(n_samples: int) -> list[Path]:
    """Charge un sous-ensemble fixe et stratifié du jeu de test commun."""
    split_df = pd.read_csv(DEFAULT_SPLIT_PATH)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    if n_samples < len(test_df):
        test_df = test_df.sample(n=n_samples, random_state=42).reset_index(drop=True)
    return [resolve_audio_path(p) for p in test_df["rel_path"]]


def benchmark_model1_rf_svm(test_paths: list[Path]) -> list[dict[str, Any]]:
    """Récupère les performances et mesure les coûts de calcul de SVM et Random Forest."""
    m1_dir = RESULTS_DIR / "model1_rf_svm"
    metrics_path = m1_dir / "metrics.json"
    if not metrics_path.exists():
        print("[Info] Modèle 1 (RF/SVM) absent — ignoré.")
        return []

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    experiments = data["experiments"]
    best_rf = max(experiments[:2], key=lambda r: r["cv_f1_macro"])
    best_svm = max(experiments[2:], key=lambda r: r["cv_f1_macro"])

    # Warmup librosa (première exécution JIT)
    y_w, sr_w = load_and_trim_audio(test_paths[0], sr=DEFAULT_SR)
    _ = extract_mfcc_features(y_w, sr=sr_w, include_spectral=True)

    # Mesure du temps moyen de prétraitement MFCC (commun à SVM et RF)
    t_pre_list: list[float] = []
    feats_cached: list[np.ndarray] = []
    for path in test_paths:
        t0 = time.perf_counter()
        y_sig, sr = load_and_trim_audio(path, sr=DEFAULT_SR)
        feat = extract_mfcc_features(y_sig, sr=sr, include_spectral=True).reshape(1, -1)
        t_pre_list.append((time.perf_counter() - t0) * 1000.0)
        feats_cached.append(feat)
    avg_pre_ms = float(np.mean(t_pre_list))

    rows: list[dict[str, Any]] = []
    specs = [
        ("SVM RBF (MFCC)", best_svm, m1_dir / "best_svm.joblib", "svm"),
        ("Random Forest (MFCC)", best_rf, m1_dir / "best_rf.joblib", "rf"),
    ]

    for display_name, exp, model_file, kind in specs:
        if not model_file.exists():
            print(f"  [Attention] Fichier absent : {model_file.name} -> métriques chargées sans benchmark d'inférence.")
            rows.append(
                {
                    "model": display_name,
                    "family": "ML Classique (MFCC)",
                    "test_accuracy": exp["test_accuracy"],
                    "test_f1_macro": exp["test_f1_macro"],
                    "test_f1_weighted": exp["test_f1_weighted"],
                    "train_time_sec": exp["train_time_sec"],
                    "preprocess_ms": None,
                    "infer_ms": None,
                    "total_infer_ms": None,
                    "throughput_audios_per_sec": None,
                    "disk_size_mb": None,
                    "params_count": None,
                    "flops_mflops": None,
                    "ram_delta_mb": None,
                    "complexity_note": "Modèle .joblib non présent",
                }
            )
            continue

        gc.collect()
        ram_before = get_rss_mb()
        bundle = joblib.load(model_file)
        model = bundle["model"]

        # Warmup + benchmark prédiction
        _ = model.predict_proba(feats_cached[0])
        t_pred_list: list[float] = []
        for feat in feats_cached:
            t0 = time.perf_counter()
            _ = model.predict_proba(feat)
            t_pred_list.append((time.perf_counter() - t0) * 1000.0)

        ram_after = get_rss_mb()
        avg_pred_ms = float(np.mean(t_pred_list))
        total_ms = avg_pre_ms + avg_pred_ms
        size_mb = model_file.stat().st_size / (1024.0 * 1024.0)

        if kind == "svm":
            svm_est = model.named_steps["svm"]
            complexity_desc = f"{int(len(svm_est.support_))} vecteurs support"
        else:
            total_nodes = int(sum(est.tree_.node_count for est in model.estimators_))
            complexity_desc = f"{len(model.estimators_)} arbres ({total_nodes:,} nœuds)".replace(",", " ")

        rows.append(
            {
                "model": display_name,
                "variant": exp["name"],
                "family": "ML Classique",
                "test_accuracy": float(exp["test_accuracy"]),
                "test_f1_macro": float(exp["test_f1_macro"]),
                "test_f1_weighted": float(exp["test_f1_weighted"]),
                "train_time_sec": float(exp["train_time_sec"]),
                "preprocess_ms": round(avg_pre_ms, 2),
                "predict_ms": round(avg_pred_ms, 2),
                "inference_total_ms": round(total_ms, 2),
                "throughput_per_sec": round(1000.0 / total_ms, 2),
                "model_size_mb": round(size_mb, 3),
                "num_params": None,
                "trainable_params": None,
                "complexity_label": complexity_desc,
                "mflops": None,
                "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
            }
        )
        del bundle, model
        gc.collect()

    return rows


def benchmark_model2_cnn(test_paths: list[Path]) -> dict[str, Any] | None:
    """Récupère les performances et mesure les coûts de calcul du CNN 2D Maison."""
    m2_dir = RESULTS_DIR / "model2_cnn"
    metrics_path = m2_dir / "metrics.json"
    if not metrics_path.exists():
        print("[Info] Modèle 2 (CNN 2D) absent — ignoré.")
        return None

    from models import model2_cnn as m2

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    num_classes = int(data["audit"]["num_classes"])

    gc.collect()
    ram_before = get_rss_mb()

    model = m2.AnimalSoundCNN(num_classes=num_classes)
    ckpt_path = m2_dir / "best_cnn.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    else:
        size_mb = estimate_state_dict_size_mb(model)
    model.eval()

    mel_fb = m2.build_mel_filterbank()
    window = torch.hann_window(m2.N_FFT)
    target_len = int(m2.SAMPLE_RATE * m2.DURATION)

    def _preprocess(path: Path) -> torch.Tensor:
        wav = m2.load_wav_mono(path, m2.SAMPLE_RATE)
        wav = m2.trim_silence(wav)
        peak = np.max(np.abs(wav))
        if peak > 0:
            wav = wav / peak
        wav = m2.fix_length(wav, target_len, random_crop=False)
        tensor_wav = torch.from_numpy(wav)
        stft = torch.stft(
            tensor_wav,
            n_fft=m2.N_FFT,
            hop_length=m2.HOP_LENGTH,
            window=window,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2)
        mel_spec = torch.matmul(mel_fb, power_spec)
        log_mel = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        return log_mel.unsqueeze(0).unsqueeze(0)  # (1, 1, 128, Frames)

    # Warmup
    sample_spec = _preprocess(test_paths[0])
    with torch.no_grad():
        _ = model(sample_spec)

    mflops = count_pytorch_flops(model, sample_spec)
    num_params = int(sum(p.numel() for p in model.parameters()))

    t_pre_list, t_pred_list = [], []
    with torch.no_grad():
        for path in test_paths:
            t0 = time.perf_counter()
            spec = _preprocess(path)
            t1 = time.perf_counter()
            _ = model(spec)
            t2 = time.perf_counter()
            t_pre_list.append((t1 - t0) * 1000.0)
            t_pred_list.append((t2 - t1) * 1000.0)

    ram_after = get_rss_mb()
    avg_pre_ms = float(np.mean(t_pre_list))
    avg_pred_ms = float(np.mean(t_pred_list))
    total_ms = avg_pre_ms + avg_pred_ms

    del model
    gc.collect()

    return {
        "model": "CNN 2D Maison (Mel)",
        "variant": f"CNN 2D ({data['hyperparameters'].get('epochs', '?')} ep.)",
        "family": "Deep Learning",
        "test_accuracy": float(data["test_accuracy"]),
        "test_f1_macro": float(data["test_f1_macro"]),
        "test_f1_weighted": float(data["test_f1_weighted"]),
        "train_time_sec": float(data["train_time_sec"]),
        "preprocess_ms": round(avg_pre_ms, 2),
        "predict_ms": round(avg_pred_ms, 2),
        "inference_total_ms": round(total_ms, 2),
        "throughput_per_sec": round(1000.0 / total_ms, 2),
        "model_size_mb": round(size_mb, 3),
        "num_params": num_params,
        "trainable_params": num_params,
        "complexity_label": f"{num_params:,} params".replace(",", " "),
        "mflops": round(mflops, 2),
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
    }


def benchmark_model3_crnn(test_paths: list[Path]) -> dict[str, Any] | None:
    """Récupère les performances et mesure les coûts de calcul du CRNN (CNN + BiGRU)."""
    m3_dir = RESULTS_DIR / "model3_crnn"
    metrics_path = m3_dir / "metrics.json"
    if not metrics_path.exists():
        print("[Info] Modèle 3 (CRNN) non encore trouvé dans results/model3_crnn/ — ignoré pour l'instant.")
        return None

    from models import model2_cnn as m2
    from models import model3_crnn as m3

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    num_classes = int(data["audit"]["num_classes"])
    hidden_size = int(data.get("hyperparameters", {}).get("gru_hidden_size", 128))

    gc.collect()
    ram_before = get_rss_mb()

    model = m3.AnimalSoundCRNN(num_classes=num_classes)
    ckpt_path = m3_dir / "best_crnn.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    else:
        size_mb = estimate_state_dict_size_mb(model)
    model.eval()

    mel_fb = m2.build_mel_filterbank()
    window = torch.hann_window(m2.N_FFT)
    target_len = int(m2.SAMPLE_RATE * m2.DURATION)

    def _preprocess(path: Path) -> torch.Tensor:
        wav = m2.load_wav_mono(path, m2.SAMPLE_RATE)
        wav = m2.trim_silence(wav)
        peak = np.max(np.abs(wav))
        if peak > 0:
            wav = wav / peak
        wav = m2.fix_length(wav, target_len, random_crop=False)
        tensor_wav = torch.from_numpy(wav)
        stft = torch.stft(
            tensor_wav,
            n_fft=m2.N_FFT,
            hop_length=m2.HOP_LENGTH,
            window=window,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2)
        mel_spec = torch.matmul(mel_fb, power_spec)
        log_mel = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        return log_mel.unsqueeze(0).unsqueeze(0)

    sample_spec = _preprocess(test_paths[0])
    with torch.no_grad():
        _ = model(sample_spec)

    mflops = count_pytorch_flops(model, sample_spec)
    num_params = int(sum(p.numel() for p in model.parameters()))

    t_pre_list, t_pred_list = [], []
    with torch.no_grad():
        for path in test_paths:
            t0 = time.perf_counter()
            spec = _preprocess(path)
            t1 = time.perf_counter()
            _ = model(spec)
            t2 = time.perf_counter()
            t_pre_list.append((t1 - t0) * 1000.0)
            t_pred_list.append((t2 - t1) * 1000.0)

    ram_after = get_rss_mb()
    avg_pre_ms = float(np.mean(t_pre_list))
    avg_pred_ms = float(np.mean(t_pred_list))
    total_ms = avg_pre_ms + avg_pred_ms

    del model
    gc.collect()

    return {
        "model": "CRNN (CNN + BiGRU)",
        "variant": f"CRNN ({data.get('hyperparameters', {}).get('epochs', '?')} ep.)",
        "family": "Deep Learning",
        "test_accuracy": float(data["test_accuracy"]),
        "test_f1_macro": float(data["test_f1_macro"]),
        "test_f1_weighted": float(data["test_f1_weighted"]),
        "train_time_sec": float(data["train_time_sec"]),
        "preprocess_ms": round(avg_pre_ms, 2),
        "predict_ms": round(avg_pred_ms, 2),
        "inference_total_ms": round(total_ms, 2),
        "throughput_per_sec": round(1000.0 / total_ms, 2),
        "model_size_mb": round(size_mb, 3),
        "num_params": num_params,
        "trainable_params": num_params,
        "complexity_label": f"{num_params:,} params".replace(",", " "),
        "mflops": round(mflops, 2),
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
    }

def benchmark_model4_panns(test_paths: list[Path]) -> dict[str, Any] | None:
    """Récupère les performances et mesure les coûts de calcul de PANNs CNN14."""
    m4_dir = RESULTS_DIR / "model4_panns"
    metrics_path = m4_dir / "metrics.json"
    if not metrics_path.exists():
        print("[Info] Modèle 4 (PANNs CNN14) absent — ignoré.")
        return None

    from models import model4_panns as m4

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    num_classes = int(data["audit"]["num_classes"])
    duration = float(data["hyperparameters"].get("duration_sec", m4.DURATION))
    mode = data["hyperparameters"].get("mode", "frozen")

    gc.collect()
    ram_before = get_rss_mb()

    backbone = m4.Cnn14Backbone()
    if m4.CHECKPOINT_PATH.exists():
        backbone.load_pretrained(m4.CHECKPOINT_PATH)
        backbone_size_mb = m4.CHECKPOINT_PATH.stat().st_size / (1024.0 * 1024.0)
    else:
        backbone_size_mb = estimate_state_dict_size_mb(backbone)

    head = m4.EmbeddingClassifier(num_classes=num_classes)
    ckpt_path = m4_dir / "best_panns.pt"
    if ckpt_path.exists() and mode == "frozen":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        head.load_state_dict(ckpt["model_state_dict"])
        head_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
        total_size_mb = backbone_size_mb + head_size_mb
    elif ckpt_path.exists():
        total_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    else:
        total_size_mb = backbone_size_mb + estimate_state_dict_size_mb(head)

    full_model = m4.PANNsEndToEnd(backbone=backbone, num_classes=num_classes)
    full_model.classifier = head
    full_model.eval()

    target_len = int(m4.SAMPLE_RATE * duration)

    def _preprocess(path: Path) -> torch.Tensor:
        wav = m4.load_wav_mono(path, m4.SAMPLE_RATE)
        wav = m4.trim_silence(wav)
        peak = np.max(np.abs(wav))
        if peak > 0:
            wav = wav / peak
        wav = m4.fix_length(wav, target_len, random_crop=False)
        return torch.from_numpy(wav.copy()).unsqueeze(0)  # (1, T)

    # Warmup
    sample_wav = _preprocess(test_paths[0])
    with torch.no_grad():
        _ = full_model(sample_wav)

    mflops = count_pytorch_flops(full_model, sample_wav)
    backbone_params = int(sum(p.numel() for p in backbone.parameters()))
    head_params = int(sum(p.numel() for p in head.parameters()))
    total_params = backbone_params + head_params

    t_pre_list, t_pred_list = [], []
    with torch.no_grad():
        for path in test_paths:
            t0 = time.perf_counter()
            wav_t = _preprocess(path)
            t1 = time.perf_counter()
            _ = full_model(wav_t)
            t2 = time.perf_counter()
            t_pre_list.append((t1 - t0) * 1000.0)
            t_pred_list.append((t2 - t1) * 1000.0)

    ram_after = get_rss_mb()
    avg_pre_ms = float(np.mean(t_pre_list))
    avg_pred_ms = float(np.mean(t_pred_list))
    total_ms = avg_pre_ms + avg_pred_ms

    del full_model, backbone, head
    gc.collect()

    return {
        "model": "PANNs CNN14 (Transfer)",
        "variant": f"PANNs CNN14 ({mode})",
        "family": "Transfer Learning",
        "test_accuracy": float(data["test_accuracy"]),
        "test_f1_macro": float(data["test_f1_macro"]),
        "test_f1_weighted": float(data["test_f1_weighted"]),
        "train_time_sec": float(data["train_time_sec"]),
        "preprocess_ms": round(avg_pre_ms, 2),
        "predict_ms": round(avg_pred_ms, 2),
        "inference_total_ms": round(total_ms, 2),
        "throughput_per_sec": round(1000.0 / total_ms, 2),
        "model_size_mb": round(total_size_mb, 3),
        "num_params": total_params,
        "trainable_params": head_params if mode == "frozen" else total_params,
        "complexity_label": f"{total_params / 1e6:.1f}M params ({head_params / 1e3:.0f}k entraînés)",
        "mflops": round(mflops, 2),
        "ram_delta_mb": round(max(0.0, ram_after - ram_before), 2),
    }


def plot_performance_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """Graphique en barres : Accuracy et F1-macro sur le jeu de test commun."""
    labels = df["model"].tolist()
    acc = df["test_accuracy"].tolist()
    f1_m = df["test_f1_macro"].tolist()

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    b1 = ax.bar(x - width / 2, acc, width, label="Test Accuracy", color="#4C72B0")
    b2 = ax.bar(x + width / 2, f1_m, width, label="Test F1-macro", color="#DD8452")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.1%}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score sur le jeu de test commun (119 fichiers)")
    ax.set_title("Comparaison des performances des modèles", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cost_vs_performance(df: pd.DataFrame, out_path: Path) -> None:
    """Graphique 2 panneaux : compromis Performance vs Coûts de calcul."""
    palette = {
        "ML Classique": "#55A868",
        "Deep Learning": "#4C72B0",
        "Transfer Learning": "#C44E52",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Panneau 1 : Accuracy vs Temps d'inférence par audio (ms)
    valid_inf = df.dropna(subset=["inference_total_ms", "model_size_mb"])
    min_inf = float(valid_inf["inference_total_ms"].min())
    max_inf = float(valid_inf["inference_total_ms"].max())
    for _, row in valid_inf.iterrows():
        color = palette.get(row["family"], "#4C72B0")
        bubble = 120 + 220 * np.log1p(row["model_size_mb"])
        x_val = row["inference_total_ms"]
        y_val = row["test_accuracy"] * 100.0
        axes[0].scatter(
            x_val,
            y_val,
            s=bubble,
            color=color,
            alpha=0.85,
            edgecolors="black",
            linewidth=1.0,
        )
        # Décale le texte à gauche pour les points proches du bord droit
        near_right = x_val >= max_inf * 0.7
        axes[0].annotate(
            f"{row['model']}\n({row['model_size_mb']:.1f} Mo)",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(-14, 18) if near_right else (10, 6),
            ha="right" if near_right else "left",
            fontsize=8.5,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlim(min_inf * 0.65, max_inf * 1.9)
    axes[0].set_xlabel("Temps d'inférence par audio (ms, échelle log) ← plus rapide")
    axes[0].set_ylabel("Test Accuracy (%) ↑ meilleur")
    axes[0].set_title("Compromis Performance / Vitesse d'inférence", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    min_acc = max(0.0, float(df["test_accuracy"].min()) * 100.0 - 5.0)
    max_acc = min(100.0, float(df["test_accuracy"].max()) * 100.0 + 5.0)
    axes[0].set_ylim(min_acc, max_acc)
    axes[1].set_ylim(min_acc, max_acc)

    # Panneau 2 : Accuracy vs Temps d'entraînement (s)
    max_train = float(df["train_time_sec"].max())
    for _, row in df.iterrows():
        color = palette.get(row["family"], "#4C72B0")
        size_val = row["model_size_mb"] if pd.notna(row["model_size_mb"]) else 1.0
        bubble = 120 + 220 * np.log1p(size_val)
        x_val = row["train_time_sec"]
        y_val = row["test_accuracy"] * 100.0
        axes[1].scatter(
            x_val,
            y_val,
            s=bubble,
            color=color,
            alpha=0.85,
            edgecolors="black",
            linewidth=1.0,
        )
        near_right = x_val >= max_train * 0.75
        axes[1].annotate(
            f"{row['model']}\n({row['train_time_sec']:.0f} s)",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(-14, 18) if near_right else (10, 6),
            ha="right" if near_right else "left",
            fontsize=8.5,
        )
    axes[1].set_xlim(-max_train * 0.08, max_train * 1.25)
    axes[1].set_xlabel("Temps d'entraînement total (secondes) ← plus rapide")
    axes[1].set_ylabel("Test Accuracy (%) ↑ meilleur")
    axes[1].set_title("Compromis Performance / Temps d'entraînement", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    min_acc = max(0.0, float(df["test_accuracy"].min()) * 100.0 - 5.0)
    max_acc = min(100.0, float(df["test_accuracy"].max()) * 100.0 + 5.0)
    axes[0].set_ylim(min_acc, max_acc)
    axes[1].set_ylim(min_acc, max_acc)

    # Légende commune par famille
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=fam, markerfacecolor=col, markersize=9, markeredgecolor="black")
        for fam, col in palette.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Analyse Performance vs Coûts de calcul (taille des bulles ∝ poids du modèle sur disque)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_markdown_report(df: pd.DataFrame, hw_info: dict[str, Any], n_samples: int) -> str:
    """Construit un rapport Markdown prêt à intégrer dans le README ou le rapport."""
    lines = [
        "# Comparaison des Performances et Coûts de Calcul",
        "",
        f"- **Machine de benchmark :** {hw_info['processor']} ({hw_info['cpu_cores']} cœurs logiques, {hw_info['ram_total_gb']} Go RAM, device=`{hw_info['device']}`)",
        f"- **Évaluation :** jeu de test commun de **119 fichiers uniques** (13 espèces animales), inférence mesurée sur **{n_samples} extraits** (prétraitement + prédiction inclus).",
        "",
        "## Tableau synthétique",
        "",
        "| Modèle | Accuracy | F1-macro | Entraînement | Inférence / audio | Débit | Poids disque | Δ RAM | Complexité | FLOPs / audio |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
    ]

    for _, r in df.iterrows():
        inf_str = f"{r['inference_total_ms']:.1f} ms" if pd.notna(r["inference_total_ms"]) else "—"
        thr_str = f"{r['throughput_per_sec']:.1f} /s" if pd.notna(r["throughput_per_sec"]) else "—"
        size_str = f"{r['model_size_mb']:.2f} Mo" if pd.notna(r["model_size_mb"]) else "—"
        ram_str = f"+{r['ram_delta_mb']:.1f} Mo" if pd.notna(r["ram_delta_mb"]) else "—"
        flops_str = (
            f"{r['mflops'] / 1000:.2f} GFLOPs"
            if pd.notna(r["mflops"]) and r["mflops"] >= 1000
            else (f"{r['mflops']:.1f} MFLOPs" if pd.notna(r["mflops"]) else "Non-neuronal")
        )
        lines.append(
            f"| **{r['model']}** | {r['test_accuracy']:.2%} | {r['test_f1_macro']:.2%} | "
            f"{r['train_time_sec']:.1f} s | {inf_str} | {thr_str} | {size_str} | {ram_str} | "
            f"{r['complexity_label']} | {flops_str} |"
        )

    lines.extend(
        [
            "",
            "## Détail du temps d'inférence (prétraitement vs modèle)",
            "",
            "| Modèle | Prétraitement | Prédiction modèle | Total par audio |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for _, r in df.iterrows():
        pre_s = f"{r['preprocess_ms']:.1f} ms" if pd.notna(r["preprocess_ms"]) else "—"
        pred_s = f"{r['predict_ms']:.1f} ms" if pd.notna(r["predict_ms"]) else "—"
        tot_s = f"{r['inference_total_ms']:.1f} ms" if pd.notna(r["inference_total_ms"]) else "—"
        lines.append(f"| **{r['model']}** | {pre_s} | {pred_s} | **{tot_s}** |")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare les performances et coûts de calcul de tous les modèles du projet."
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=20,
        help="Nombre d'extraits audio du jeu de test utilisés pour mesurer le temps d'inférence (défaut: 20).",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_paths = load_test_paths(args.n_samples)

    hw_info = {
        "os": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or "CPU",
        "cpu_cores": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024.0 ** 3), 1),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

    print("=" * 78)
    print("COMPARAISON DES PERFORMANCES ET COÛTS DE CALCUL")
    print("=" * 78)
    print(f"Benchmark inférence : {len(test_paths)} fichiers audio réels | Device : {hw_info['device']}\n")

    rows: list[dict[str, Any]] = []

    print("[1/4] Benchmark Modèle 1 (SVM & Random Forest)...")
    rows.extend(benchmark_model1_rf_svm(test_paths))

    print("[2/4] Benchmark Modèle 2 (CNN 2D Maison)...")
    r2 = benchmark_model2_cnn(test_paths)
    if r2:
        rows.append(r2)

    print("[3/4] Benchmark Modèle 3 (CRNN)...")
    r3 = benchmark_model3_crnn(test_paths)
    if r3:
        rows.append(r3)

    print("[4/4] Benchmark Modèle 4 (PANNs CNN14)...")
    r4 = benchmark_model4_panns(test_paths)
    if r4:
        rows.append(r4)

    if not rows:
        print("Aucun résultat trouvé dans results/. Lancez d'abord au moins un modèle.")
        return

    df = pd.DataFrame(rows).sort_values(by="test_accuracy", ascending=False).reset_index(drop=True)

    # Sauvegardes
    df.to_csv(args.out_dir / "comparison_table.csv", index=False, encoding="utf-8")
    md_report = build_markdown_report(df, hw_info, len(test_paths))
    (args.out_dir / "comparison_summary.md").write_text(md_report, encoding="utf-8")

    payload = {
        "hardware": hw_info,
        "inference_benchmark_samples": len(test_paths),
        "models": df.replace({np.nan: None}).to_dict(orient="records"),
    }
    (args.out_dir / "comparison_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_performance_comparison(df, args.out_dir / "performance_comparison.png")
    plot_cost_vs_performance(df, args.out_dir / "cost_vs_performance.png")

    print("\n" + md_report)
    print(f"[Terminé] Tous les tableaux et graphiques sont dans : {args.out_dir}")


if __name__ == "__main__":
    main()
