"""Backend Flask — ShazAnimal : reconnaissance de cris d'animaux type Shazam.

Connecté aux modèles entraînés du projet (SVM, Random Forest, CNN 2D, CRNN, PANNs CNN14)
avec sélection du modèle à la volée et mode comparatif multi-IA (prédiction + temps de calcul).

Lancement :
    python web/app.py
Puis ouvrir : http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT_ROOT / ".numba_cache"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from flask import Flask, jsonify, render_template, request, send_file
from scipy.signal import resample

from src.audio_preprocessing import DEFAULT_SR, load_and_trim_audio
from src.data_utils import DEFAULT_DATA_DIR, DEFAULT_SPLIT_PATH, resolve_audio_path
from src.features import extract_mfcc_features

RESULTS_DIR = PROJECT_ROOT / "results"

ANIMAL_INFO: dict[str, dict[str, str]] = {
    "Bear": {"fr": "Ours", "emoji": "🐻"},
    "Cat": {"fr": "Chat", "emoji": "🐱"},
    "Chicken": {"fr": "Poule / Coq", "emoji": "🐔"},
    "Cow": {"fr": "Vache", "emoji": "🐄"},
    "Dog": {"fr": "Chien", "emoji": "🐶"},
    "Dolphin": {"fr": "Dauphin", "emoji": "🐬"},
    "Donkey": {"fr": "Âne", "emoji": "🫏"},
    "Elephant": {"fr": "Éléphant", "emoji": "🐘"},
    "Frog": {"fr": "Grenouille", "emoji": "🐸"},
    "Horse": {"fr": "Cheval", "emoji": "🐴"},
    "Lion": {"fr": "Lion", "emoji": "🦁"},
    "Monkey": {"fr": "Singe", "emoji": "🐒"},
    "Sheep": {"fr": "Mouton", "emoji": "🐑"},
}

app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 Mo max par upload

# Cache mémoire des modèles déjà chargés (lazy-loading)
_MODEL_CACHE: dict[str, Any] = {}


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_comparison_lookup() -> dict[str, dict[str, Any]]:
    comp = _read_json_if_exists(RESULTS_DIR / "comparison" / "comparison_metrics.json")
    if not comp or "models" not in comp:
        return {}
    return {m["model"]: m for m in comp["models"]}


def get_models_catalog() -> list[dict[str, Any]]:
    """Construit la liste des modèles du projet avec leur statut et leurs métriques."""
    comp = _get_comparison_lookup()
    m1_metrics = _read_json_if_exists(RESULTS_DIR / "model1_rf_svm" / "metrics.json")
    m2_metrics = _read_json_if_exists(RESULTS_DIR / "model2_cnn" / "metrics.json")
    m3_metrics = _read_json_if_exists(RESULTS_DIR / "model3_crnn" / "metrics.json")
    m4_metrics = _read_json_if_exists(RESULTS_DIR / "model4_panns" / "metrics.json")

    svm_acc = rf_acc = None
    if m1_metrics and "experiments" in m1_metrics:
        exps = m1_metrics["experiments"]
        best_rf = max(exps[:2], key=lambda r: r["cv_f1_macro"])
        best_svm = max(exps[2:], key=lambda r: r["cv_f1_macro"])
        svm_acc = round(best_svm["test_accuracy"] * 100, 1)
        rf_acc = round(best_rf["test_accuracy"] * 100, 1)

    svm_path = RESULTS_DIR / "model1_rf_svm" / "best_svm.joblib"
    rf_path = RESULTS_DIR / "model1_rf_svm" / "best_rf.joblib"
    cnn_path = RESULTS_DIR / "model2_cnn" / "best_cnn.pt"
    crnn_path = RESULTS_DIR / "model3_crnn" / "best_crnn.pt"
    panns_head_path = RESULTS_DIR / "model4_panns" / "best_panns.pt"
    panns_backbone_path = PROJECT_ROOT / "checkpoints" / "Cnn14_mAP=0.431.pth"

    catalog = [
        {
            "id": "svm",
            "name": "SVM RBF",
            "subtitle": "MFCC + descripteurs spectraux",
            "family": "ML Classique",
            "available": svm_path.exists(),
            "reason": None if svm_path.exists() else "Lancez models/model1_rf_svm.py",
            "accuracy": svm_acc,
            "size_mb": comp.get("SVM RBF (MFCC)", {}).get("model_size_mb", 1.0),
            "avg_ms": comp.get("SVM RBF (MFCC)", {}).get("inference_total_ms"),
        },
        {
            "id": "panns",
            "name": "PANNs CNN14",
            "subtitle": "Transfer Learning AudioSet (80M params)",
            "family": "Transfer Learning",
            "available": panns_head_path.exists(),
            "reason": None if panns_head_path.exists() else "Lancez models/model4_panns.py",
            "accuracy": round(m4_metrics["test_accuracy"] * 100, 1) if m4_metrics else None,
            "size_mb": comp.get("PANNs CNN14 (Transfer)", {}).get("model_size_mb", 314.3),
            "avg_ms": comp.get("PANNs CNN14 (Transfer)", {}).get("inference_total_ms"),
        },
        {
            "id": "rf",
            "name": "Random Forest",
            "subtitle": "400 arbres sur MFCC",
            "family": "ML Classique",
            "available": rf_path.exists(),
            "reason": None if rf_path.exists() else "Lancez models/model1_rf_svm.py",
            "accuracy": rf_acc,
            "size_mb": comp.get("Random Forest (MFCC)", {}).get("model_size_mb", 15.3),
            "avg_ms": comp.get("Random Forest (MFCC)", {}).get("inference_total_ms"),
        },
        {
            "id": "cnn",
            "name": "CNN 2D Maison",
            "subtitle": "Spectrogramme Mel (32 kHz)",
            "family": "Deep Learning",
            "available": cnn_path.exists(),
            "reason": None if cnn_path.exists() else "Fichier best_cnn.pt absent (lancez model2_cnn.py)",
            "accuracy": round(m2_metrics["test_accuracy"] * 100, 1) if m2_metrics else None,
            "size_mb": comp.get("CNN 2D Maison (Mel)", {}).get("model_size_mb", 0.9),
            "avg_ms": comp.get("CNN 2D Maison (Mel)", {}).get("inference_total_ms"),
        },
        {
            "id": "crnn",
            "name": "CRNN",
            "subtitle": "CNN 2D + BiGRU (dynamique temporelle)",
            "family": "Deep Learning",
            "available": crnn_path.exists(),
            "reason": None if crnn_path.exists() else "En cours de réalisation (Modèle 3)",
            "accuracy": round(m3_metrics["test_accuracy"] * 100, 1) if m3_metrics else None,
            "size_mb": comp.get("CRNN (CNN + BiGRU)", {}).get("model_size_mb")
            or (round(crnn_path.stat().st_size / (1024 * 1024), 2) if crnn_path.exists() else None),
            "avg_ms": comp.get("CRNN (CNN + BiGRU)", {}).get("inference_total_ms"),
        },
    ]
    return catalog


def _load_audio_any(audio_path: Path, target_sr: int) -> np.ndarray:
    """Charge n'importe quel audio (.wav, .ogg, .flac, ...) en mono float32 rééchantillonné."""
    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != target_sr and len(data) > 0:
            target_len = max(1, int(round(len(data) * target_sr / sr)))
            data = resample(data, target_len).astype(np.float32)
        return data.astype(np.float32)
    except Exception:
        y, _ = load_and_trim_audio(audio_path, sr=target_sr)
        return y


def _format_prediction_result(
    model_id: str,
    model_name: str,
    family: str,
    class_names: list[str],
    probs: np.ndarray,
    preprocess_ms: float,
    predict_ms: float,
) -> dict[str, Any]:
    order = np.argsort(probs)[::-1]
    top_k = []
    for idx in order[:5]:
        cls = str(class_names[int(idx)])
        info = ANIMAL_INFO.get(cls, {"fr": cls, "emoji": "🐾"})
        top_k.append(
            {
                "animal": cls,
                "animal_fr": info["fr"],
                "emoji": info["emoji"],
                "confidence": round(float(probs[int(idx)]), 4),
            }
        )

    total_ms = preprocess_ms + predict_ms
    return {
        "model_id": model_id,
        "model_name": model_name,
        "family": family,
        "top_prediction": top_k[0],
        "top_k": top_k,
        "timing": {
            "preprocess_ms": round(preprocess_ms, 1),
            "predict_ms": round(predict_ms, 1),
            "total_ms": round(total_ms, 1),
        },
    }


def _get_sklearn_bundle(model_id: str) -> dict[str, Any]:
    if model_id not in _MODEL_CACHE:
        filename = "best_svm.joblib" if model_id == "svm" else "best_rf.joblib"
        path = RESULTS_DIR / "model1_rf_svm" / filename
        if not path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}")
        _MODEL_CACHE[model_id] = joblib.load(path)
    return _MODEL_CACHE[model_id]


def _get_cnn_bundle() -> dict[str, Any]:
    if "cnn" not in _MODEL_CACHE:
        from models import model2_cnn as m2

        ckpt_path = RESULTS_DIR / "model2_cnn" / "best_cnn.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint CNN introuvable : {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        class_names = ckpt["class_names"]
        model = m2.AnimalSoundCNN(num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _MODEL_CACHE["cnn"] = {
            "model": model,
            "class_names": class_names,
            "mel_fb": m2.build_mel_filterbank(),
            "window": torch.hann_window(m2.N_FFT),
            "module": m2,
        }
    return _MODEL_CACHE["cnn"]


def _get_crnn_bundle() -> dict[str, Any]:
    if "crnn" not in _MODEL_CACHE:
        from models import model2_cnn as m2
        from models import model3_crnn as m3

        ckpt_path = RESULTS_DIR / "model3_crnn" / "best_crnn.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint CRNN introuvable : {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        class_names = ckpt["class_names"]
        model = m3.AnimalSoundCRNN(num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _MODEL_CACHE["crnn"] = {
            "model": model,
            "class_names": class_names,
            "mel_fb": m2.build_mel_filterbank(),
            "window": torch.hann_window(m2.N_FFT),
            "module": m2,
        }
    return _MODEL_CACHE["crnn"]


def _get_panns_bundle() -> dict[str, Any]:
    if "panns" not in _MODEL_CACHE:
        from models import model4_panns as m4

        head_path = RESULTS_DIR / "model4_panns" / "best_panns.pt"
        if not head_path.exists():
            raise FileNotFoundError(f"Checkpoint PANNs introuvable : {head_path}")
        checkpoint_path = m4.ensure_cnn14_checkpoint(m4.CHECKPOINT_PATH)

        ckpt = torch.load(head_path, map_location="cpu", weights_only=True)
        class_names = ckpt["class_names"]
        mode = ckpt.get("mode", "frozen")
        duration = float(ckpt.get("duration_sec", m4.DURATION))

        backbone = m4.Cnn14Backbone()
        backbone.load_pretrained(checkpoint_path)
        model = m4.PANNsEndToEnd(backbone=backbone, num_classes=len(class_names))
        if mode == "frozen":
            model.classifier.load_state_dict(ckpt["model_state_dict"])
        else:
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        _MODEL_CACHE["panns"] = {
            "model": model,
            "class_names": class_names,
            "duration": duration,
            "module": m4,
        }
    return _MODEL_CACHE["panns"]


def predict_with_model(model_id: str, audio_path: Path) -> dict[str, Any]:
    """Exécute la prédiction complète (prétraitement + inférence) pour le modèle choisi."""
    if model_id in ("svm", "rf"):
        bundle = _get_sklearn_bundle(model_id)
        t0 = time.perf_counter()
        y_sig, sr = load_and_trim_audio(audio_path, sr=DEFAULT_SR)
        feats = extract_mfcc_features(y_sig, sr=sr, include_spectral=True).reshape(1, -1)
        t1 = time.perf_counter()
        probs = bundle["model"].predict_proba(feats)[0]
        t2 = time.perf_counter()
        class_names = bundle["label_encoder"].classes_.tolist()
        return _format_prediction_result(
            model_id=model_id,
            model_name="SVM RBF" if model_id == "svm" else "Random Forest",
            family="ML Classique",
            class_names=class_names,
            probs=probs,
            preprocess_ms=(t1 - t0) * 1000.0,
            predict_ms=(t2 - t1) * 1000.0,
        )

    if model_id in ("cnn", "crnn"):
        bundle = _get_cnn_bundle() if model_id == "cnn" else _get_crnn_bundle()
        m2 = bundle["module"]
        target_len = int(m2.SAMPLE_RATE * m2.DURATION)

        t0 = time.perf_counter()
        wav = _load_audio_any(audio_path, m2.SAMPLE_RATE)
        wav = m2.trim_silence(wav)
        peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        if peak > 0:
            wav = wav / peak
        wav = m2.fix_length(wav, target_len, random_crop=False)
        tensor_wav = torch.from_numpy(wav.copy())
        stft = torch.stft(
            tensor_wav,
            n_fft=m2.N_FFT,
            hop_length=m2.HOP_LENGTH,
            window=bundle["window"],
            return_complex=True,
        )
        mel_spec = torch.matmul(bundle["mel_fb"], stft.abs().pow(2))
        log_mel = 10.0 * torch.log10(torch.clamp(mel_spec, min=1e-10))
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
        spec_batch = log_mel.unsqueeze(0).unsqueeze(0)
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = bundle["model"](spec_batch)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        t2 = time.perf_counter()
        return _format_prediction_result(
            model_id=model_id,
            model_name="CNN 2D Maison" if model_id == "cnn" else "CRNN (CNN + BiGRU)",
            family="Deep Learning",
            class_names=bundle["class_names"],
            probs=probs,
            preprocess_ms=(t1 - t0) * 1000.0,
            predict_ms=(t2 - t1) * 1000.0,
        )

    if model_id == "panns":
        bundle = _get_panns_bundle()
        m4 = bundle["module"]
        target_len = int(m4.SAMPLE_RATE * bundle["duration"])

        t0 = time.perf_counter()
        wav = _load_audio_any(audio_path, m4.SAMPLE_RATE)
        wav = m4.trim_silence(wav)
        peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        if peak > 0:
            wav = wav / peak
        wav = m4.fix_length(wav, target_len, random_crop=False)
        wav_batch = torch.from_numpy(wav.copy()).unsqueeze(0)
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = bundle["model"](wav_batch)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        t2 = time.perf_counter()
        return _format_prediction_result(
            model_id="panns",
            model_name="PANNs CNN14",
            family="Transfer Learning",
            class_names=bundle["class_names"],
            probs=probs,
            preprocess_ms=(t1 - t0) * 1000.0,
            predict_ms=(t2 - t1) * 1000.0,
        )

    raise ValueError(f"Modèle non supporté ou non disponible : {model_id}")


# ---------------------------------------------------------------------------
# Routes Web & API
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def api_models():
    return jsonify({"models": get_models_catalog()})


@app.get("/api/samples")
def api_samples():
    """Renvoie 1 extrait par espèce tiré du jeu de test (jamais vu à l'entraînement)."""
    if not DEFAULT_SPLIT_PATH.exists():
        return jsonify({"samples": []})

    split_df = pd.read_csv(DEFAULT_SPLIT_PATH)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    samples = []
    for label, group in test_df.groupby("label"):
        row = group.sample(1, random_state=None).iloc[0]
        info = ANIMAL_INFO.get(str(label), {"fr": str(label), "emoji": "🐾"})
        samples.append(
            {
                "animal": str(label),
                "animal_fr": info["fr"],
                "emoji": info["emoji"],
                "filename": str(row["filename"]),
                "rel_path": str(row["rel_path"]),
            }
        )
    samples.sort(key=lambda s: s["animal_fr"])
    return jsonify({"samples": samples})


@app.get("/api/sample-audio")
def api_sample_audio():
    """Sert un fichier audio du dossier Data_set (avec contrôle strict du chemin)."""
    rel_path = request.args.get("path", "")
    if not rel_path:
        return jsonify({"error": "Paramètre 'path' manquant."}), 400

    candidate = resolve_audio_path(rel_path).resolve()
    data_root = DEFAULT_DATA_DIR.resolve()
    if data_root not in candidate.parents or not candidate.exists():
        return jsonify({"error": "Fichier audio introuvable ou accès refusé."}), 404

    return send_file(candidate, mimetype="audio/wav")


@app.post("/api/predict")
def api_predict():
    """Identifie un animal depuis un fichier uploadé/enregistré ou un échantillon de test."""
    model_id = request.form.get("model_id", "svm").strip().lower()
    sample_rel_path = request.form.get("sample_path", "").strip()

    tmp_file: Path | None = None
    try:
        if sample_rel_path:
            audio_path = resolve_audio_path(sample_rel_path).resolve()
            if DEFAULT_DATA_DIR.resolve() not in audio_path.parents or not audio_path.exists():
                return jsonify({"error": "Échantillon de test introuvable."}), 404
            source_name = audio_path.name
        else:
            if "audio" not in request.files:
                return jsonify({"error": "Aucun fichier audio reçu."}), 400
            uploaded = request.files["audio"]
            raw_bytes = uploaded.read()
            if len(raw_bytes) < 256:
                return jsonify({"error": "Audio trop court ou vide."}), 400

            suffix = Path(uploaded.filename or "recording.wav").suffix or ".wav"
            fd, tmp_str = tempfile.mkstemp(prefix="shazanimal_", suffix=suffix)
            os.close(fd)
            tmp_file = Path(tmp_str)
            tmp_file.write_bytes(raw_bytes)
            audio_path = tmp_file
            source_name = uploaded.filename or "Micro"

        if model_id == "all":
            available_ids = [m["id"] for m in get_models_catalog() if m["available"]]
            if not available_ids:
                return jsonify({"error": "Aucun modèle entraîné n'est disponible."}), 500
            results = [predict_with_model(mid, audio_path) for mid in available_ids]
            return jsonify(
                {
                    "mode": "all",
                    "source_name": source_name,
                    "comparisons": results,
                }
            )

        result = predict_with_model(model_id, audio_path)
        return jsonify(
            {
                "mode": "single",
                "source_name": source_name,
                "result": result,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        if tmp_file is not None and tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Lance l'application web ShazAnimal (Flask).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("=" * 68)
    print("🐾 SHAZANIMAL — Interface de reconnaissance de cris d'animaux")
    print("=" * 68)
    print(f"Ouvrez dans votre navigateur : http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
