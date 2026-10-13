import os
import json
import joblib
import argparse
import time
import random
import gc
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F


def release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class MINDClassifier(nn.Module):
    def __init__(self, input_size: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_size, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def load_split(input_dir: Path, tag):
    tr = np.load(input_dir / f"{tag}_train.npy")
    va = np.load(input_dir / f"{tag}_valid.npy")
    te = np.load(input_dir / f"{tag}_test.npy")
    return tr, va, te


def get_dataset_from_input_dir(input_dir):
    input_dir = Path(input_dir)
    return input_dir.parts[-4]


def replace_dataset_from_split(input_dir, new_dataset):
    input_dir = Path(input_dir)
    parts = list(input_dir.parts)
    parts[-4] = new_dataset
    return Path(*parts)


def evaluate(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")
    return {"acc": acc, "auc": auc}


def load_mlp(model_path: str | Path, input_dim: int, device: str = "cuda") -> nn.Module:
    ckpt = torch.load(model_path, map_location="cpu")

    saved_input_dim = int(ckpt.get("input_dim", input_dim))
    if saved_input_dim != int(input_dim):
        raise ValueError(
            f"input_dim mismatch: checkpoint input_dim={saved_input_dim}, current input_dim={input_dim}"
        )

    model = MINDClassifier(input_size=saved_input_dim, dropout=0.2)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _predict_proba(model: nn.Module, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device=device, dtype=torch.float32)
        logits = model(xb)
        p = F.softmax(logits, dim=1)[:, 1]
        probs.append(p.detach().cpu().numpy())
        del xb, logits, p

    if str(device).startswith("cuda"):
        release_vram()

    return np.concatenate(probs, axis=0)


def train_mlp_one_layer(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    device: str = "cuda",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    assert Xtr.ndim == 2, f"Xtr must be (N,D), got {Xtr.shape}"
    assert ytr.ndim == 1, f"ytr must be (N,), got {ytr.shape}"

    torch.manual_seed(seed)
    np.random.seed(seed)

    N, D = Xtr.shape
    model = MINDClassifier(input_size=D).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    ds = TensorDataset(
        torch.from_numpy(Xtr).float(),
        torch.from_numpy(ytr).long(),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )

    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            del xb, yb, logits, loss

    p_tr = _predict_proba(model, Xtr, device=device)
    out = {"p_tr": p_tr}

    del opt, loss_fn, ds, dl
    release_vram()

    return model, out


def build_mind_features(hs_last: np.ndarray, hs_mean: np.ndarray) -> np.ndarray:
    """
    MIND用の2特徴を作る。
    - hs_last の layer 平均: (N, D)
    - hs_mean の last layer: (N, D)
    return: (N, 2D)
    """
    hs_last = hs_last.astype(np.float32, copy=False)
    hs_mean = hs_mean.astype(np.float32, copy=False)

    feat_last_token_mean = hs_last.mean(axis=1)
    feat_last_layer_mean = hs_mean[:, -1, :]

    return np.concatenate(
        [feat_last_token_mean, feat_last_layer_mean],
        axis=1,
    ).astype(np.float32, copy=False)


def train_hs_models(
    train_hs_last: np.ndarray,
    train_hs_mean: np.ndarray,
    train_y: np.ndarray,
    output_dir: Path,
    device: str = "cuda",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
):
    save_dir = output_dir / "hs"
    save_dir.mkdir(parents=True, exist_ok=True)

    Xtr = build_mind_features(train_hs_last, train_hs_mean)
    D_in = Xtr.shape[1]

    ytr = np.asarray(train_y).reshape(-1).astype(np.int64)

    model, preds = train_mlp_one_layer(
        Xtr, ytr,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
    )

    p_tr = preds["p_tr"]

    entry: dict[str, Any] = {}
    entry["train"] = evaluate(train_y, p_tr)

    model_path = save_dir / "mind_mlp.pt"
    payload = {
        "input_dim": int(D_in),
        "state_dict": model.state_dict(),
        "hparams": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "seed": int(seed),
        },
    }
    torch.save(payload, model_path)

    entry["model_path"] = str(model_path)
    metrics = {"mind": entry}

    metrics_json = {
        "train": entry["train"],
        "valid": None,
        "model_path": str(model_path),
        "arch": "MLP(256-128-64-2)",
        "input_dim": int(D_in),
        "hparams": payload["hparams"],
    }

    del model, preds, Xtr, p_tr
    release_vram()

    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    print(f"[hs] saved MLP model to: {save_dir}")
    return metrics


def mind_model_exists(train_out_dir: Path) -> bool:
    model_path = train_out_dir / "hs" / "mind_mlp.pt"
    metrics_path = train_out_dir / "hs" / "metrics.json"
    return model_path.exists() and metrics_path.exists()


def load_hs_metrics(train_out_dir: Path) -> dict[str, Any]:
    save_dir = train_out_dir / "hs"
    metrics_path = save_dir / "metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_json = json.load(f)

    model_path = Path(metrics_json["model_path"])

    if not model_path.exists():
        model_path = save_dir / model_path.name

    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    metrics = {
        "mind": {
            "train": metrics_json.get("train"),
            "valid": metrics_json.get("valid"),
            "model_path": str(model_path),
        }
    }

    if "input_dim" in metrics_json:
        metrics["mind"]["input_dim"] = int(metrics_json["input_dim"])

    print(f"[load] loaded MIND model from: {model_path}")
    return metrics


def predict_test_with_selected_infos(Xt, best_infos, device="cuda"):
    N, Din = Xt.shape
    preds = []
    for info in best_infos:
        model = load_mlp(info["model_path"], input_dim=Din, device=device)
        Xte = Xt.astype(np.float32, copy=False)
        p_te = _predict_proba(model, Xte, device=device)
        preds.append(p_te)

        del model
        release_vram()

    return np.stack(preds, axis=0)


def eval_from_proba_vec(y_true, p_vec):
    res = evaluate(y_true, p_vec)
    return {"auc": res.get("auc", None), "acc": res.get("acc", None)}


def eval_models(te_hs_last, te_hs_mean, te_y, hs_metrics, device="cuda"):
    Xt = build_mind_features(te_hs_last, te_hs_mean)

    info = hs_metrics["mind"]
    model = load_mlp(info["model_path"], input_dim=Xt.shape[1], device=device)
    p_te = _predict_proba(model, Xt, device=device)

    out = {"mind_2feat": evaluate(te_y, p_te)}

    del model, Xt, p_te
    release_vram()

    return out


def measure_eval_time(te_hs_last, te_hs_mean, te_y, hs_metrics, device="cuda"):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    results = eval_models(
        te_hs_last=te_hs_last,
        te_hs_mean=te_hs_mean,
        te_y=te_y,
        hs_metrics=hs_metrics,
        device=device,
    )

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    results["inference_time"] = elapsed
    results["num_samples"] = len(te_y)
    results["time_per_sample"] = elapsed / len(te_y)
    results["device"] = device
    return results


################################
# MIND bundle の保存 (NEW)
# SAPLMA bundle と同じ思想で、単一 MLP を 1 ファイルに焼き込む。
# 推論側 (mind_bundle.MindBundlePredictor) がそのまま読める形式。
################################
def save_mind_bundle(
    train_out_dir: Path,
    hs_metrics: dict[str, Any],
    out_path: Optional[Path] = None,
) -> Optional[str]:
    """MIND の単一 MLP を bundle にまとめて保存する。

    hs_metrics: train_hs_models / load_hs_metrics が返す {"mind": {...}}。
        info["model_path"] が mind_mlp.pt を指す。

    bundle 形式 (MindBundlePredictor が読む):
        mode:         "mind"
        feature_tag:  "X_hs_last+X_hs_mean"
        input_dim:    int  MLP の入力次元 (= 2D)
        state_dict:   MLP の重み
        meta:         {...}

    returns: 保存パス (str)。hs_metrics が空なら None。
    """
    if not hs_metrics or "mind" not in hs_metrics:
        print("[mind-bundle] hs_metrics が空、または 'mind' key がありません。skip.")
        return None

    train_out_dir = Path(train_out_dir)
    save_dir = train_out_dir / "hs"
    info = hs_metrics["mind"]

    # 保存時の絶対パスが現在の環境と違う場合に備える
    model_path = Path(info["model_path"])
    if not model_path.exists():
        model_path = save_dir / model_path.name
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {info['model_path']}")

    ckpt = torch.load(model_path, map_location="cpu")
    input_dim = int(ckpt["input_dim"])

    bundle = {
        "mode": "mind",
        "feature_tag": "X_hs_last+X_hs_mean",
        "input_dim": input_dim,
        "state_dict": ckpt["state_dict"],
        "arch": "MIND_MLP(256-128-64-2)",
        "train": info.get("train"),
        "valid": info.get("valid"),
        "meta": {
            "src_model_path": str(model_path),
            "hparams": ckpt.get("hparams"),
        },
    }

    if out_path is None:
        out_path = save_dir / "mind_bundle.joblib"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)

    print(f"[mind-bundle] input_dim={input_dim} -> {out_path}")
    return str(out_path)


def mind(
    input_dir,
    models_dir,
    tag,
    random_state: int = 42,
    skip_training_if_exists: bool = True,
):
    set_random_seed(random_state)

    input_dir = Path(input_dir)
    models_dir = Path(models_dir)

    datasets = ["hallulens", "halueval2"]
    original_dataset = get_dataset_from_input_dir(input_dir)

    base_out_dir = models_dir / tag
    base_out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    train_out_dir = base_out_dir / "trained_on" / original_dataset
    train_out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # =========================
    # 学習済みなら読み込み、なければ学習
    # =========================
    if skip_training_if_exists and mind_model_exists(train_out_dir):
        print(f"[INFO] Found trained MIND detector. Skip training: {train_out_dir}")
        hs_metrics = load_hs_metrics(train_out_dir)

    else:
        print(f"[INFO] Trained MIND detector not found. Start training: {train_out_dir}")

        tr_hs_last, _, _ = load_split(input_dir, "X_hs_last")
        tr_hs_mean, _, _ = load_split(input_dir, "X_hs_mean")
        tr_y, _, _ = load_split(input_dir, "Y")

        hs_metrics = train_hs_models(
            train_hs_last=tr_hs_last,
            train_hs_mean=tr_hs_mean,
            train_y=tr_y,
            output_dir=train_out_dir,
            device=device,
            epochs=5,
            batch_size=256,
            lr=1e-3,
            seed=random_state,
        )

        del tr_hs_last, tr_hs_mean, tr_y
        release_vram()

    # =========================
    # MIND bundle の保存
    # (学習でも skip-load でも hs_metrics が確定したら毎回保存しておく)
    # =========================
    save_mind_bundle(train_out_dir, hs_metrics)

    # =========================
    # test だけ dataset を変えて評価
    # =========================
    for test_dataset in datasets:
        test_input_dir = replace_dataset_from_split(input_dir, test_dataset)

        if test_dataset == original_dataset:
            eval_type = "in_dataset"
        else:
            eval_type = "cross_dataset"

        out_dir = base_out_dir / eval_type / test_dataset
        out_dir.mkdir(parents=True, exist_ok=True)

        _, _, te_hs_last = load_split(test_input_dir, "X_hs_last")
        _, _, te_hs_mean = load_split(test_input_dir, "X_hs_mean")
        _, _, te_y = load_split(test_input_dir, "Y")

        results = {}

        if torch.cuda.is_available():
            results["cuda"] = measure_eval_time(
                te_hs_last=te_hs_last,
                te_hs_mean=te_hs_mean,
                te_y=te_y,
                hs_metrics=hs_metrics,
                device="cuda",
            )
        else:
            results["cuda"] = measure_eval_time(
                te_hs_last=te_hs_last,
                te_hs_mean=te_hs_mean,
                te_y=te_y,
                hs_metrics=hs_metrics,
                device="cpu",
            )

        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        all_results[f"{eval_type}/{test_dataset}"] = results

        del te_hs_last, te_hs_mean, te_y, results
        release_vram()

    with open(base_out_dir / "results_all.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    return all_results