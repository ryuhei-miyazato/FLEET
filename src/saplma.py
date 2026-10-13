import os
import json
import joblib
import argparse
import time
import random
from itertools import combinations
from pathlib import Path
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
from typing import Any, Optional


# RANDOM_STATE = 42
def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class SAPLMAClassifier(nn.Module):
    def __init__(self, input_dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.net(x)
    

def get_dataset_from_input_dir(input_dir):
    """
    ${ROOT_DIR}/${dataset}/${run}/${model_tag}/split
    split から見て3つ前を dataset とみなす
    """
    input_dir = Path(input_dir)
    return input_dir.parts[-4]


def replace_dataset_from_split(input_dir, new_dataset):
    """
    ${ROOT_DIR}/${dataset}/${run}/${model_tag}/split
    の dataset 部分だけを new_dataset に置換する
    """
    input_dir = Path(input_dir)
    parts = list(input_dir.parts)
    parts[-4] = new_dataset
    return Path(*parts)


def load_split(input_dir: Path, tag):
    tr = np.load(input_dir / f"{tag}_train.npy")
    va = np.load(input_dir / f"{tag}_valid.npy")
    te = np.load(input_dir / f"{tag}_test.npy")
    return tr,va,te


def evaluate(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")  # 片方のクラスしかない等で失敗した場合
    return {"acc": acc, "auc": auc}


def load_mlp(model_path: str, input_dim: int, device: str = "cuda") -> nn.Module:
    ckpt = torch.load(model_path, map_location=device)
    model = SAPLMAClassifier(input_dim=input_dim).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _predict_proba(model: nn.Module, X: np.ndarray, device: str, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i+batch_size]).to(device=device, dtype=torch.float32)
        p = model(xb).squeeze(1).detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def train_mlp_one_layer(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xv: Optional[np.ndarray],
    yv: Optional[np.ndarray],
    device: str = "cuda",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    """
    1レイヤ分のMLPを学習して返す。
    返り値: (model, train_log_dict)
    """
    assert Xtr.ndim == 2, f"Xtr must be (N,D), got {Xtr.shape}"
    assert ytr.ndim == 1, f"ytr must be (N,), got {ytr.shape}"

    torch.manual_seed(seed)
    np.random.seed(seed)

    N, D = Xtr.shape
    model = SAPLMAClassifier(input_dim=D).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    bce = nn.BCELoss()

    ds = TensorDataset(
        torch.from_numpy(Xtr).float(),
        torch.from_numpy(ytr).float(),
    )
    # dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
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
            yb = yb.to(device).unsqueeze(1)  # (B,1)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = bce(logits, yb)
            loss.backward()
            opt.step()

    # 学習後の予測（確率）
    p_tr = _predict_proba(model, Xtr, device=device)
    out = {"p_tr": p_tr}

    if Xv is not None:
        p_v = _predict_proba(model, Xv, device=device)
        out["p_v"] = p_v
    else:
        out["p_v"] = None

    return model, out


def train_hs_models(    train_hs: np.ndarray,   # (N, L, D)
    train_y: np.ndarray,    # (N,)
    output_dir: Path,
    valid_hs: Optional[np.ndarray] = None,  # (Nv, L, D)
    valid_y: Optional[np.ndarray] = None,   # (Nv,)
    device: str = "cuda",
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,):

    L, D = train_hs.shape[1], train_hs.shape[2]
    save_dir = output_dir / "hs"
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}        # eval_models 用（pipe, p_v を含む）
    metrics_json = {}   # JSON 保存用（数値のみ）

    for l in tqdm(range(L), desc="hs: layers"):
        Xtr = train_hs[:, l, :].astype(np.float32, copy=False)  # (N,D)
        ytr = train_y.astype(np.float32, copy=False)
        Xv = valid_hs[:, l, :].astype(np.float32, copy=False)
        yv = valid_y.astype(np.float32, copy=False)
        
        model, preds = train_mlp_one_layer(
            Xtr, ytr, Xv, yv,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        
        p_tr = preds["p_tr"]
        entry: dict[str, Any] = {
            "l": int(l),
        }

        # train metrics
        entry["train"] = evaluate(train_y, p_tr)

        # valid metrics + p_v
        if Xv is not None:
            p_v = preds["p_v"]
            entry["valid"] = evaluate(valid_y, p_v)
            entry["p_v"] = p_v  # ★ eval_models 用に必須
        else:
            entry["valid"] = None
            entry["p_v"] = None

        # 保存（torch）
        model_path = save_dir / f"l{l:02d}.pt"
        payload = {
            "layer": int(l),
            "input_dim": int(D),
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

        key = f"l{l}"
        entry["model_path"] = str(model_path)
        metrics[key] = entry

        metrics_json[key] = {
            "l": int(l),
            "train": entry["train"],
            "valid": entry["valid"],
            "model_path": str(model_path),
            "arch": "MLP(256-128-64)",
        }

        # GPUメモリ節約（必要なら）
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_json, f, indent=2)

    print(f"[hs] saved MLP models to: {save_dir}")
    return metrics
    
        
        

def saplma_models_exist(train_out_dir: Path) -> bool:
    """
    SAPLMA の layer-wise MLP が保存済みか確認する。
    metrics.json があり、そこに書かれた全 model_path が存在すれば True。
    """
    save_dir = train_out_dir / "hs"
    metrics_path = save_dir / "metrics.json"

    if not metrics_path.exists():
        return False

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_json = json.load(f)
    except Exception:
        return False

    if not isinstance(metrics_json, dict) or len(metrics_json) == 0:
        return False

    for _, entry in metrics_json.items():
        model_path = Path(entry.get("model_path", ""))
        if not model_path.exists():
            model_path = save_dir / model_path.name
        if not model_path.exists():
            return False

    return True


def load_hs_metrics(train_out_dir: Path) -> dict[str, dict[str, Any]]:
    """
    学習済み SAPLMA detector を読み込み、
    train_hs_models が返す hs_metrics と同じ形式に戻す。

    注意:
      - モデル本体はここでは GPU に載せない。
      - eval 時に load_mlp() で必要な layer のみロードする。
    """
    save_dir = train_out_dir / "hs"
    metrics_path = save_dir / "metrics.json"

    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found: {metrics_path}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_json = json.load(f)

    metrics: dict[str, dict[str, Any]] = {}

    for key, entry in metrics_json.items():
        info = dict(entry)

        model_path = Path(info["model_path"])
        if not model_path.exists():
            model_path = save_dir / model_path.name

        if not model_path.exists():
            raise FileNotFoundError(f"model file not found: {model_path}")

        info["model_path"] = str(model_path)

        # train_hs_models が返す形式に合わせる。
        # eval_models では valid["auc"], l, model_path を使う。
        if "valid" not in info:
            info["valid"] = None
        if "train" not in info:
            info["train"] = None
        if "l" not in info:
            # key が "l0" のような形式で保存されている前提
            info["l"] = int(str(key).replace("l", ""))

        info["p_v"] = None
        metrics[key] = info

    print(f"[load] loaded SAPLMA hs models from: {save_dir}")
    return metrics


def predict_test_with_selected_infos(te_hs, best_infos, device="cuda"):
    _, _, D = te_hs.shape
    preds = []
    for info in best_infos:
        l = info["l"]
        model = load_mlp(info["model_path"], input_dim=D, device=device)
        Xte = te_hs[:, l, :].astype(np.float32, copy=False)
        p_te = _predict_proba(model, Xte, device=device)
        preds.append(p_te)

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return np.stack(preds, axis=0)  # (K, N)


def eval_from_proba_vec(y_true, p_vec):
    res = evaluate(y_true, p_vec)
    return {"acc": res.get("acc", None), "auc": res.get("auc", None)}
        
        
def eval_models(te_hs, te_y, hs_metrics, device="cuda"):
    details = {}

    rows_hs = [{"key": k, "valid_auc": v["valid"]["auc"]} for k, v in hs_metrics.items()]
    df_hs = pd.DataFrame(rows_hs).sort_values("valid_auc", ascending=False).reset_index(drop=True)
    top_n_h = len(df_hs)
    top_hs_keys = df_hs.loc[:top_n_h-1, "key"].tolist()
    hs_selected = [hs_metrics[k] for k in top_hs_keys]

    hs_top1 = [hs_selected[0]]
    p_mat = predict_test_with_selected_infos(te_hs, hs_top1, device=device)
    details["hs_top1"] = {
        "n": 1,
        **eval_from_proba_vec(te_y, p_mat.mean(axis=0)),
        "model": {"l": hs_top1[0].get("l")},
    }

    return details


def measure_eval_time(te_hs, te_y, hs_metrics, device="cuda"):
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    start = time.perf_counter()

    results = eval_models(te_hs, te_y, hs_metrics, device=device)

    if device.startswith("cuda"):
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    results["inference_time"] = elapsed
    results["num_samples"] = len(te_y)
    results["time_per_sample"] = elapsed / len(te_y)
    results["device"] = device
    return results


################################
# best layer の bundle 保存
# (EnsemHalDet の save_stacking_bundle と同じ思想。
#  valid AUC 最良の 1 layer を 1 ファイルに焼き込み、推論側で読み込めるようにする)
################################
def _select_best_layer_key(hs_metrics: dict[str, dict]) -> str:
    """valid AUC 最良の layer の key を返す (eval_models の hs_top1 と同じ基準)。

    NaN の valid_auc は最下位扱い。
    """
    def auc_of(entry: dict) -> float:
        valid = entry.get("valid")
        if valid is None or valid.get("auc") is None:
            return float("-inf")
        auc = valid["auc"]
        return float("-inf") if (auc != auc) else float(auc)  # NaN チェック

    return max(hs_metrics.keys(), key=lambda k: auc_of(hs_metrics[k]))


def save_saplma_best_layer_bundle(
    train_out_dir: Path,
    hs_metrics: dict[str, dict],
    out_path: Optional[Path] = None,
) -> Optional[str]:
    """valid AUC 最良の 1 layer の MLP を bundle にまとめて保存する。

    bundle 形式 (SaplmaBundlePredictor が読む):
        mode:        "saplma"
        feature_tag: "X_hs_last"
        layer:       int  使用する layer 番号
        input_dim:   int  MLP の入力次元 (= hidden dim D)
        state_dict:  MLP の重み
        valid_auc / valid_acc: 参考値
        meta:        {...}

    returns: 保存パス (str)。hs_metrics が空なら None。
    """
    if not hs_metrics:
        print("[saplma-bundle] hs_metrics is empty. skip.")
        return None

    train_out_dir = Path(train_out_dir)
    save_dir = train_out_dir / "hs"

    best_key = _select_best_layer_key(hs_metrics)
    info = hs_metrics[best_key]
    layer = int(info["l"])

    # 保存時の絶対パスが現在の環境と違う場合に備える
    model_path = Path(info["model_path"])
    if not model_path.exists():
        model_path = save_dir / model_path.name
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {info['model_path']}")

    ckpt = torch.load(model_path, map_location="cpu")
    input_dim = int(ckpt["input_dim"])

    valid = info.get("valid") or {}

    bundle = {
        "mode": "saplma",
        "feature_tag": "X_hs_last",
        "layer": layer,
        "input_dim": input_dim,
        "state_dict": ckpt["state_dict"],
        "arch": "SAPLMA_MLP(256-128-64-1-sigmoid)",
        "valid_auc": (float(valid["auc"]) if valid.get("auc") is not None else None),
        "valid_acc": (float(valid["acc"]) if valid.get("acc") is not None else None),
        "meta": {
            "best_key": best_key,
            "src_model_path": str(model_path),
            "hparams": ckpt.get("hparams"),
        },
    }

    if out_path is None:
        out_path = save_dir / "saplma_best_layer_bundle.joblib"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)

    print(
        f"[saplma-bundle] best layer={layer} (key={best_key}, "
        f"valid_auc={bundle['valid_auc']}) -> {out_path}"
    )
    return str(out_path)


def saplma(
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

    # =========================
    # train / valid は元 dataset 固定
    # =========================
    tr_hs, va_hs, _ = load_split(input_dir, "X_hs_last")
    tr_y, va_y, _ = load_split(input_dir, "Y")

    # =========================
    # モデル学習は1回だけ
    # 学習済みなら skip して読み込む
    # =========================
    train_out_dir = base_out_dir / "trained_on" / original_dataset
    train_out_dir.mkdir(parents=True, exist_ok=True)

    if skip_training_if_exists and saplma_models_exist(train_out_dir):
        print(f"[INFO] Found trained SAPLMA detector. Skip training: {train_out_dir}")
        hs_metrics = load_hs_metrics(train_out_dir)
    else:
        print(f"[INFO] Trained SAPLMA detector not found. Start training: {train_out_dir}")
        hs_metrics = train_hs_models(
            train_hs=tr_hs,
            train_y=tr_y,
            valid_hs=va_hs,
            valid_y=va_y,
            output_dir=train_out_dir,
            device="cuda" if torch.cuda.is_available() else "cpu",
            epochs=5,
            batch_size=256,
            lr=1e-3,
            seed=random_state,
        )

    # =========================
    # best layer の bundle 保存
    # (学習でも skip-load でも hs_metrics が確定したら毎回保存しておく)
    # =========================
    save_saplma_best_layer_bundle(train_out_dir, hs_metrics)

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

        # test だけ target dataset から読む
        _, _, te_hs = load_split(test_input_dir, "X_hs_last")
        _, _, te_y = load_split(test_input_dir, "Y")

        results = {}

        # CPU inference が必要ならここを有効化
        # results["cpu"] = measure_eval_time(
        #     te_hs=te_hs,
        #     te_y=te_y,
        #     hs_metrics=hs_metrics,
        #     device="cpu",
        # )

        # CUDA inference
        if torch.cuda.is_available():
            results["cuda"] = measure_eval_time(
                te_hs=te_hs,
                te_y=te_y,
                hs_metrics=hs_metrics,
                device="cuda",
            )
        else:
            results["cuda"] = None

        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        all_results[f"{eval_type}/{test_dataset}"] = results

        del te_hs, te_y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(base_out_dir / "results_all.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    return all_results