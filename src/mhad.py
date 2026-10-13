from __future__ import annotations

import json, random, gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import time
from torch.utils.data import DataLoader, TensorDataset


@dataclass(slots=True)
class MHADConfig:
    probe_epochs: int = 20
    probe_learning_rate: float = 1e-3
    probe_weight_decay: float = 1e-4
    probe_hidden_dim: int = 128
    classifier_epochs: int = 30
    classifier_learning_rate: float = 1e-5
    classifier_weight_decay: float = 1e-2
    classifier_hidden_dim_1: int = 1024
    classifier_hidden_dim_2: int = 128
    classifier_dropout: float = 0.5
    batch_size: int = 64
    val_fraction: float = 0.2
    seed: int = 42
    neuron_threshold: float = 0.95
    top_k_layers: int = 4
    layer_auc_threshold: float | None = None
    layer_selection_rule: str = "topk"


class LayerProbe(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @property
    def weight(self) -> torch.Tensor:
        first_layer = self.net[0]
        return first_layer.weight.detach().cpu().abs().sum(dim=0)


class MHADClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim_1: int = 1024,
        hidden_dim_2: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def release_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def mhad_model_exists(model_dir: str | Path) -> bool:
    return (Path(model_dir) / "mhad.pt").exists()


def load_train_mhad_metrics(model_path: str | Path) -> dict[str, Any]:
    """
    保存済み mhad.pt から、train_mhad_from_splits が返す形式に近い学習メトリクスを復元する。
    """
    payload = torch.load(model_path, map_location="cpu")
    metrics = payload.get("metrics", {})
    train_metrics = metrics.get("train", {})
    valid_metrics = metrics.get("valid", {})

    selected_layers = {
        int(k): v
        for k, v in payload.get("selected_layers", {}).items()
    }

    return {
        "train_accuracy": float(train_metrics.get("acc", float("nan"))),
        "train_auroc": float(train_metrics.get("auc", float("nan"))),
        "val_accuracy": float(valid_metrics.get("acc", float("nan"))),
        "val_auroc": float(valid_metrics.get("auc", float("nan"))),
        "awareness_dim": int(payload.get("awareness_dim", -1)),
        "selected_initial_layers": selected_layers.get(0, []),
        "selected_final_layers": selected_layers.get(1, []),
    }


def _to_tensor(value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def _stack_first_last(first: Any, last: Any) -> torch.Tensor:
    first_tensor = _to_tensor(first, dtype=torch.float32)
    last_tensor = _to_tensor(last, dtype=torch.float32)
    if first_tensor.shape != last_tensor.shape:
        raise ValueError(f"first and last tensors must have the same shape, got {first_tensor.shape} and {last_tensor.shape}")
    if first_tensor.dim() != 3:
        raise ValueError(f"expected [N, L, H] tensors for first/last states, got {first_tensor.shape}")
    return torch.stack([first_tensor, last_tensor], dim=1)


def _split_indices(num_items: int, val_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_items, generator=generator)
    split = max(1, int(num_items * (1 - val_fraction)))
    train_idx = permutation[:split]
    val_idx = permutation[split:]
    if val_idx.numel() == 0:
        val_idx = train_idx[-1:].clone()
        train_idx = train_idx[:-1]
    if train_idx.numel() == 0:
        train_idx = val_idx.clone()
    return train_idx, val_idx


def _evaluate_proba(y_true: torch.Tensor, y_prob: torch.Tensor) -> dict[str, float]:
    y_true = y_true.detach().cpu().float()
    y_prob = y_prob.detach().cpu().float()
    y_pred = (y_prob >= 0.5).float()
    acc = float((y_pred == y_true).float().mean().item())
    auc = float(_binary_auroc(y_true, y_prob))
    return {"acc": acc, "auc": auc}


def _binary_auroc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    positives = int(labels.sum().item())
    negatives = int(labels.numel() - positives)
    if positives == 0 or negatives == 0:
        return 0.5
    order = torch.argsort(scores)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, labels.numel() + 1, dtype=torch.float32)
    positive_rank_sum = float(ranks[labels == 1].sum().item())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


@torch.no_grad()
def _predict_proba(
    model: nn.Module,
    features: torch.Tensor,
    device: str,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    probs: list[torch.Tensor] = []
    for start in range(0, features.shape[0], batch_size):
        batch = features[start : start + batch_size].to(device)
        logits = model(batch)
        probs.append(torch.sigmoid(logits).cpu())
    return torch.cat(probs, dim=0)


def _train_binary_model(
    model: nn.Module,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    valid_features: Optional[torch.Tensor],
    valid_labels: Optional[torch.Tensor],
    device: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    criterion = nn.BCEWithLogitsLoss()
    dataset = TensorDataset(train_features.float(), train_labels.float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False,generator=generator)

    model.train()
    for _ in range(epochs):
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

    p_tr = _predict_proba(model, train_features.float(), device=device, batch_size=batch_size)
    out: dict[str, Any] = {"p_tr": p_tr}
    if valid_features is not None and valid_labels is not None:
        p_v = _predict_proba(model, valid_features.float(), device=device, batch_size=batch_size)
        out["p_v"] = p_v
    else:
        out["p_v"] = None
    return model, out


def _select_neurons(weight: torch.Tensor, threshold: float) -> torch.Tensor:
    if not 0 < threshold <= 1:
        raise ValueError("neuron_threshold must be in (0, 1]")
    scores = weight.abs()
    if float(scores.sum().item()) == 0.0:
        return torch.tensor([0], dtype=torch.long)
    ordering = torch.argsort(scores, descending=True)
    squared = scores[ordering] ** 2
    cutoff = int(torch.searchsorted(torch.cumsum(squared, dim=0) / squared.sum(), torch.tensor(threshold)).item())
    cutoff = min(cutoff, ordering.numel() - 1)
    return ordering[: cutoff + 1]


def _select_layers(
    scores: list[float],
    rule: str,
    top_k: int,
    auc_threshold: float | None,
) -> list[int]:
    indexed = list(enumerate(scores))
    indexed.sort(key=lambda item: item[1], reverse=True)
    if rule == "topk":
        selected = [index for index, _ in indexed[: max(1, top_k)]]
    elif rule == "threshold":
        if auc_threshold is None:
            raise ValueError("layer_auc_threshold is required when layer_selection_rule=threshold")
        selected = [index for index, score in indexed if score >= auc_threshold]
    elif rule == "hybrid":
        if auc_threshold is None:
            raise ValueError("layer_auc_threshold is required when layer_selection_rule=hybrid")
        threshold_selected = {index for index, score in indexed if score >= auc_threshold}
        topk_selected = {index for index, _ in indexed[: max(1, top_k)]}
        selected = sorted(threshold_selected | topk_selected)
    else:
        raise ValueError(f"unsupported layer_selection_rule: {rule}")
    if not selected:
        selected = [indexed[0][0]]
    return selected


def _train_step_layer_probes(
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    output_dir: Path,
    config: MHADConfig,
    device: str,
) -> tuple[dict[str, dict[str, Any]], dict[tuple[int, int], torch.Tensor], dict[int, list[int]]]:
    probe_root = output_dir / "probes"
    probe_root.mkdir(parents=True, exist_ok=True)

    probe_metrics: dict[str, dict[str, Any]] = {}
    selected_neurons: dict[tuple[int, int], torch.Tensor] = {}
    selected_layers: dict[int, list[int]] = {}

    for step_index in range(features.shape[1]):
        layer_scores: list[float] = []
        step_dir = probe_root / f"step_{step_index}"
        step_dir.mkdir(parents=True, exist_ok=True)
        step_metrics_json: dict[str, Any] = {}

        for layer_index in range(features.shape[2]):
            train_features = features[train_idx, step_index, layer_index, :]
            valid_features = features[val_idx, step_index, layer_index, :]
            train_labels = labels[train_idx].float()
            valid_labels = labels[val_idx].float()

            model = LayerProbe(
                input_dim=train_features.shape[-1],
                hidden_dim=config.probe_hidden_dim,
            ).to(device)
            model, preds = _train_binary_model(
                model=model,
                train_features=train_features,
                train_labels=train_labels,
                valid_features=valid_features,
                valid_labels=valid_labels,
                device=device,
                epochs=config.probe_epochs,
                batch_size=config.batch_size,
                learning_rate=config.probe_learning_rate,
                weight_decay=config.probe_weight_decay,
                seed=config.seed
            )

            train_eval = _evaluate_proba(train_labels, preds["p_tr"])
            valid_eval = _evaluate_proba(valid_labels, preds["p_v"])
            selected_neurons[(step_index, layer_index)] = _select_neurons(model.weight, config.neuron_threshold)
            layer_scores.append(valid_eval["auc"])

            model_path = step_dir / f"l{layer_index:02d}.pt"
            torch.save(
                {
                    "step_index": int(step_index),
                    "layer_index": int(layer_index),
                    "input_dim": int(train_features.shape[-1]),
                    "state_dict": model.state_dict(),
                    "metrics": {"train": train_eval, "valid": valid_eval},
                    "selected_neurons": selected_neurons[(step_index, layer_index)].tolist(),
                    "config": {
                        "epochs": int(config.probe_epochs),
                        "batch_size": int(config.batch_size),
                        "lr": float(config.probe_learning_rate),
                        "weight_decay": float(config.probe_weight_decay),
                        "hidden_dim": int(config.probe_hidden_dim),
                    },
                },
                model_path,
            )

            key = f"step_{step_index}_layer_{layer_index}"
            probe_metrics[key] = {
                "step": int(step_index),
                "layer": int(layer_index),
                "train": train_eval,
                "valid": valid_eval,
                "model_path": str(model_path),
                "p_v": preds["p_v"],
            }
            step_metrics_json[f"l{layer_index}"] = {
                "step": int(step_index),
                "layer": int(layer_index),
                "train": train_eval,
                "valid": valid_eval,
                "model_path": str(model_path),
                "selected_neurons": selected_neurons[(step_index, layer_index)].tolist(),
                "arch": f"ProbeFFN({config.probe_hidden_dim})",
            }

            del model, train_features, valid_features, train_labels, valid_labels, preds
            release_vram()

        selected_layers[step_index] = _select_layers(
            scores=layer_scores,
            rule=config.layer_selection_rule,
            top_k=config.top_k_layers,
            auc_threshold=config.layer_auc_threshold,
        )

        with (step_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(step_metrics_json, handle, indent=2)

    return probe_metrics, selected_neurons, selected_layers


def _build_awareness_vectors(
    features: torch.Tensor,
    selected_layers: dict[int, list[int]],
    selected_neurons: dict[tuple[int, int], torch.Tensor],
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for step_index in range(features.shape[1]):
        for layer_index in selected_layers[step_index]:
            neuron_index = selected_neurons[(step_index, layer_index)]
            parts.append(features[:, step_index, layer_index, neuron_index])
    if not parts:
        raise ValueError("no layers or neurons selected for awareness vector construction")
    return torch.cat(parts, dim=1).float()


def _train_mhad_core(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    valid_features: torch.Tensor,
    valid_labels: torch.Tensor,
    output_dir: str | Path,
    config: MHADConfig,
    device: str,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    train_features = _to_tensor(train_features, dtype=torch.float32)
    valid_features = _to_tensor(valid_features, dtype=torch.float32)
    train_labels = _to_tensor(train_labels, dtype=torch.long)
    valid_labels = _to_tensor(valid_labels, dtype=torch.long)
    if train_features.dim() != 4 or train_features.shape[1] != 2:
        raise ValueError("MHAD train_features must have shape [N, 2, L, H]")
    if valid_features.dim() != 4 or valid_features.shape[1] != 2:
        raise ValueError("MHAD valid_features must have shape [N, 2, L, H]")
    if train_features.shape[2:] != valid_features.shape[2:]:
        raise ValueError("train and valid features must share [L, H]")

    features = torch.cat([train_features, valid_features], dim=0)
    labels = torch.cat([train_labels, valid_labels], dim=0)
    train_idx = torch.arange(train_features.shape[0], dtype=torch.long)
    val_idx = torch.arange(train_features.shape[0], features.shape[0], dtype=torch.long)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    probe_metrics, selected_neurons, selected_layers = _train_step_layer_probes(
        features=features,
        labels=labels,
        train_idx=train_idx,
        val_idx=val_idx,
        output_dir=output,
        config=config,
        device=device,
    )

    awareness = _build_awareness_vectors(features, selected_layers, selected_neurons)
    train_awareness = awareness[train_idx]
    valid_awareness = awareness[val_idx]
    train_labels = labels[train_idx].float()
    valid_labels = labels[val_idx].float()

    classifier = MHADClassifier(
        input_dim=awareness.shape[-1],
        hidden_dim_1=config.classifier_hidden_dim_1,
        hidden_dim_2=config.classifier_hidden_dim_2,
        dropout=config.classifier_dropout,
    ).to(device)
    classifier, classifier_preds = _train_binary_model(
        model=classifier,
        train_features=train_awareness,
        train_labels=train_labels,
        valid_features=valid_awareness,
        valid_labels=valid_labels,
        device=device,
        epochs=config.classifier_epochs,
        batch_size=config.batch_size,
        learning_rate=config.classifier_learning_rate,
        weight_decay=config.classifier_weight_decay,
        seed=config.seed,
    )

    classifier_metrics = {
        "train": _evaluate_proba(train_labels, classifier_preds["p_tr"]),
        "valid": _evaluate_proba(valid_labels, classifier_preds["p_v"]),
    }

    serialized_neurons = {
        f"{step_index}:{layer_index}": neuron_index.tolist()
        for (step_index, layer_index), neuron_index in selected_neurons.items()
    }
    torch.save(
        {
            "state_dict": classifier.state_dict(),
            "metrics": classifier_metrics,
            "config": asdict(config),
            "selected_layers": selected_layers,
            "selected_neurons": serialized_neurons,
            "probe_metrics": {
                key: {
                    "step": value["step"],
                    "layer": value["layer"],
                    "train": value["train"],
                    "valid": value["valid"],
                    "model_path": value["model_path"],
                }
                for key, value in probe_metrics.items()
            },
            "awareness_dim": int(awareness.shape[-1]),
            "representation_type": metadata.get("representation_type") if metadata else None,
            "step_names": metadata.get("step_names", ["initial", "final"]) if metadata else ["initial", "final"],
            "train_indices": train_idx.tolist(),
            "valid_indices": val_idx.tolist(),
            "metadata": metadata or {},
        },
        output / "mhad.pt",
    )

    return {
        "train_accuracy": classifier_metrics["train"]["acc"],
        "train_auroc": classifier_metrics["train"]["auc"],
        "val_accuracy": classifier_metrics["valid"]["acc"],
        "val_auroc": classifier_metrics["valid"]["auc"],
        "awareness_dim": int(awareness.shape[-1]),
        "selected_initial_layers": selected_layers[0],
        "selected_final_layers": selected_layers[1],
    }


def train_mhad(
    feature_path: str | Path,
    output_dir: str | Path,
    config: MHADConfig,
    device: str = "cpu",
) -> dict[str, Any]:
    payload = torch.load(feature_path, map_location="cpu")
    features = payload["features"].float()
    labels = payload["labels"].long()
    if features.dim() != 4 or features.shape[1] != 2:
        raise ValueError("MHAD features must have shape [N, 2, L, H]")

    train_idx, val_idx = _split_indices(features.shape[0], config.val_fraction, config.seed)
    return _train_mhad_core(
        train_features=features[train_idx],
        train_labels=labels[train_idx],
        valid_features=features[val_idx],
        valid_labels=labels[val_idx],
        output_dir=output_dir,
        config=config,
        device=device,
        metadata={
            "representation_type": payload.get("representation_type"),
            "step_names": payload.get("step_names", ["initial", "final"]),
            "source": "feature_path",
            "feature_path": str(feature_path),
        },
    )


def train_mhad_from_splits(
    train_first: Any,
    train_last: Any,
    train_labels: Any,
    valid_first: Any,
    valid_last: Any,
    valid_labels: Any,
    output_dir: str | Path,
    config: MHADConfig,
    device: str = "cpu",
    representation_type: str = "layer_output",
    step_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    return _train_mhad_core(
        train_features=_stack_first_last(train_first, train_last),
        train_labels=_to_tensor(train_labels, dtype=torch.long),
        valid_features=_stack_first_last(valid_first, valid_last),
        valid_labels=_to_tensor(valid_labels, dtype=torch.long),
        output_dir=output_dir,
        config=config,
        device=device,
        metadata={
            "representation_type": representation_type,
            "step_names": step_names or ["first", "last"],
            "source": "pre_split_arrays",
        },
    )


def load_split(input_dir: str | Path, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_path = Path(input_dir)
    train = np.load(input_path / f"{tag}_train.npy")
    valid = np.load(input_path / f"{tag}_valid.npy")
    test = np.load(input_path / f"{tag}_test.npy")
    return train, valid, test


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


def load_mhad_classifier(model_path: str | Path, device: str = "cpu") -> tuple[MHADClassifier, dict[str, Any]]:
    payload = torch.load(model_path, map_location="cpu")
    config = payload["config"]
    model = MHADClassifier(
        input_dim=int(payload["awareness_dim"]),
        hidden_dim_1=int(config["classifier_hidden_dim_1"]),
        hidden_dim_2=int(config["classifier_hidden_dim_2"]),
        dropout=float(config["classifier_dropout"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def _deserialize_selected_neurons(raw: dict[str, list[int]]) -> dict[tuple[int, int], torch.Tensor]:
    selected: dict[tuple[int, int], torch.Tensor] = {}
    for key, values in raw.items():
        step_index, layer_index = (int(part) for part in key.split(":"))
        selected[(step_index, layer_index)] = torch.tensor(values, dtype=torch.long)
    return selected


def _predict_mhad_from_model_payload(
    model: nn.Module,
    model_payload: dict[str, Any],
    first: Any,
    last: Any,
    device: str,
    batch_size: int,
) -> torch.Tensor:
    features = _stack_first_last(first, last)
    awareness = _build_awareness_vectors(
        features=features,
        selected_layers={int(key): value for key, value in model_payload["selected_layers"].items()},
        selected_neurons=_deserialize_selected_neurons(model_payload["selected_neurons"]),
    )
    return _predict_proba(model, awareness, device=device, batch_size=batch_size)


def eval_models(
    test_first: Any,
    test_last: Any,
    test_labels: Any,
    model_path: str | Path,
    device: str = "cpu",
    batch_size: int = 4096,
) -> dict[str, Any]:
    labels = _to_tensor(test_labels, dtype=torch.long).float()
    model, payload = load_mhad_classifier(model_path, device=device)
    probs = _predict_mhad_from_model_payload(
        model=model,
        model_payload=payload,
        first=test_first,
        last=test_last,
        device=device,
        batch_size=batch_size,
    )
    metrics = _evaluate_proba(labels, probs)

    result = {
        "acc": metrics["acc"],
        "auc": metrics["auc"],
        "model_path": str(model_path),
        "representation_type": payload.get("representation_type"),
        "step_names": payload.get("step_names", ["first", "last"]),
    }

    del model, payload, probs, labels
    release_vram()

    return result
    
def measure_eval_time(
    test_first: Any,
    test_last: Any,
    test_labels: Any,
    model_path: str | Path,
    device: str = "cpu",
    batch_size: int = 4096,
) -> dict[str, Any]:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    test_metrics = eval_models(
        test_first=test_first,
        test_last=test_last,
        test_labels=test_labels,
        model_path=model_path,
        device=device,
        batch_size=batch_size,
    )

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    test_metrics["inference_time"] = elapsed
    test_metrics["num_samples"] = len(test_labels)
    test_metrics["time_per_sample"] = elapsed / len(test_labels)
    test_metrics["device"] = device
    return test_metrics


def mhad(
    input_dir: str | Path,
    models_dir: str | Path,
    tag: str,
    random_state: int = 42,
    skip_training_if_exists: bool = True,
) -> dict[str, Any]:

    input_path = Path(input_dir)
    models_dir = Path(models_dir)

    datasets = ["hallulens", "halueval2"]
    original_dataset = get_dataset_from_input_dir(input_path)

    base_out_dir = models_dir / tag
    base_out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_random_seed(random_state)
    train_config = MHADConfig(seed=random_state)

    results: dict[str, Any] = {}

    # =========================
    # 学習済みモデルがない representation だけ train / valid を読む
    # =========================
    train_out_root = base_out_dir / "trained_on" / original_dataset

    representation_info = {
        "attn_block": {
            "first_tag": "X_attn_block_first",
            "last_tag": "X_attn_block_last",
            "representation_type": "attention_output",
        },
        "hs": {
            "first_tag": "X_hs_first",
            "last_tag": "X_hs_last",
            "representation_type": "layer_output",
        },
        "ffn": {
            "first_tag": "X_ffn_first",
            "last_tag": "X_ffn_last",
            "representation_type": "ffn_output",
        },
    }

    _, _, _ = load_split(input_path, "Y")
    tr_y, va_y, _ = load_split(input_path, "Y")

    trained_models: dict[str, dict[str, Any]] = {}

    # =========================
    # 各 representation のモデルは元 dataset で1回だけ学習
    # ただし mhad.pt があれば学習をスキップして読み込む
    # =========================
    for name, info in representation_info.items():
        model_dir = train_out_root / name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "mhad.pt"

        if skip_training_if_exists and model_path.exists():
            print(f"[INFO] Found trained MHAD model. Skip training: {model_path}")

            train_metrics = load_train_mhad_metrics(model_path)

        else:
            print(f"[INFO] Trained MHAD model not found. Start training: {model_path}")

            tr_first, va_first, _ = load_split(input_path, info["first_tag"])
            tr_last, va_last, _ = load_split(input_path, info["last_tag"])

            train_metrics = train_mhad_from_splits(
                train_first=tr_first,
                train_last=tr_last,
                train_labels=tr_y,
                valid_first=va_first,
                valid_last=va_last,
                valid_labels=va_y,
                output_dir=model_dir,
                config=train_config,
                device=device,
                representation_type=info["representation_type"],
                step_names=["first", "last"],
            )

            del tr_first, va_first, tr_last, va_last
            release_vram()

        trained_models[name] = {
            "model_dir": model_dir,
            "model_path": model_path,
            "train_mhad": train_metrics,
            "representation_type": info["representation_type"],
        }

    del tr_y, va_y
    release_vram()

    # =========================
    # test だけ dataset を変えて評価
    # =========================
    for test_dataset in datasets:
        test_input_path = replace_dataset_from_split(input_path, test_dataset)

        if test_dataset == original_dataset:
            eval_type = "in_dataset"
        else:
            eval_type = "cross_dataset"

        eval_out_dir = base_out_dir / eval_type / test_dataset
        eval_out_dir.mkdir(parents=True, exist_ok=True)

        _, _, te_y = load_split(test_input_path, "Y")

        dataset_results: dict[str, Any] = {}

        for name, info in representation_info.items():
            model_info = trained_models[name]
            model_path = model_info["model_path"]

            if not Path(model_path).exists():
                raise FileNotFoundError(f"MHAD model not found: {model_path}")

            _, _, te_first = load_split(test_input_path, info["first_tag"])
            _, _, te_last = load_split(test_input_path, info["last_tag"])

            eval_results = {}

            if torch.cuda.is_available():
                eval_results["cuda"] = measure_eval_time(
                    test_first=te_first,
                    test_last=te_last,
                    test_labels=te_y,
                    model_path=model_path,
                    device="cuda",
                    batch_size=train_config.batch_size,
                )
            else:
                eval_results["cuda"] = None

            dataset_results[name] = {
                "train_mhad": model_info["train_mhad"],
                "eval_models": eval_results,
            }

            del te_first, te_last
            release_vram()

        with open(eval_out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(dataset_results, f, indent=2)

        results[f"{eval_type}/{test_dataset}"] = dataset_results

        del te_y, dataset_results
        release_vram()

    with open(base_out_dir / "results_all.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
