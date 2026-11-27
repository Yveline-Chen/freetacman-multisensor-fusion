"""Temporal fusion models over frozen, cached visual and tactile features.

The EmbraceNet fusion operation is imported from the unmodified official source.
Every model returns an explicit validity mask so a missing sole input is N/A.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


MAIN_METHODS = ("v", "t", "s", "late", "concat", "embrace", "gated")
ABLATION_METHODS = ("equal", "gated_no_quality", "gated_no_dropout", "vt")
ALL_METHODS = MAIN_METHODS + ABLATION_METHODS
DIAGNOSTIC_METHODS = ("v_first_frame",)
SUPPORTED_METHODS = ALL_METHODS + DIAGNOSTIC_METHODS
MODALITY_NAMES = ("v", "t", "s")
INPUT_DIMS = (512, 1024, 7)
QUALITY_DIM = 5


def official_embracenet_class():
    path = Path(__file__).resolve().parents[2] / "third_party" / "embracenet" / "embracenet_pytorch" / "embracenet.py"
    if not path.is_file():
        raise FileNotFoundError(f"The pinned official EmbraceNet module is missing: {path}")
    spec = importlib.util.spec_from_file_location("freetacman_official_embracenet", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.EmbraceNet


def active_modalities(method: str) -> tuple[int, ...]:
    if method == "v_first_frame":
        return (0,)
    if method in MODALITY_NAMES:
        return (MODALITY_NAMES.index(method),)
    if method == "vt":
        return (0, 1)
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {ALL_METHODS}")
    return (0, 1, 2)


def normalized_mask(mask: Tensor) -> Tensor:
    values = mask.to(torch.float32)
    return values / values.sum(dim=-1, keepdim=True).clamp_min(1.0)


class TemporalHead(nn.Module):
    def __init__(self, projection_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.gru = nn.GRU(projection_dim, hidden_dim, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, sequence: Tensor) -> Tensor:
        _, hidden = self.gru(sequence)
        return self.classifier(hidden[-1])


class FusionClassifier(nn.Module):
    """A common projection/GRU backbone with a declared fusion operation."""

    def __init__(self, method: str, num_classes: int = 8, projection_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        if method == "late":
            raise ValueError("Late fusion must be built from separately selected unimodal checkpoints")
        self.method = method
        self.num_classes = int(num_classes)
        self.projection_dim = int(projection_dim)
        self.hidden_dim = int(hidden_dim)
        self.active = active_modalities(method)
        self.projections = nn.ModuleDict({MODALITY_NAMES[i]: nn.Sequential(nn.Linear(INPUT_DIMS[i], projection_dim), nn.GELU(), nn.LayerNorm(projection_dim)) for i in self.active})
        self.head = TemporalHead(projection_dim, hidden_dim, num_classes)
        if method == "concat":
            self.concat_projection = nn.Sequential(nn.Linear(3 * projection_dim + 3 * QUALITY_DIM + 3, projection_dim), nn.GELU(), nn.LayerNorm(projection_dim))
        if method in ("gated", "gated_no_quality", "gated_no_dropout", "vt"):
            gate_input_dim = projection_dim if method == "gated_no_quality" else projection_dim + QUALITY_DIM
            self.gate = nn.Sequential(nn.Linear(gate_input_dim, 64), nn.GELU(), nn.Linear(64, 1))
        if method == "embrace":
            self.embrace = official_embracenet_class()(device=torch.device("cpu"), input_size_list=[projection_dim] * 3, embracement_size=projection_dim, bypass_docking=True)

    @property
    def weight_kind(self) -> str:
        if self.method in (*MODALITY_NAMES, "v_first_frame"):
            return "single_modality_indicator"
        if self.method == "concat":
            return "not_defined"
        if self.method == "embrace":
            return "official_sampling_probability"
        if self.method == "equal":
            return "fixed_feature_weight"
        return "learned_feature_gate"

    def config(self) -> dict[str, Any]:
        return {"method": self.method, "num_classes": self.num_classes, "projection_dim": self.projection_dim, "hidden_dim": self.hidden_dim}

    def encode_inputs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        if self.method == "v_first_frame":
            batch = {key: value[:, :1] for key, value in batch.items()}
        available = batch["available"].bool().clone()
        if available.ndim != 3 or available.shape[-1] != 3:
            raise ValueError("Availability must have shape [batch, time, 3]")
        for index in set(range(3)).difference(self.active):
            available[..., index] = False
        quality = batch["quality"]
        if tuple(quality.shape) != (*available.shape, QUALITY_DIM):
            raise ValueError("Observed quality must have shape [batch, time, 3, 5]")
        quality = torch.where(available[..., None], quality, torch.zeros_like(quality))
        embeddings = []
        for index, key in enumerate(MODALITY_NAMES):
            if index in self.active:
                values = batch[key]
                if tuple(values.shape[:2]) != tuple(available.shape[:2]) or values.shape[-1] != INPUT_DIMS[index]:
                    raise ValueError(f"{key} has incompatible shape {tuple(values.shape)}")
                safe_values = torch.where(available[..., index, None], values, torch.zeros_like(values))
                projected = self.projections[key](safe_values)
                projected = torch.where(available[..., index, None], projected, torch.zeros_like(projected))
            else:
                projected = quality.new_zeros(*available.shape[:2], self.projection_dim)
            embeddings.append(projected)
        stacked = torch.stack(embeddings, dim=2)
        return stacked, quality, available

    def fuse_embeddings(self, stacked: Tensor, quality: Tensor, available: Tensor) -> tuple[Tensor, Tensor | None]:
        weights: Tensor | None
        if self.method in (*MODALITY_NAMES, "v_first_frame", "equal"):
            weights = normalized_mask(available)
            fused = (stacked * weights[..., None]).sum(dim=2)
        elif self.method == "concat":
            values = torch.cat([stacked.flatten(start_dim=2), quality.flatten(start_dim=2), available.to(quality.dtype)], dim=-1)
            fused = self.concat_projection(values)
            weights = None
        elif self.method == "embrace":
            weights = normalized_mask(available)
            flat_available = available.reshape(-1, 3)
            has_input = flat_available.any(dim=-1)
            flat_embeddings = [stacked[..., index, :].reshape(-1, self.projection_dim) for index in range(3)]
            flat_fused = stacked.new_zeros(flat_available.shape[0], self.projection_dim)
            if has_input.any():
                self.embrace.device = stacked.device
                flat_fused[has_input] = self.embrace(input_list=[value[has_input] for value in flat_embeddings], availabilities=flat_available[has_input], selection_probabilities=weights.reshape(-1, 3)[has_input])
            fused = flat_fused.reshape(*available.shape[:2], self.projection_dim)
        else:
            gate_input = stacked if self.method == "gated_no_quality" else torch.cat([stacked, quality], dim=-1)
            scores = self.gate(gate_input).squeeze(-1).masked_fill(~available, -1e9)
            weights = torch.softmax(scores, dim=-1) * available.to(scores.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            fused = (stacked * weights[..., None]).sum(dim=2)
        timestep_valid = available.any(dim=-1)
        fused = torch.where(timestep_valid[..., None], fused, torch.zeros_like(fused))
        return fused, weights

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor | None]:
        stacked, quality, available = self.encode_inputs(batch)
        fused, weights = self.fuse_embeddings(stacked, quality, available)
        timestep_valid = available.any(dim=-1)
        valid = timestep_valid.any(dim=-1)
        return {"logits": self.head(fused), "weights": weights, "valid": valid, "effective_available": available}


class LateFusionClassifier(nn.Module):
    """Equal-probability ensemble of independently selected V, T and S models."""

    def __init__(self, num_classes: int = 8, projection_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.method = "late"
        self.num_classes = num_classes
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.active = (0, 1, 2)
        self.branches = nn.ModuleDict({key: FusionClassifier(key, num_classes, projection_dim, hidden_dim) for key in MODALITY_NAMES})

    @property
    def weight_kind(self) -> str:
        return "equal_probability_vote"

    def config(self) -> dict[str, Any]:
        return {"method": "late", "num_classes": self.num_classes, "projection_dim": self.projection_dim, "hidden_dim": self.hidden_dim}

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        results = [self.branches[key](batch) for key in MODALITY_NAMES]
        branch_valid = torch.stack([result["valid"] for result in results], dim=-1)
        vote_weights = normalized_mask(branch_valid)
        probabilities = torch.stack([torch.softmax(result["logits"], dim=-1) for result in results], dim=-1)
        probabilities = (probabilities * vote_weights[:, None, :]).sum(dim=-1)
        weights = vote_weights[:, None, :].expand(-1, batch["available"].shape[1], -1)
        return {"logits": probabilities.clamp_min(1e-12).log(), "weights": weights, "valid": branch_valid.any(dim=-1), "effective_available": batch["available"].bool()}


def build_model(config: dict[str, Any]) -> nn.Module:
    values = dict(config)
    if values.pop("method") == "late":
        return LateFusionClassifier(**values)
    return FusionClassifier(**config)


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {"total": sum(parameter.numel() for parameter in model.parameters()), "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)}
