"""Explicit offline compression stages, including Mel-input compression.

Layer 0 defaults to preprocessed Mel. Projected Gate7 acts after the input linear layer.
Positive layer numbers refer to the global Conformer layer numbering.
"""

from copy import deepcopy
from typing import Any, Dict, List

import torch

from conformer_rnnt.compression.detectors import build_detector
from conformer_rnnt.compression.coverage_gate import CoverageGate, ExtremaFrames
from conformer_rnnt.compression.natural import NaturalPeakCompression
from conformer_rnnt.compression.projected_gate import ProjectedGate7


def normalize_compression_stages(stages: List[dict], num_layers: int, *, allow_empty=False) -> List[dict]:
    """Reject ambiguous or unsupported stage recipes instead of ignoring them."""
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("Staged compression requires a positive integer model.num_layers")
    if not isinstance(stages, list) or (not stages and not allow_empty):
        raise ValueError("compression.stages must be a non-empty list")
    allowed = {
        "after_layer", "detector", "mixer", "window_size",
        "weight_predictor_mode", "neighborhood_radius",
    }
    normalized = []
    previous = -1
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) - allowed - {"placement"}:
            raise ValueError("Unknown compression stage options; rate/context controls are unsupported")
        layer = stage.get("after_layer")
        if type(layer) is not int or not 0 <= layer < num_layers:
            raise ValueError("after_layer must be 0 (Mel input) or an interior global layer")
        if layer <= previous:
            raise ValueError("Compression stages must have unique, increasing after_layer values")
        previous = layer
        mixer = stage.get("mixer")
        if "placement" in stage or (isinstance(mixer, dict) and mixer.get("type") == "dual_head_gate7"):
            if layer != 0 or stage.get("placement") != "after_projection":
                raise ValueError("Projected Gate7 requires after_layer: 0 and placement: after_projection")
            if (set(stage) != {"after_layer", "placement", "detector", "window_size", "mixer"}
                    or stage["detector"] != {"type": "cosine_diff"} or stage["window_size"] != 7
                    or not isinstance(mixer, dict) or mixer.get("type") != "dual_head_gate7"
                    or set(mixer) != {"type", "hidden_dim", "head_dim", "candidate_fraction"}
                    or any(type(mixer[k]) is not int or mixer[k] < 1 for k in ("hidden_dim", "head_dim"))
                    or type(mixer["candidate_fraction"]) not in (int, float)
                    or not 0 < mixer["candidate_fraction"] <= 1):
                raise ValueError("Projected Gate7 requires cosine extrema, two heads and a valid candidate_fraction")
            normalized.append(deepcopy(stage))
            continue
        detector = deepcopy(stage.get("detector", {"type": "cosine_diff"}))
        mixer = deepcopy(stage.get("mixer", {"type": "learned"}))
        if isinstance(detector, dict) and detector.get("type") == "uniform":
            rate = detector.get("candidate_rate")
            if (set(detector) - {"type", "candidate_rate", "preprocess"}
                    or detector.get("preprocess", "none") != "none"
                    or type(rate) not in (int, float) or not 0 < rate <= 1
                    or not isinstance(mixer, dict) or mixer.get("type") != "coverage_gate"):
                raise ValueError("Uniform candidates require coverage_gate and candidate_rate in (0, 1]")
        elif isinstance(detector, dict) and detector.get("type") == "cosine_diff_threshold":
            build_detector(detector)  # Validate and preserve the calibrated thresholds in checkpoints.
        elif (not isinstance(detector, dict)
                or set(detector) - {"type", "preprocess"}
                or detector.get("type") not in (
                    "cosine_diff", "cosine_diff_peaks_only", "cosine_context3_extrema", "cosine_context3_peaks",
                )
                or detector.get("preprocess", "none") != "none"):
            raise ValueError("Placement experiments require an unsmoothed cosine distance detector")
        if isinstance(mixer, dict) and mixer.get("type") == "weighted7":
            if (layer == 0 or detector["type"] != "cosine_diff" or stage.get("window_size") != 7
                    or stage.get("weight_predictor_mode") != "frames_and_distances"
                    or stage.get("neighborhood_radius", 0) != 0
                    or set(mixer) != {"type", "hidden_dim", "weight_head_dim"}
                    or any(type(mixer[k]) is not int or mixer[k] < 1 for k in ("hidden_dim", "weight_head_dim"))):
                raise ValueError("weighted7 requires encoder extrema, a seven-frame trunk and only a weight head")
            normalized.append({
                "after_layer": layer, "detector": {**detector, "preprocess": "none"},
                "mixer": mixer, "window_size": 7, "weight_predictor_mode": "frames_and_distances",
                "neighborhood_radius": 0,
            })
            continue
        if isinstance(mixer, dict) and mixer.get("type") == "coverage_gate":
            fraction = mixer.get("candidate_fraction")
            if "dual_head" in mixer:
                dims = mixer["dual_head"]
                if (not isinstance(dims, dict)
                        or set(dims) != {"hidden_dim", "weight_head_dim", "score_head_dim"}
                        or any(type(value) is not int or value < 1 for value in dims.values())):
                    raise ValueError("Coverage gate dual_head requires positive integer trunk and head widths")
            if (set(mixer) - {"type", "candidate_fraction", "dual_head"}
                    or type(fraction) not in (int, float) or not 0 < fraction <= 1
                    or detector["type"] not in ("cosine_diff", "uniform") or stage.get("window_size") != 7
                    or stage.get("weight_predictor_mode") != "frames_and_distances"
                    or stage.get("neighborhood_radius", 0) != 0):
                raise ValueError("Coverage gate requires seven frames, cosine or uniform candidates and a fraction")
            normalized.append({
                "after_layer": layer, "detector": {**detector, "preprocess": "none"},
                "mixer": mixer, "window_size": 7, "weight_predictor_mode": "frames_and_distances",
                "neighborhood_radius": 0,
            })
            continue
        if (not isinstance(mixer, dict) or mixer.get("type") not in ("learned", "hard")
                or set(mixer) - {"type", "input_normalization", "routing"}):
            raise ValueError("Placement stages support learned five_frames or hard frame retention")
        if "input_normalization" in mixer:
            norm = mixer["input_normalization"]
            if mixer["type"] != "learned" or norm not in ("none", "layer_norm"):
                raise ValueError("Placement input normalization requires a learned mixer and none or layer_norm")
            if norm == "none":
                del mixer["input_normalization"]
        if "routing" in mixer:
            routing = mixer["routing"]
            if mixer["type"] != "learned" or routing not in ("shared", "extrema_type"):
                raise ValueError("Placement routing requires a learned mixer and shared or extrema_type")
            if routing == "extrema_type" and detector["type"] not in (
                "cosine_diff", "cosine_context3_extrema", "cosine_context3_peaks",
            ):
                raise ValueError("Extrema-type routing requires a cosine peak/valley detector")
            if routing == "shared":
                del mixer["routing"]
        radius = stage.get("neighborhood_radius", 0)
        if type(radius) is not int or radius < 0:
            raise ValueError("neighborhood_radius must be a non-negative integer")
        if radius and mixer["type"] != "hard":
            raise ValueError("Neighborhood retention keeps original frames and requires the hard mixer")
        if mixer["type"] == "hard":
            if "window_size" in stage or "weight_predictor_mode" in stage:
                raise ValueError("Hard retention has no fusion window or weight predictor")
            learned_options = {}
        else:
            if stage.get("window_size", 5) != 5 or stage.get("weight_predictor_mode", "five_frames") != "five_frames":
                raise ValueError("Placement experiments use a five-frame, frame-input weight predictor")
            learned_options = {"window_size": 5, "weight_predictor_mode": "five_frames"}
        normalized.append({
            "after_layer": layer,
            "detector": {**detector, "preprocess": "none"},
            "mixer": mixer,
            "neighborhood_radius": radius,
            **learned_options,
        })
    return normalized


def placement_options_from_config(model_config: Dict[str, Any]) -> Dict[str, Any]:
    """Share placement parsing between the standalone and Lightning factories."""
    compression = model_config.get("compression", {})
    if "segment_attention" in model_config and not isinstance(model_config["segment_attention"], dict):
        raise ValueError("segment_attention must be a mapping")
    if "stages" not in compression:
        if "num_layers" in model_config:
            raise ValueError("model.num_layers is only used with explicit compression.stages")
        if "segment_attention" in model_config:
            return {"segment_attention": model_config["segment_attention"]}
        return {}
    if model_config.get("sequence_mode") != "offline":
        raise ValueError("compression.stages requires sequence_mode: offline")
    if set(compression) - {"stages", "execution_backend"}:
        raise ValueError("compression.stages cannot be mixed with single-stage/rate/context options")
    if compression.get("execution_backend", "reference") not in ("reference", "batched"):
        raise ValueError("Unknown compression execution backend")
    if any(key in model_config for key in (
        "num_layers_block1", "num_layers_block2", "left_context_length", "right_context_length",
    )):
        raise ValueError("Staged recipes use model.num_layers and global positions, without context/block splits")
    num_layers = model_config.get("num_layers")
    return {
        **({"segment_attention": model_config["segment_attention"]} if "segment_attention" in model_config else {}),
        "encoder_num_layers": num_layers,
        "compression_stages": normalize_compression_stages(
            compression["stages"], num_layers,
            allow_empty=model_config.get("segment_attention") == {"method": "extrema"}
            and model_config.get("time_reduction_stride") == 1,
        ),
    }


class CompressionSchedule(torch.nn.Module):
    """Own trainable modules and expose per-stage observed lengths to the runner."""

    def __init__(
        self, stages: List[dict], num_layers: int, input_dim: int, hidden_dim: int,
        *, execution_backend: str = "reference", allow_empty: bool = False,
    ):
        super().__init__()
        if execution_backend not in ("reference", "batched"):
            raise ValueError(f"Unknown compression execution backend: {execution_backend}")
        self._execution_backend = execution_backend
        self.device_padded = False
        self.definitions = []
        modules = []
        for stage in normalize_compression_stages(stages, num_layers, allow_empty=allow_empty):
            if stage.get("placement") == "after_projection":
                mixer = stage["mixer"]
                self.definitions.append({**stage, "feature_dim": hidden_dim, "input_domain": "projected_mel"})
                modules.append(ProjectedGate7(
                    hidden_dim, mixer["hidden_dim"], mixer["head_dim"], mixer["candidate_fraction"],
                ))
                continue
            dim = input_dim if stage["after_layer"] == 0 else hidden_dim
            self.definitions.append({
                **stage, "feature_dim": dim,
                "input_domain": "model_mel_input" if stage["after_layer"] == 0 else "encoder",
            })
            if stage["mixer"]["type"] == "coverage_gate":
                mixer = stage["mixer"]
                modules.append(CoverageGate(
                    dim, mixer["candidate_fraction"], dual_head=mixer.get("dual_head"),
                    uniform_rate=stage["detector"].get("candidate_rate"),
                    batched_plan=execution_backend == "batched",
                ))
                continue
            if stage["mixer"]["type"] == "weighted7":
                weights = {k: v for k, v in stage["mixer"].items() if k != "type"}
                modules.append(ExtremaFrames(dim, weights=weights))
                continue
            if (execution_backend == "batched" and stage["after_layer"] > 0
                    and stage["detector"]["type"] == "cosine_diff"
                    and stage["mixer"]["type"] == "hard" and not stage["neighborhood_radius"]):
                modules.append(ExtremaFrames(dim))
                continue
            modules.append(NaturalPeakCompression(
                detector=stage["detector"], mixer=stage["mixer"], feature_dim=dim,
                window_size=stage.get("window_size", 5),
                weight_predictor_mode=stage.get("weight_predictor_mode", "five_frames"),
                neighborhood_radius=stage["neighborhood_radius"],
                execution_backend=execution_backend,
            ))
        self.stages = torch.nn.ModuleList(modules)
        self.has_gate = any(isinstance(stage, (CoverageGate, ProjectedGate7)) for stage in modules)
        self.has_packed_extrema = any(isinstance(stage, ExtremaFrames) for stage in modules)
        self.after_projection = any(stage.get("placement") == "after_projection" for stage in self.definitions)
        self._index = {stage["after_layer"]: i for i, stage in enumerate(self.definitions)}
        self.last_lengths = None
        # Opt-in index traces are observations, never an input to the selector.
        self.record_indices = False
        self.last_indices = None

    @property
    def execution_backend(self) -> str:
        """Backend chosen for all stages at construction time."""
        return self._execution_backend

    def start_batch(self, lengths, *, device_padded=False, defer_input_lengths=False):
        self.device_padded = device_padded
        sizes = lengths if device_padded or defer_input_lengths else lengths.tolist()
        self.last_lengths = {"input": sizes, "stages": []}
        self.last_indices = [] if self.record_indices else None

    def at_layer(self, layer, frames, lengths, *, return_positions=False):
        if return_positions and (layer != 0 or not self.after_projection):
            raise ValueError("Original frame positions require projected Gate7")
        if layer not in self._index:
            return frames, lengths
        index = self._index[layer]
        module = self.stages[index]
        module.record_indices = self.record_indices
        if return_positions:
            result = module(frames, lengths, device_padded=self.device_padded, return_positions=True)
        elif self.device_padded:
            result = module(frames, lengths, device_padded=True)
        else:
            result = module(frames, lengths)
        self.last_lengths["stages"].append({
            "after_layer": layer,
            "input_domain": self.definitions[index]["input_domain"],
            "input": module.last_lengths["input"],
            "candidates": module.last_candidate_lengths,
            "output": module.last_lengths["output"],
        })
        if isinstance(module, (CoverageGate, ProjectedGate7)):
            self.last_lengths["stages"][-1]["protected"] = module.last_anchor_lengths
        if self.record_indices:
            self.last_indices.append({"after_layer": layer, **module.last_indices})
        return result
