"""Check full checkpoint eligibility when a phone-token batch budget changes."""

from pathlib import Path


def phone69_resume_metadata(checkpoint, batch_budget, expected_definition=None):
    if not checkpoint.get('optimizer_states') or not checkpoint.get('lr_schedulers'):
        raise ValueError('Resume requires optimizer and scheduler state')
    if expected_definition is not None and checkpoint.get('offline_native_definition') != expected_definition:
        raise ValueError('Checkpoint does not match the configured offline compression stages')
    old_budget = checkpoint.get('hyper_parameters', {}).get('max_token_limit')
    if old_budget is None:
        raise ValueError('Checkpoint does not record its batch budget')
    progress = checkpoint['loops']['fit_loop']['epoch_progress']['current']
    at_boundary = progress['ready'] == progress['completed']
    if old_budget != batch_budget and not at_boundary:
        raise ValueError('Changing batch budget requires a completed epoch boundary')
    return {
        'previous_max_token_limit': old_budget,
        'resume_global_step': checkpoint['global_step'],
        'resume_completed_epochs': progress['completed'],
        'resume_at_epoch_boundary': at_boundary,
    }


def select_phone69_resume_checkpoint(paths, batch_budget, expected_definition=None):
    import torch

    candidates = sorted({Path(path) for path in paths}, key=lambda path: path.stat().st_mtime, reverse=True)
    errors = []
    for path in candidates:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        try:
            metadata = phone69_resume_metadata(checkpoint, batch_budget, expected_definition)
        except ValueError as error:
            errors.append('{}: {}'.format(path, error))
            print('Skipping incompatible resume checkpoint: {}'.format(errors[-1]), flush=True)
            continue
        return str(path), metadata
    if candidates:
        raise ValueError('No safe resume checkpoint: ' + '; '.join(errors))
    return None, {}


def _widen_stride_ffns(checkpoint, target):
    """Relabel a two-block stride encoder and widen the hidden units of both FFNs per layer."""
    import torch

    source = checkpoint.get("offline_native_definition") or {}
    params = checkpoint.get("hyper_parameters", {})
    blocks = source.get("layers", [])
    depth = target.get("num_layers")
    old, new = source.get("ffn_dim"), target.get("ffn_dim")
    if (
        source.get("version") != 1 or target.get("version") != 2
        or source.get("sequence_mode") != "offline" or source.get("filter") != "none"
        or any(source.get(k) is not None for k in ("detector", "mixer", "segment_attention"))
        or target.get("compression_stages") != [] or target.get("layers") != [depth]
        or len(blocks) != 2 or sum(blocks) != depth
        or not isinstance(old, int) or not isinstance(new, int) or not 0 < old < new
        or any(source.get(k) != target[k] for k in (
            "sequence_mode", "tail_alignment", "stride", "input_projection", "encoding_dim", "num_heads",
        ))
        or any(params.get(k) != target[k] for k in ("input_dim", "depthwise_conv_kernel_size", "dropout"))
    ):
        raise ValueError("FFN widening requires matching offline stride encoders without compression stages")

    # Concatenate the two original Conformer blocks in execution order. Strict loading
    # below still checks all parameters and buffers, including the predictor and joiner.
    prefix = "model.transcriber."
    dst = prefix + "conformer_blocks.0.conformer_layers."
    state = dict(checkpoint["state_dict"])
    for block, offset in ((1, 0), (2, blocks[0])):
        src = f"{prefix}conformer{block}.conformer_layers."
        for name in list(state):
            if name.startswith(src):
                index, suffix = name[len(src):].split(".", 1)
                mapped = f"{dst}{offset + int(index)}.{suffix}"
                if not 0 <= int(index) < blocks[block - 1] or mapped in state:
                    raise ValueError("Invalid source Conformer layer numbering")
                state[mapped] = state.pop(name)

    # Repeated neurons have identical incoming weights and bias. Split their
    # outgoing columns equally to preserve each FFN's output in evaluation mode.
    index = torch.arange(new) % old
    multiplicity = index.bincount()[index]
    for layer in range(depth):
        for ffn in ("ffn1", "ffn2"):
            stem = f"{dst}{layer}.{ffn}.sequential."
            for suffix, axis in (("1.weight", 0), ("1.bias", 0), ("4.weight", 1)):
                key = stem + suffix
                if key not in state or state[key].size(axis) != old:
                    raise ValueError(f"Missing or incompatible source FFN tensor: {key}")
                value = state[key].index_select(axis, index)
                state[key] = value if axis == 0 else value / multiplicity.to(value.dtype)
    return state


def initialize_phone69_weights(model, initial):
    """Initialize an offline experiment from verified weights, with a fresh optimizer."""
    from hashlib import sha256
    import torch

    transform = initial.get("transform")
    if "transform" in initial and transform != "widen_stride_ffn":
        raise ValueError("Unknown Phone69 weight transform")
    if set(initial) - {"transform"} != {"path", "sha256"} or not initial["sha256"]:
        raise ValueError("initial_weights requires a checkpoint path and SHA-256")
    path = Path(initial["path"])
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
        if digest.hexdigest() != initial["sha256"]:
            raise ValueError("Initial checkpoint SHA-256 mismatch")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    model.validate_tokenizer_checkpoint(checkpoint)
    expected = dict(model.offline_native_definition or {})
    expected.pop("segment_attention", None)
    if transform == "widen_stride_ffn":
        state = _widen_stride_ffns(checkpoint, expected)
        model.load_state_dict(state, strict=True)
        return {
            **initial, "source_step": checkpoint["global_step"],
            "source_ffn_dim": checkpoint["offline_native_definition"]["ffn_dim"],
            "target_ffn_dim": expected["ffn_dim"],
        }
    if not expected or expected != checkpoint.get("offline_native_definition"):
        raise ValueError("Initial weights must match the dense offline encoder and Gate configuration")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {"path": str(path), "sha256": digest.hexdigest(), "source_step": checkpoint["global_step"]}
