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


def initialize_phone69_weights(model, initial):
    """Initialize an offline experiment from verified weights, with a fresh optimizer."""
    from hashlib import sha256
    import torch

    if set(initial) != {"path", "sha256"} or not initial["sha256"]:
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
    segment = expected.pop("segment_attention", {})
    if not expected or expected != checkpoint.get("offline_native_definition"):
        raise ValueError("Initial weights must match the dense offline encoder and Gate configuration")
    state = checkpoint["state_dict"]
    metadata = {"path": str(path), "sha256": digest.hexdigest(), "source_step": checkpoint["global_step"]}
    if segment.get("method") == "peak_centers":
        # Dense weights supply the entire backbone, including the L1 compressor.
        # Only the per-layer peak selectors keep their seeded initialization.
        fresh = {name: value for name, value in model.state_dict().items()
                 if ".self_attn.center_gate." in name}
        if not fresh or fresh.keys() & state.keys():
            raise ValueError("Expected new attention gates and a dense source without gate weights")
        state.update(fresh)
        metadata["new_center_gate_parameters"] = sum(value.numel() for value in fresh.values())
    model.load_state_dict(state, strict=True)
    return metadata
