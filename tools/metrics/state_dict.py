"""Checkpoint unwrapping shared by the metric encoders.

The Uni3D and ULIP releases are both training checkpoints: the weights sit under
a container key and carry a distributed-training prefix. Both are discovered
rather than hardcoded, so a layout change surfaces as a clear error instead of
silently loading nothing.
"""

import torch

CONTAINER_KEYS = ("state_dict", "module", "model")


def extract_state_dict(
    checkpoint: dict,
    reference_keys: set[str]) -> dict[str, torch.Tensor]:
  """Unwrap ``checkpoint`` down to a state dict matching ``reference_keys``."""
  state = checkpoint
  for key in CONTAINER_KEYS:
    if isinstance(state, dict) and key in state and isinstance(state[key], dict):
      state = state[key]
      break

  if not isinstance(state, dict) or not state:
    raise ValueError("Checkpoint does not contain a state dict.")
  if reference_keys & set(state):
    return state

  prefixes = {key.split(".", 1)[0] + "." for key in state if "." in key}
  for prefix in sorted(prefixes, key=len, reverse=True):
    stripped = {
        key.removeprefix(prefix): value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if reference_keys & set(stripped):
      return stripped

  raise ValueError(
      f"Unrecognized checkpoint layout; first keys: {sorted(state)[:5]}")
