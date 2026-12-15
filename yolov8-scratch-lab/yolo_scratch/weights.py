"""Naming contract between the official ``model.{i}`` layers and the learner's attributes, and the loader."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn

IDX_TO_ATTR: dict[int, str] = {0: "stem", 1: "down1", 2: "c2f_p2", 3: "down2", 4: "c2f_p3",
    5: "down3", 6: "c2f_p4", 7: "down4", 8: "c2f_p5", 9: "sppf", 12: "td_c2f_p4",
    15: "td_c2f_p3", 16: "bu_down_p3", 18: "bu_c2f_p4", 19: "bu_down_p4", 21: "bu_c2f_p5"}  # fmt: skip
PARAM_FREE_IDX = (10, 11, 13, 14, 17, 20)  # Upsample / Concat: no state-dict keys
HEAD_IDX = 22
BACKBONE_ATTRS = [IDX_TO_ATTR[i] for i in range(10)]
NECK_ATTRS = [IDX_TO_ATTR[i] for i in (12, 15, 16, 18, 19, 21)]
ATTR_TO_IDX: dict[str, int] = {v: k for k, v in IDX_TO_ATTR.items()}

_KEY_RE = re.compile(r"^model\.(\d+)\.(.+)$")


def map_official_key(key: str) -> str | None:
    """Map an official state-dict key ``model.{i}.{rest}`` to the learner key ``{attr}.{rest}``.

    Returns ``None`` for the detection head (``i == 22``). Raises ``KeyError`` for keys that do not
    follow the ``model.{i}.`` pattern or that belong to a layer that should have no parameters.
    """
    m = _KEY_RE.match(key)
    if m is None:
        raise KeyError(f"unexpected official key {key!r}: expected 'model.<idx>.<rest>'")
    idx, rest = int(m.group(1)), m.group(2)
    if idx == HEAD_IDX:
        return None
    if idx in PARAM_FREE_IDX:
        raise KeyError(f"official key {key!r} belongs to layer {idx}, which should be parameter-free (Upsample/Concat)")
    if idx not in IDX_TO_ATTR:
        raise KeyError(f"official key {key!r}: layer {idx} is not part of the naming contract")
    return f"{IDX_TO_ATTR[idx]}.{rest}"


def official_backbone_neck_state_dict(official: nn.Module) -> dict[str, torch.Tensor]:
    """State dict of official layers 0-21 renamed to the learner's attributes (floats as float32).

    BN running stats and ``num_batches_tracked`` are included.
    """
    mapped: dict[str, torch.Tensor] = {}
    for key, value in official.state_dict().items():
        new = map_official_key(key)
        if new is None:
            continue
        value = value.detach().clone()
        mapped[new] = value.float() if value.is_floating_point() else value
    return mapped


def _resolve_official(ckpt: str | Path | nn.Module) -> nn.Module:
    if isinstance(ckpt, nn.Module):
        return ckpt
    from yolo_scratch.official import load_official  # lazy: avoids importing ultralytics needlessly

    return load_official(ckpt)


def _table(title: str, rows: list[tuple[str, ...]], header: tuple[str, ...]) -> str:
    if not rows:
        return f"{title}: none"
    widths = [max(len(header[c]), *(len(r[c]) for r in rows)) for c in range(len(header))]
    line = "  ".join(h.ljust(w) for h, w in zip(header, widths))
    out = [f"{title} ({len(rows)}):", "  " + line, "  " + "-" * len(line)]
    out += ["  " + "  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def _hints(missing: list[str], unexpected: list[str], mismatched: list[tuple[str, ...]]) -> list[str]:
    hints = []
    if any(k.endswith("conv.bias") for k in missing):
        hints.append("a `conv.bias` key is missing from the checkpoint → is the conv bias disabled?")
    if any(".m.0." in k for k in unexpected):
        hints.append("keys under `.m.0.` not found → is `m` an `nn.ModuleList`?")
    if mismatched:
        hints.append("shape mismatches usually mean a wrong width multiplier, hidden width or kernel size")
    hints.append("check the naming contract in the statement (yolo_scratch.weights.IDX_TO_ATTR)")
    return hints


def load_official_weights(model: nn.Module, ckpt: str | Path | nn.Module, verbose: bool = True) -> None:
    """Copy the official backbone+neck weights (layers 0-21) into ``model``.

    Prints a report of missing / unexpected keys and shape mismatches, then calls
    ``model.load_state_dict(mapped, strict=True)``. Raises ``RuntimeError`` if the key sets or shapes
    differ. It deliberately does NOT copy BatchNorm ``eps``/``momentum`` and does NOT call ``.eval()``.
    """
    official = _resolve_official(ckpt)
    mapped = official_backbone_neck_state_dict(official)
    own = model.state_dict()

    missing = sorted(set(own) - set(mapped))  # in the model, not in the checkpoint
    unexpected = sorted(set(mapped) - set(own))  # in the checkpoint, not in the model
    mismatched = [
        (k, str(tuple(mapped[k].shape)), str(tuple(own[k].shape)))
        for k in sorted(set(own) & set(mapped))
        if mapped[k].shape != own[k].shape
    ]
    ok = not (missing or unexpected or mismatched)

    if verbose or not ok:
        report = [
            f"load_official_weights: {len(mapped)} checkpoint tensors, {len(own)} model tensors",
            _table("missing keys (in your model, not in the checkpoint)", [(k,) for k in missing], ("key",)),
            _table("unexpected keys (in the checkpoint, not in your model)", [(k,) for k in unexpected], ("key",)),
            _table("shape mismatches", mismatched, ("key", "checkpoint", "your model")),
        ]
        if not ok:
            report += ["hints:"] + [f"  - {h}" for h in _hints(missing, unexpected, mismatched)]
        print("\n".join(report))

    if mismatched:
        listing = "\n".join(f"  {k}: checkpoint {a} vs model {b}" for k, a, b in mismatched)
        raise RuntimeError(f"shape mismatch for {len(mismatched)} tensor(s):\n{listing}")
    if missing or unexpected:
        raise RuntimeError(
            f"state-dict keys differ: {len(missing)} missing, {len(unexpected)} unexpected "
            f"(first missing: {missing[:3]}, first unexpected: {unexpected[:3]}). See the report above."
        )
    model.load_state_dict(mapped, strict=True)
    if verbose:
        print(f"loaded {len(mapped)} tensors into {type(model).__name__} (strict=True)")
