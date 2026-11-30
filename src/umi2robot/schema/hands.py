"""Which hands a source, recording or segment uses, and the per-hand layout of state and action.

State and action concatenate one 10-d block per hand, in the order of ``hands``:
``[TCP x, y, z (m), 6-D rotation (first two columns), opening (m)]``. Per-frame provenance
arrays (image reference, image offset, interpolation spans, command lineage) have one column
per hand. A single-hand segment keeps exactly the schema 0.3 layout.

``hands`` (a list) is declared by the source (``use_hands``) and recorded by the adapter in
``meta["hands"]``. The legacy single ``hand``/``use_hand`` keys are still read.
"""
from __future__ import annotations

import numpy as np

PER_HAND = 10                       # xyz, rot6d, opening


def normalize_hands(value) -> list[str]:
    """A hand name or a list of names -> a non-empty list of distinct names, order kept."""
    hands = [value] if isinstance(value, str) else list(value or [])
    if not hands or any(not isinstance(h, str) or not h.strip() for h in hands) or len(set(hands)) != len(hands):
        raise ValueError(f"hands must be a non-empty list of distinct hand names, got {value!r}")
    return hands


def selected_hands(*mappings, default=("right",)) -> list[str]:
    """The first declared hand list among ``mappings`` (``hands``/``use_hands``, then legacy ``hand``/``use_hand``)."""
    for m in mappings:
        if not m:
            continue
        for key in ("hands", "use_hands", "hand", "use_hand"):
            value = m.get(key)
            # A source's `hands` may be the hand -> device mapping, not the selection.
            if value and not isinstance(value, dict):
                return normalize_hands(value)
    return normalize_hands(list(default))


def source_hands(cfg) -> list[str]:
    """Hands a source config uses: ``use_hands``; else the hands its explicit ``streams`` cover;
    else the keys of its hand -> device map; else the right hand. Legacy ``use_hand`` is read last."""
    cfg = cfg or {}
    if cfg.get("use_hands"):
        return normalize_hands(cfg["use_hands"])
    if cfg.get("streams"):
        found = {n.split(".", 1)[1] for n in cfg["streams"] if "." in n}
        if found:
            return sorted(found, key=lambda h: (h != "left", h != "right", h))
    if cfg.get("use_hand"):
        return normalize_hands(cfg["use_hand"])
    if isinstance(cfg.get("hands"), dict) and cfg["hands"]:
        return list(cfg["hands"])
    return ["right"]


def hand_label(hands) -> str:
    """Stable text for IDs and manifests: ``right`` for one hand, ``left+right`` for two."""
    return "+".join(normalize_hands(hands))


def blocks(x, n_hands: int) -> np.ndarray:
    """``(..., 10H)`` -> ``(..., H, 10)``."""
    x = np.asarray(x)
    if x.shape[-1] != PER_HAND * n_hands:
        raise ValueError(f"Expected {PER_HAND * n_hands} values for {n_hands} hand(s), got {x.shape[-1]}")
    return x.reshape(*x.shape[:-1], n_hands, PER_HAND)


def unblocks(x) -> np.ndarray:
    """``(..., H, 10)`` -> ``(..., 10H)``."""
    x = np.asarray(x)
    return x.reshape(*x.shape[:-2], x.shape[-2] * x.shape[-1])


def per_frame(a, n_hands: int) -> np.ndarray:
    """A per-frame provenance array as ``(N, H)``; a single-hand ``(N,)`` array is accepted."""
    a = np.asarray(a)
    if a.ndim == 1 and n_hands == 1:
        return a.reshape(-1, 1)
    if a.ndim != 2 or a.shape[1] != n_hands:
        raise ValueError(f"Per-frame array must be (N, {n_hands}), got {a.shape}")
    return a
