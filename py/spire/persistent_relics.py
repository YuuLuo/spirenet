"""Verified cross-combat counter relics of STS2 v0.114.0.

Only counters that a player can meaningfully set up during combat are included.  In particular,
``INCENSE_BURNER``, ``SUNDIAL`` and ``INK_BOTTLE`` do not exist in this game version; the turn-
counter relics are ``HAPPY_FLOWER``, ``PENDULUM`` and ``POLLINOUS_CORE``.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .schema import ItemZone, RelicCol, RelicFlag, Table
from .vocab import Catalog, Vocab

# name -> (catalog var holding the threshold, verified fallback threshold)
PERSISTENT_RELIC_VARS: dict[str, tuple[str | None, int]] = {
    "PEN_NIB": (None, 10),
    "NUNCHAKU": ("Cards", 10),
    "HAPPY_FLOWER": ("Turns", 3),
    "FAKE_HAPPY_FLOWER": ("Turns", 5),
    "PENDULUM": ("Turns", 3),
    "POLLINOUS_CORE": ("Turns", 4),
    "IRON_CLUB": ("Cards", 4),
    "TUNING_FORK": ("Cards", 10),
    "JOSS_PAPER": ("ExhaustAmount", 5),
}


def build_persistent_relic_table(
    vocab: Vocab | None,
    catalog: Catalog | None = None,
    n_relics: int | None = None,
) -> NDArray[np.float32]:
    """Return trigger thresholds indexed by relic vocab id (zero = not a setup relic)."""
    if vocab is None or "relic" not in vocab.categories:
        return np.zeros(0 if n_relics is None else n_relics, np.float32)
    entries = vocab["relic"].entries
    rows = len(entries) if n_relics is None else int(n_relics)
    out = np.zeros(rows, np.float32)
    records = catalog.entries.get("relic", {}) if catalog is not None else {}
    for name, (var, fallback) in PERSISTENT_RELIC_VARS.items():
        rid = vocab["relic"].index.get(name, -1)
        if not 0 < rid < rows:
            continue
        threshold = fallback
        levels = records.get(rid)
        rec = levels if isinstance(levels, dict) else (levels[0] if isinstance(levels, list) and levels else None)
        if rec is not None and var is not None:
            value = (rec.get("vars") or {}).get(var, {}).get("base")
            if isinstance(value, (int, float)) and value >= 2:
                threshold = int(value)
        out[rid] = threshold
    return out


def persistent_relic_score(relics: NDArray[np.int32], thresholds: NDArray[np.float32]) -> float:
    """Sum capped at 2: one at threshold-1, half at threshold-2, zero otherwise."""
    if not len(relics) or not len(thresholds):
        return 0.0
    owned = relics[
        (relics[:, RelicCol.ZONE] == int(ItemZone.OWNED))
        & ((relics[:, RelicCol.FLAGS] & int(RelicFlag.USED_UP)) == 0)
    ]
    total = 0.0
    for rid, counter in owned[:, [RelicCol.RELIC_ID, RelicCol.COUNTER]].tolist():
        if 0 < rid < len(thresholds):
            threshold = int(thresholds[rid])
            if threshold >= 2 and counter == threshold - 1:
                total += 1.0
            elif threshold >= 3 and counter == threshold - 2:
                total += 0.5
    return min(total, 2.0)


def frame_persistent_relic_score(frame: object, thresholds: NDArray[np.float32]) -> float:
    """Public ``Table.RELICS`` setup score of one frame."""
    return persistent_relic_score(frame.table(Table.RELICS), thresholds)  # type: ignore[attr-defined]
