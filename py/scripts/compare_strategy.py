#!/usr/bin/env python3
"""Paired A/B comparison of two ``spire.habit_eval`` output directories.

Uses only the Python standard library.  Win pairing is by ``(seed_id, lineup, ascension)``.
Gamelog relic counters are reconstructed from public decisions; if a log lacks the necessary
catalog or combat records, the corresponding metric is reported as unavailable, never invented.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

STRATEGY_CARDS = frozenset({
    "ASHEN_STRIKE", "BATTLE_TRANCE", "BLOODLETTING", "BRAND", "BURNING_PACT", "CINDER",
    "CORRUPTION", "DARK_EMBRACE", "DRUM_OF_BATTLE", "EVIL_EYE", "FEEL_NO_PAIN", "FIEND_FIRE",
    "FINESSE", "FLASH_OF_STEEL", "FORGOTTEN_RITUAL", "HAVOC", "HOWL_FROM_BEYOND", "MIDNIGHT",
    "OFFERING", "PACTS_END", "POMMEL_STRIKE", "PURITY", "SECOND_WIND", "SHRUG_IT_OFF", "STOKE",
    "THRASH", "TRUE_GRIT",
})
# name -> (threshold, counter kind).  v0.114.0 replacements for removed legacy relics.
PERSISTENT = {
    "PEN_NIB": (10, "attack"), "NUNCHAKU": (10, "attack"),
    "HAPPY_FLOWER": (3, "turn"), "FAKE_HAPPY_FLOWER": (5, "turn"),
    "PENDULUM": (3, "turn"), "POLLINOUS_CORE": (4, "turn"),
    "IRON_CLUB": (4, "card"), "TUNING_FORK": (10, "skill"), "JOSS_PAPER": (5, "exhaust"),
}


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def games(root: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    path = root / "games.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: expected a spire.habit_eval games.jsonl")
    out = {}
    for row in read_jsonl(path):
        key = (str(row.get("seed_id", row.get("seed"))), str(row.get("lineup", "")), int(row.get("ascension", 0)))
        out[key] = row
    return out


def is_win(row: dict[str, Any]) -> bool:
    return bool(row["win"]) if "win" in row else row.get("result") == "win"


def exact_mcnemar(improve: int, regress: int) -> float:
    """Exact two-sided sign-test p-value (McNemar with binomial(0.5) discordants)."""
    n = improve + regress
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(improve, regress) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def deck_stats(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    sizes = [int(row["act3_door_deck_size"]) for row in rows if row.get("act3_door_deck_size") is not None]
    return {
        "n": len(sizes),
        "median": statistics.median(sizes) if sizes else None,
        "le18_share": sum(size <= 18 for size in sizes) / len(sizes) if sizes else None,
    }


def offer_stats(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"offers": 0, "picks": 0})
    for row in rows:
        for event in row.get("card_reward_offers") or ():
            for card in event.get("cards") or ():
                stats[str(card)]["offers"] += 1
            picked = event.get("picked")
            if picked:
                stats[str(picked)]["picks"] += 1
    return stats


def offer_diff(base: dict[str, dict[str, int]], cand: dict[str, dict[str, int]], min_offers: int) -> list[dict[str, Any]]:
    rows = []
    for card in sorted(set(base) | set(cand)):
        b, c = base.get(card, {"offers": 0, "picks": 0}), cand.get(card, {"offers": 0, "picks": 0})
        if b["offers"] + c["offers"] < min_offers:
            continue
        br = b["picks"] / b["offers"] if b["offers"] else None
        cr = c["picks"] / c["offers"] if c["offers"] else None
        rows.append({
            "card": card, "base_offers": b["offers"], "cand_offers": c["offers"],
            "base_picks": b["picks"], "cand_picks": c["picks"],
            "base_pick_rate": br, "cand_pick_rate": cr,
            "pick_rate_diff": cr - br if br is not None and cr is not None else None,
            "strategy_card": card in STRATEGY_CARDS,
        })
    rows.sort(key=lambda row: (not row["strategy_card"], -abs(row["pick_rate_diff"] or -1), row["card"]))
    return rows


def catalog_card_types(root: Path) -> dict[str, str] | None:
    path = root / "host" / "vocab" / "catalog.json"
    vocab_path = root / "host" / "vocab" / "vocab.json"
    if not path.is_file() or not vocab_path.is_file():
        return None
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["categories"]["card"]
    entries = vocab["entries"] if isinstance(vocab, dict) else vocab
    catalog = json.loads(path.read_text(encoding="utf-8"))["categories"]["card"]
    return {entries[int(index)]: levels[0].get("type", "") for index, levels in catalog.items()
            if int(index) < len(entries) and levels}


def read_game(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return rows[0], rows[1:]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def gamelog_stats(root: Path, card_types: dict[str, str] | None) -> dict[str, Any]:
    directory = root / "gamelog"
    paths = sorted(directory.glob("*/*.jsonl.gz")) if directory.is_dir() else []
    turns: list[float] = []
    hp_loss: list[float] = []
    exhausted: list[float] = []
    max_played = 0
    relic_optimal = 0
    relic_owned = 0
    incomplete_relic_logs = 0
    for path in paths:
        _, records = read_game(path)
        combat_records = [(i, rec) for i, rec in enumerate(records) if rec.get("t") == "d" and "c" in rec]
        last_indices = {rec["c"].get("cmb"): i for i, rec in combat_records}
        first_indices: dict[Any, int] = {}
        for i, rec in combat_records:
            first_indices.setdefault(rec["c"].get("cmb"), i)
        combat_turns: dict[Any, int] = {}
        combat_exhaust: dict[Any, int] = {}
        totals = defaultdict(lambda: defaultdict(int))  # seat -> counter kind -> count
        baselines: dict[tuple[int, str], dict[str, int]] = {}
        owned: dict[int, set[str]] = defaultdict(set)
        for i, rec in enumerate(records):
            if rec.get("t") == "inv":
                seat = int(rec["seat"])
                current = set(rec.get("relics") or ())
                for relic in current - owned[seat]:
                    if relic in PERSISTENT:
                        baselines[(seat, relic)] = dict(totals[seat])
                owned[seat] = current
                continue
            if rec.get("t") != "d" or "c" not in rec:
                continue
            combat = rec["c"]
            cmb = combat.get("cmb")
            seat = int(rec["seat"])
            round_no = int(combat.get("round", 0))
            combat_turns[cmb] = max(combat_turns.get(cmb, 0), round_no)
            # Count turns globally; later turns replace (rather than add to) the current combat maximum.
            prior_turns = sum(value for key, value in combat_turns.items() if key != cmb)
            totals[seat]["turn"] = prior_turns + round_no
            seat_states = combat.get("seats") or []
            if seat < len(seat_states):
                totals[seat]["exhaust"] = int(seat_states[seat].get("exh", 0)) + sum(combat_exhaust.values())
            if i in first_indices.values():
                combat_exhaust.setdefault(cmb, 0)
            if i == last_indices.get(cmb):
                combat_exhaust[cmb] = sum(int(state.get("exh", 0)) for state in seat_states)
                for relic_seat, relics in owned.items():
                    for relic in relics & PERSISTENT.keys():
                        threshold, kind = PERSISTENT[relic]
                        baseline = baselines.get((relic_seat, relic), {}).get(kind, 0)
                        counter = max(0, totals[relic_seat][kind] - baseline) % threshold
                        relic_owned += 1
                        relic_optimal += counter == threshold - 1
            action = rec.get("a") or {}
            if action.get("verb") == "PLAY_CARD":
                card = (action.get("card") or {}).get("c")
                card_type = (card_types or {}).get(card)
                if card_type is None:
                    incomplete_relic_logs += 1
                totals[seat]["card"] += 1
                totals[seat]["attack"] += card_type == "Attack"
                totals[seat]["skill"] += card_type == "Skill"
            for state in seat_states:
                max_played = max(max_played, int(state.get("played", 0)))
        turns.extend(float(value) for value in combat_turns.values())
        exhausted.extend(float(value) for value in combat_exhaust.values())
        for cmb, last_i in last_indices.items():
            first = records[first_indices[cmb]]["c"].get("seats") or []
            last = records[last_i]["c"].get("seats") or []
            hp_loss.append(float(max(0, sum(int(s.get("hp", 0)) for s in first)
                                   - sum(int(s.get("hp", 0)) for s in last))))
    return {
        "games": len(paths),
        "persistent_relic_end_combat_optimal": relic_optimal,
        "persistent_relic_end_combat_owned": relic_owned,
        "persistent_relic_end_combat_optimal_rate": relic_optimal / relic_owned if relic_owned else None,
        "relic_counter_note": "reconstructed from public plays/turns/exhaust and inventory changes",
        "relic_counter_incomplete_actions": incomplete_relic_logs,
        "avg_combat_turns": mean(turns),
        "avg_combat_hp_loss": mean(hp_loss),
        "max_cards_played_single_turn": max_played,
        "avg_exhausted_cards_per_combat": mean(exhausted),
    }


def compare(base_dir: Path, cand_dir: Path, min_offers: int) -> dict[str, Any]:
    base, cand = games(base_dir), games(cand_dir)
    paired = sorted(set(base) & set(cand))
    improve = [key for key in paired if not is_win(base[key]) and is_win(cand[key])]
    regress = [key for key in paired if is_win(base[key]) and not is_win(cand[key])]
    n = len(paired)
    repo = Path(__file__).resolve().parents[2]
    types = catalog_card_types(repo)
    return {
        "base": str(base_dir), "cand": str(cand_dir),
        "paired": {
            "n": n,
            "base_wins": sum(is_win(base[key]) for key in paired),
            "cand_wins": sum(is_win(cand[key]) for key in paired),
            "base_win_rate": sum(is_win(base[key]) for key in paired) / n if n else None,
            "cand_win_rate": sum(is_win(cand[key]) for key in paired) / n if n else None,
            "base_loss_cand_win": len(improve), "base_win_cand_loss": len(regress),
            "mcnemar_exact_p": exact_mcnemar(len(improve), len(regress)),
            "base_only": len(set(base) - set(cand)), "cand_only": len(set(cand) - set(base)),
            "top_flip_seed_ids": [key[0] for key in improve[:5]],
            "top_regression_seed_ids": [key[0] for key in regress[:5]],
        },
        "deck": {"base": deck_stats(base.values()), "cand": deck_stats(cand.values())},
        "card_offer_pick": offer_diff(offer_stats(base.values()), offer_stats(cand.values()), min_offers),
        "gamelog": {
            "base": gamelog_stats(base_dir, types) if (base_dir / "gamelog").is_dir() else None,
            "cand": gamelog_stats(cand_dir, types) if (cand_dir / "gamelog").is_dir() else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="baseline habit_eval output directory")
    parser.add_argument("--cand", type=Path, required=True, help="candidate habit_eval output directory")
    parser.add_argument("--min-offers", type=int, default=5, help="minimum base+candidate offers per reported card")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report path (stdout is always printed)")
    args = parser.parse_args()
    report = compare(args.base, args.cand, args.min_offers)
    text = json.dumps(report, indent=2, sort_keys=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
