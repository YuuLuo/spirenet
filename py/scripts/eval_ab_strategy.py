#!/usr/bin/env python3
"""Paired A/B evaluation of baseline vs candidate SpireNet models on exact live Frame telemetry.

Measures:
  - Overall paired A10 win rate, flip counts, exact two-sided McNemar p-value, mean floor
  - (1A) Cross-combat persistent counter relic setup (exact Table.RELICS counter post-combat)
  - (1B) Multi-turn combat tempo / aggression (turns per fight, fast kills, HP loss, overblock, attacks/skills per turn)
  - (2)  Out-of-combat drafting & exhaust/thinning/cycling (deck sizes, skip rate, removals,
         exhaust & cycle card pick rates, in-combat exhaust count, cards/turn, high-cycle turns)
  - Concrete seed-level case studies of wins flipped and regressions.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from spire.actor import EpisodeJob, TorchPolicy
from spire.evalpanel import Panel, evaluate, load_catalog, load_panel, load_policy_net, mcnemar_exact
from spire.host import real_host_spec
from spire.persistent_relics import PERSISTENT_RELIC_VARS, build_persistent_relic_table, persistent_relic_score
from spire.proto import Frame
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    G,
    IntentCol,
    ItemZone,
    Kind,
    RelicCol,
    RelicFlag,
    ResetFlag,
    SeatCol,
    TURN_TABLE,
    Table,
    TurnCol,
    Verb,
    Zone,
    reset_flags_for,
)
from spire.train import HostSection, make_hosts


EXHAUST_CARDS = frozenset({
    "ASHEN_STRIKE", "BRAND", "BURNING_PACT", "CINDER", "CORRUPTION", "DARK_EMBRACE",
    "DRUM_OF_BATTLE", "EVIL_EYE", "FEEL_NO_PAIN", "FIEND_FIRE", "FORGOTTEN_RITUAL",
    "HAVOC", "HOWL_FROM_BEYOND", "MIDNIGHT", "OFFERING", "PACTS_END", "SECOND_WIND",
    "STOKE", "THRASH", "TRUE_GRIT",
})

CYCLE_CARDS = frozenset({
    "BATTLE_TRANCE", "BLOODLETTING", "BURNING_PACT", "DARK_EMBRACE", "FINESSE",
    "FLASH_OF_STEEL", "OFFERING", "POMMEL_STRIKE", "PURITY", "SHRUG_IT_OFF",
})


def _mean(vals: Sequence[float]) -> float | None:
    return float(sum(vals) / len(vals)) if vals else None


def _median(vals: Sequence[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


@dataclass
class _CombatAcc:
    key: tuple[int, int]
    act: int
    room: str
    start_hp: int
    end_hp: int
    max_round: int = 1
    max_exhaust: int = 0
    active_cycle_sizes: list[int] = field(default_factory=list)
    turns_played: list[int] = field(default_factory=list)
    turns_attacks: list[int] = field(default_factory=list)
    turns_skills: list[int] = field(default_factory=list)
    turns_drawn: list[int] = field(default_factory=list)
    turns_overblock: list[int] = field(default_factory=list)
    turns_zero_incoming_block: list[int] = field(default_factory=list)
    last_turn_safe: bool = False


@dataclass
class _EpAcc:
    seed: str
    seed_id: str
    combats_won_seen: int = 0
    prev_combat: _CombatAcc | None = None
    cur_combat: _CombatAcc | None = None
    combats: list[dict[str, Any]] = field(default_factory=list)
    relic_checks: list[dict[str, Any]] = field(default_factory=list)
    offers: list[dict[str, Any]] = field(default_factory=list)
    _pending_offer: tuple[int, int, tuple[str, ...]] | None = None
    act2_deck_size: int | None = None
    act3_deck_size: int | None = None
    act3_boss_deck_size: int | None = None
    final_deck: list[str] = field(default_factory=list)
    prev_deck_size: int | None = None
    removals_detected: int = 0


class StrategyObserver:
    def __init__(self, vocab: Any, catalog: Any) -> None:
        self.vocab = vocab
        self.card_names: Sequence[str] = vocab["card"].entries
        self.relic_names: Sequence[str] = vocab["relic"].entries
        self.room_names: Sequence[str] = vocab["enum:RoomType"].entries
        self.thresholds = build_persistent_relic_table(vocab, catalog)
        self.env_jobs: dict[int, EpisodeJob] = {}
        self.active: dict[int, _EpAcc] = {}
        self.finished: dict[str, dict[str, Any]] = {}

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        if env_id in self.active:
            self._finalize_env(env_id)
        if job is not None:
            self.env_jobs[env_id] = job
            self.active[env_id] = _EpAcc(seed=job.seed, seed_id=job.seed_id)

    def _finalize_combat(self, ep: _EpAcc, combat: _CombatAcc, won: bool) -> None:
        hp_loss = max(0, combat.start_hp - combat.end_hp)
        ep.combats.append({
            "act": combat.act,
            "room": combat.room,
            "won": won,
            "turns": combat.max_round,
            "hp_loss": hp_loss,
            "exhausted": combat.max_exhaust,
            "avg_cycle_size": _mean(combat.active_cycle_sizes),
            "turns_played": combat.turns_played,
            "turns_attacks": combat.turns_attacks,
            "turns_skills": combat.turns_skills,
            "turns_drawn": combat.turns_drawn,
            "turns_overblock": combat.turns_overblock,
            "turns_zero_incoming_block": combat.turns_zero_incoming_block,
            "last_turn_safe": combat.last_turn_safe,
        })

    def _finalize_env(self, env_id: int) -> None:
        ep = self.active.pop(env_id, None)
        if ep is None:
            return
        if ep.cur_combat is not None:
            self._finalize_combat(ep, ep.cur_combat, won=False)
            ep.cur_combat = None
        self.finished[ep.seed] = {
            "seed": ep.seed,
            "seed_id": ep.seed_id,
            "combats": ep.combats,
            "relic_checks": ep.relic_checks,
            "offers": ep.offers,
            "act2_deck_size": ep.act2_deck_size,
            "act3_deck_size": ep.act3_deck_size,
            "act3_boss_deck_size": ep.act3_boss_deck_size,
            "final_deck": ep.final_deck,
            "final_deck_size": len(ep.final_deck),
            "removals_detected": ep.removals_detected,
        }

    def flush_all(self) -> None:
        for env_id in list(self.active.keys()):
            self._finalize_env(env_id)

    def on_decision(self, env_id: int, f: Frame, action: int) -> None:
        ep = self.active.get(env_id)
        if ep is None:
            return
        gv = f.gvals
        kind = int(gv[G.KIND])
        in_combat = bool(gv[G.IN_COMBAT])
        act = int(gv[G.ACT_INDEX])
        floor = int(gv[G.TOTAL_FLOOR])
        combats_won = int(gv[G.COMBATS_WON])
        room_id = int(gv[G.ROOM_TYPE])
        room = self.room_names[room_id] if 0 <= room_id < len(self.room_names) else ""
        seats = f.table(Table.SEATS)
        seat0 = seats[0] if len(seats) > 0 else None

        # Detect combat win transition -> exact post-combat persistent relic counters!
        if combats_won > ep.combats_won_seen:
            was_safe = False
            if ep.cur_combat is not None:
                if seat0 is not None:
                    ep.cur_combat.end_hp = int(seat0[SeatCol.HP])
                was_safe = ep.cur_combat.last_turn_safe
                self._finalize_combat(ep, ep.cur_combat, won=True)
                ep.cur_combat = None
            ep.combats_won_seen = combats_won
            relics = f.table(Table.RELICS)
            if len(relics) > 0:
                owned = relics[
                    (relics[:, RelicCol.ZONE] == int(ItemZone.OWNED))
                    & ((relics[:, RelicCol.FLAGS] & int(RelicFlag.USED_UP)) == 0)
                ]
                score = persistent_relic_score(relics, self.thresholds)
                for row in owned:
                    rid = int(row[RelicCol.RELIC_ID])
                    if 0 < rid < len(self.thresholds) and self.thresholds[rid] >= 2:
                        thr = int(self.thresholds[rid])
                        cnt = int(row[RelicCol.COUNTER])
                        name = str(self.relic_names[rid])
                        ep.relic_checks.append({
                            "relic": name,
                            "counter": cnt,
                            "threshold": thr,
                            "optimal": cnt == thr - 1,
                            "near": cnt == thr - 2,
                            "score": score,
                            "safe_win": was_safe,
                            "floor": floor,
                            "act": act,
                        })

        if in_combat and seat0 is not None:
            ck = (floor, combats_won)
            if ep.cur_combat is None or ep.cur_combat.key != ck:
                if ep.cur_combat is not None:
                    self._finalize_combat(ep, ep.cur_combat, won=False)
                ep.cur_combat = _CombatAcc(
                    key=ck,
                    act=act,
                    room=room,
                    start_hp=int(seat0[SeatCol.HP]),
                    end_hp=int(seat0[SeatCol.HP]),
                )
            cmb = ep.cur_combat
            cmb.end_hp = int(seat0[SeatCol.HP])
            cmb.max_round = max(cmb.max_round, int(gv[G.COMBAT_ROUND]))
            cmb.max_exhaust = max(cmb.max_exhaust, int(seat0[SeatCol.EXHAUST_COUNT]))
            cycle_sz = int(seat0[SeatCol.HAND_COUNT]) + int(seat0[SeatCol.DRAW_COUNT]) + int(seat0[SeatCol.DISCARD_COUNT])
            cmb.active_cycle_sizes.append(cycle_sz)

            turn_tbl = f.table(TURN_TABLE) if TURN_TABLE < len(f.tables) else None
            if turn_tbl is not None and len(turn_tbl) > 0:
                incoming = int(turn_tbl[0, TurnCol.INCOMING])
                end_block = int(turn_tbl[0, TurnCol.END_BLOCK])
                end_loss = int(turn_tbl[0, TurnCol.END_LOSS])
            else:
                incoming = 0
                intents = f.table(Table.INTENTS)
                creatures = f.table(Table.CREATURES)
                for irow in intents:
                    owner = int(irow[IntentCol.OWNER_ROW])
                    dmg = int(irow[IntentCol.DMG_SEAT0])
                    if dmg > 0 and 0 <= owner < len(creatures) and int(creatures[owner, CreatureCol.ALIVE]) != 0:
                        hits = max(1, int(irow[IntentCol.HITS]))
                        incoming += dmg * hits
                end_block = int(seat0[SeatCol.BLOCK])
                end_loss = max(0, incoming - end_block)
            cmb.last_turn_safe = (incoming <= 0 or end_loss <= 0)

            acts = f.actions
            if 0 <= action < len(acts) and int(acts[action, ActionCol.VERB]) == int(Verb.END_TURN):
                cmb.turns_played.append(int(seat0[SeatCol.CARDS_PLAYED_TURN]))
                cmb.turns_attacks.append(int(seat0[SeatCol.ATTACKS_PLAYED_TURN]))
                cmb.turns_skills.append(int(seat0[SeatCol.SKILLS_PLAYED_TURN]))
                cmb.turns_drawn.append(int(seat0[SeatCol.CARDS_DRAWN_TURN]))
                if incoming > 0:
                    cmb.turns_overblock.append(max(0, end_block - incoming))
                else:
                    cmb.turns_zero_incoming_block.append(max(0, end_block))
        else:
            # Out-of-combat deck snapshot
            cards = f.table(Table.CARDS)
            if len(cards) > 0:
                deck_rows = cards[(cards[:, CardCol.ZONE] == int(Zone.DECK)) & (cards[:, CardCol.SEAT] == 0)]
                if len(deck_rows) > 0:
                    deck_names: list[str] = []
                    for r in deck_rows:
                        cid = int(r[CardCol.CARD_ID])
                        cnt = max(1, int(r[CardCol.COUNT]))
                        if 0 < cid < len(self.card_names):
                            deck_names.extend([str(self.card_names[cid])] * cnt)
                    dsz = len(deck_names)
                    if ep.prev_deck_size is not None and dsz < ep.prev_deck_size:
                        ep.removals_detected += (ep.prev_deck_size - dsz)
                    ep.prev_deck_size = dsz
                    ep.final_deck = deck_names
                    if act >= 1 and ep.act2_deck_size is None:
                        ep.act2_deck_size = dsz
                    if act >= 2 and ep.act3_deck_size is None:
                        ep.act3_deck_size = dsz
                    if act >= 2 and room == "Boss":
                        ep.act3_boss_deck_size = dsz

            # Card reward offers & picks
            if kind == int(Kind.CARD_REWARD):
                cards = f.table(Table.CARDS)
                acts = f.actions
                offer_rows = cards[(cards[:, CardCol.ZONE] == int(Zone.OFFER)) & (cards[:, CardCol.SEAT] == 0)]
                if len(offer_rows) > 0:
                    order = np.argsort(offer_rows[:, CardCol.POS], kind="stable")
                    offer_names = tuple(
                        str(self.card_names[int(offer_rows[idx, CardCol.CARD_ID])])
                        for idx in order
                        if 0 < int(offer_rows[idx, CardCol.CARD_ID]) < len(self.card_names)
                    )
                    if 0 <= action < len(acts):
                        verb = int(acts[action, ActionCol.VERB])
                        picked: str | None = None
                        resolved = False
                        if verb == int(Verb.PICK_OFFER_CARD) and int(acts[action, ActionCol.SRC_TABLE]) == int(Table.CARDS):
                            sr = int(acts[action, ActionCol.SRC_ROW])
                            if 0 <= sr < len(cards):
                                cid = int(cards[sr, CardCol.CARD_ID])
                                if 0 < cid < len(self.card_names):
                                    picked = str(self.card_names[cid])
                            resolved = True
                        elif verb in (int(Verb.SKIP), int(Verb.PROCEED), int(Verb.CANCEL)):
                            resolved = True
                        if resolved:
                            ep.offers.append({
                                "floor": floor,
                                "act": act,
                                "cards": list(offer_names),
                                "picked": picked,
                            })


def run_one_model(
    ckpt_path: Path,
    panel: Panel,
    host_config: str,
    envs: int,
    weights: str,
    out_dir: Path,
    tag: str,
    transport: str = "stdio",
) -> dict[str, Any]:
    torch.set_num_threads(2)
    spec = real_host_spec(host_config)
    net, tok, version, extra = load_policy_net(
        ckpt_path,
        device="cuda",
        weights=weights,  # type: ignore[arg-type]
        vocab_path=spec.vocab,
        catalog_path=spec.catalog,
    )
    if tok.config.removal_rule and tok.config.removal_ratings and not Path(tok.config.removal_ratings).is_file():
        fallback_rr = Path(__file__).resolve().parents[1] / "configs" / "removal-ratings.json"
        if fallback_rr.is_file():
            tok.config = dataclasses.replace(tok.config, removal_ratings=str(fallback_rr))
    catalog = load_catalog(str(spec.catalog), tok.vocab)
    observer = StrategyObserver(tok.vocab, catalog)

    ckpt_reset_flags = extra.get("actor_reset_flags")
    resolved_flags = (
        int(ckpt_reset_flags) & ~int(ResetFlag.HIDDEN)
        if ckpt_reset_flags is not None
        else reset_flags_for(
            tok.config.forecast,
            calc=tok.config.calc,
            map_in_combat=tok.config.route_summary,
            known_draw_positions=tok.config.known_draw_positions,
            structured_obs=tok.config.structured_obs,
            public_inputs_v2=tok.config.public_inputs_v2,
        )
    )

    policy = TorchPolicy(net, tok, mode="greedy", seed=20261115, version=version, use_graphs=True)
    hosts = make_hosts(
        HostSection(
            real=True,
            real_config=host_config,
            transport=transport,
            priority="below_normal",
            max_restarts=1,
            start_timeout=180.0,
        ),
        envs,
        seed=20261115,
        log_dir=out_dir / f"host-logs-{tag}",
        name=tag,
        expected_hashes=(tok.vocab.hash, int(extra["catalog_hash"])),
    )

    t0 = time.monotonic()
    try:
        res, _ = evaluate(
            panel,
            policy,
            tok,
            hosts,
            tag=tag,
            policy_info={"checkpoint": str(ckpt_path), "version": version, "weights": weights},
            out_dir=out_dir,
            hosts_info=host_config,
            max_batch=envs,
            max_episode_decisions=20000,
            round_budget_s=3600.0,
            on_decision=observer.on_decision,
            on_job=observer.on_job,
            reset_flags=resolved_flags,
        )
    finally:
        observer.flush_all()
        policy.close()
        for h in hosts:
            h.close()
        del policy, net, tok, hosts
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.monotonic() - t0
    by_seed: dict[str, dict[str, Any]] = {}
    for ep_rec in res.episodes:
        seed = str(ep_rec["seed"])
        tel = observer.finished.get(seed, {})
        by_seed[seed] = {
            "seed": seed,
            "seed_id": str(ep_rec.get("seed_id", "")),
            "win": ep_rec["result"] == "win",
            "result": ep_rec["result"],
            "floor": int(ep_rec.get("floor", 0)),
            "combats_won": int(ep_rec.get("combats_won", 0)),
            "elites_won": int(ep_rec.get("elites_won", 0)),
            "bosses_won": int(ep_rec.get("bosses_won", 0)),
            "decisions": int(ep_rec.get("decisions", 0)),
            "enemies": ep_rec.get("enemies"),
            **tel,
        }

    # Save raw per-seed JSONL for future inspection
    jsonl_path = out_dir / f"{tag}_telemetry.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for seed in panel.seeds:
            if seed in by_seed:
                fh.write(json.dumps(by_seed[seed], ensure_ascii=False) + "\n")

    return {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "version": version,
        "seconds": elapsed,
        "decisions": res.decisions,
        "decisions_per_s": res.decisions / max(elapsed, 1e-6),
        "summary": res.summary,
        "by_seed": by_seed,
    }


def summarize_model_telemetry(by_seed: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(by_seed.values())
    n = len(rows)
    wins = sum(r["win"] for r in rows)

    # 1A: Persistent relics
    all_checks = [c for r in rows for c in r.get("relic_checks", ())]
    safe_checks = [c for c in all_checks if c.get("safe_win")]
    by_relic: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "opt": 0, "near": 0, "safe_n": 0, "safe_opt": 0})
    for c in all_checks:
        d = by_relic[c["relic"]]
        d["n"] += 1
        d["opt"] += int(bool(c["optimal"]))
        d["near"] += int(bool(c["near"]))
        if c.get("safe_win"):
            d["safe_n"] += 1
            d["safe_opt"] += int(bool(c["optimal"]))

    # 1B: Combat tempo & aggression
    won_combats = [c for r in rows for c in r.get("combats", ()) if c.get("won")]
    all_combats = [c for r in rows for c in r.get("combats", ())]
    monster_c = [c for c in won_combats if c.get("room") == "Monster"]
    elite_c = [c for c in won_combats if c.get("room") == "Elite"]
    boss_c = [c for c in won_combats if c.get("room") == "Boss"]

    turns_played = [x for c in all_combats for x in c.get("turns_played", ())]
    turns_attacks = [x for c in all_combats for x in c.get("turns_attacks", ())]
    turns_skills = [x for c in all_combats for x in c.get("turns_skills", ())]
    turns_drawn = [x for c in all_combats for x in c.get("turns_drawn", ())]
    turns_overblock = [x for c in all_combats for x in c.get("turns_overblock", ())]
    turns_zero_inc_blk = [x for c in all_combats for x in c.get("turns_zero_incoming_block", ())]

    # 2: Deck, offers, exhaust & cycling
    act2_sz = [r["act2_deck_size"] for r in rows if r.get("act2_deck_size") is not None]
    act3_sz = [r["act3_deck_size"] for r in rows if r.get("act3_deck_size") is not None]
    act3_boss_sz = [r["act3_boss_deck_size"] for r in rows if r.get("act3_boss_deck_size") is not None]
    win_final_sz = [r["final_deck_size"] for r in rows if r["win"] and r.get("final_deck_size", 0) > 0]
    removals = [r.get("removals_detected", 0) for r in rows]

    total_offers = 0
    total_skips = 0
    card_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"offers": 0, "picks": 0})
    exhaust_offers = 0
    exhaust_picks = 0
    cycle_offers = 0
    cycle_picks = 0
    for r in rows:
        for ev in r.get("offers", ()):
            total_offers += 1
            picked = ev.get("picked")
            if picked is None:
                total_skips += 1
            for c in ev.get("cards", ()):
                card_stats[c]["offers"] += 1
                if c in EXHAUST_CARDS:
                    exhaust_offers += 1
                if c in CYCLE_CARDS:
                    cycle_offers += 1
            if picked:
                card_stats[picked]["picks"] += 1
                if picked in EXHAUST_CARDS:
                    exhaust_picks += 1
                if picked in CYCLE_CARDS:
                    cycle_picks += 1

    act23_cycle = [
        c["avg_cycle_size"]
        for c in all_combats
        if c.get("act", 0) >= 1 and c.get("avg_cycle_size") is not None
    ]

    return {
        "n_games": n,
        "wins": wins,
        "win_rate": wins / n if n else None,
        "mean_floor": _mean([r["floor"] for r in rows]),
        "mean_elites_won": _mean([r["elites_won"] for r in rows]),
        "mean_bosses_won": _mean([r["bosses_won"] for r in rows]),
        "relic_setup": {
            "total_checks": len(all_checks),
            "optimal_count": sum(bool(c["optimal"]) for c in all_checks),
            "optimal_rate": (sum(bool(c["optimal"]) for c in all_checks) / len(all_checks)) if all_checks else None,
            "optimal_or_near_rate": (sum(bool(c["optimal"] or c["near"]) for c in all_checks) / len(all_checks)) if all_checks else None,
            "safe_win_checks": len(safe_checks),
            "safe_win_optimal_rate": (sum(bool(c["optimal"]) for c in safe_checks) / len(safe_checks)) if safe_checks else None,
            "mean_score": _mean([c["score"] for c in all_checks]),
            "by_relic": {
                k: {
                    **v,
                    "opt_rate": v["opt"] / v["n"] if v["n"] else None,
                    "safe_opt_rate": v["safe_opt"] / v["safe_n"] if v["safe_n"] else None,
                }
                for k, v in sorted(by_relic.items())
            },
        },
        "combat_tempo": {
            "won_combats": len(won_combats),
            "avg_turns_all_won": _mean([c["turns"] for c in won_combats]),
            "avg_turns_monster": _mean([c["turns"] for c in monster_c]),
            "avg_turns_elite": _mean([c["turns"] for c in elite_c]),
            "avg_turns_boss": _mean([c["turns"] for c in boss_c]),
            "fast_kill_le3_rate": (sum(c["turns"] <= 3 for c in won_combats) / len(won_combats)) if won_combats else None,
            "avg_hp_loss_won": _mean([c["hp_loss"] for c in won_combats]),
            "zero_hp_loss_rate": (sum(c["hp_loss"] == 0 for c in won_combats) / len(won_combats)) if won_combats else None,
            "avg_overblock_on_attack_turns": _mean(turns_overblock),
            "avg_block_on_zero_incoming_turns": _mean(turns_zero_inc_blk),
            "avg_attacks_per_turn": _mean(turns_attacks),
            "avg_skills_per_turn": _mean(turns_skills),
        },
        "draft_and_cycling": {
            "act2_deck_median": _median(act2_sz),
            "act2_deck_mean": _mean(act2_sz),
            "act3_deck_median": _median(act3_sz),
            "act3_deck_mean": _mean(act3_sz),
            "act3_boss_deck_median": _median(act3_boss_sz),
            "act3_boss_deck_mean": _mean(act3_boss_sz),
            "win_final_deck_median": _median(win_final_sz),
            "win_final_deck_mean": _mean(win_final_sz),
            "win_deck_le18_share": (sum(x <= 18 for x in win_final_sz) / len(win_final_sz)) if win_final_sz else None,
            "win_deck_le20_share": (sum(x <= 20 for x in win_final_sz) / len(win_final_sz)) if win_final_sz else None,
            "win_deck_le22_share": (sum(x <= 22 for x in win_final_sz) / len(win_final_sz)) if win_final_sz else None,
            "card_reward_screens": total_offers,
            "card_reward_skip_rate": (total_skips / total_offers) if total_offers else None,
            "mean_removals_per_run": _mean(removals),
            "exhaust_card_pick_rate": (exhaust_picks / exhaust_offers) if exhaust_offers else None,
            "exhaust_card_offers": exhaust_offers,
            "exhaust_card_picks": exhaust_picks,
            "cycle_card_pick_rate": (cycle_picks / cycle_offers) if cycle_offers else None,
            "cycle_card_offers": cycle_offers,
            "cycle_card_picks": cycle_picks,
            "avg_exhausted_per_combat": _mean([c["exhausted"] for c in all_combats]),
            "combat_ge5_exhaust_rate": (sum(c["exhausted"] >= 5 for c in all_combats) / len(all_combats)) if all_combats else None,
            "avg_cards_played_per_turn": _mean(turns_played),
            "avg_cards_drawn_per_turn": _mean(turns_drawn),
            "high_cycle_ge6_turn_rate": (sum(x >= 6 for x in turns_played) / len(turns_played)) if turns_played else None,
            "high_cycle_ge8_turn_rate": (sum(x >= 8 for x in turns_played) / len(turns_played)) if turns_played else None,
            "max_cards_played_single_turn": max(turns_played) if turns_played else 0,
            "avg_act23_active_cycle_size": _mean(act23_cycle),
        },
        "card_stats": dict(card_stats),
    }


def build_report(base_res: dict[str, Any], cand_res: dict[str, Any]) -> dict[str, Any]:
    b_map = base_res["by_seed"]
    c_map = cand_res["by_seed"]
    paired = [s for s in b_map if s in c_map]
    b_only_wins = [s for s in paired if b_map[s]["win"] and not c_map[s]["win"]]
    c_only_wins = [s for s in paired if c_map[s]["win"] and not b_map[s]["win"]]
    both_wins = [s for s in paired if b_map[s]["win"] and c_map[s]["win"]]
    both_loss = [s for s in paired if not b_map[s]["win"] and not c_map[s]["win"]]

    b_sum = summarize_model_telemetry(b_map)
    c_sum = summarize_model_telemetry(c_map)

    # Card offer -> pick diffs
    b_cards = b_sum.pop("card_stats")
    c_cards = c_sum.pop("card_stats")
    card_diffs = []
    for card in sorted(set(b_cards) | set(c_cards)):
        bo = b_cards.get(card, {"offers": 0, "picks": 0})
        co = c_cards.get(card, {"offers": 0, "picks": 0})
        if bo["offers"] >= 8 and co["offers"] >= 8:
            br = bo["picks"] / bo["offers"]
            cr = co["picks"] / co["offers"]
            card_diffs.append({
                "card": card,
                "group": "exhaust" if card in EXHAUST_CARDS else ("cycle" if card in CYCLE_CARDS else "other"),
                "base_offers": bo["offers"], "base_picks": bo["picks"], "base_rate": br,
                "cand_offers": co["offers"], "cand_picks": co["picks"], "cand_rate": cr,
                "diff": cr - br,
            })

    def _case_info(seed: str) -> dict[str, Any]:
        b, c = b_map[seed], c_map[seed]
        return {
            "seed": seed,
            "base": {
                "win": b["win"], "floor": b["floor"], "deck_size": b["final_deck_size"],
                "exhaust_cards": sorted(x for x in b["final_deck"] if x in EXHAUST_CARDS),
                "cycle_cards": sorted(x for x in b["final_deck"] if x in CYCLE_CARDS),
                "killed_by": b.get("enemies") if not b["win"] else None,
            },
            "cand": {
                "win": c["win"], "floor": c["floor"], "deck_size": c["final_deck_size"],
                "exhaust_cards": sorted(x for x in c["final_deck"] if x in EXHAUST_CARDS),
                "cycle_cards": sorted(x for x in c["final_deck"] if x in CYCLE_CARDS),
                "killed_by": c.get("enemies") if not c["win"] else None,
            },
        }

    return {
        "meta": {
            "base_ckpt": base_res["checkpoint"], "base_version": base_res["version"],
            "base_seconds": round(base_res["seconds"], 1), "base_dps": round(base_res["decisions_per_s"], 1),
            "cand_ckpt": cand_res["checkpoint"], "cand_version": cand_res["version"],
            "cand_seconds": round(cand_res["seconds"], 1), "cand_dps": round(cand_res["decisions_per_s"], 1),
        },
        "paired_win": {
            "n": len(paired),
            "base_wins": len(both_wins) + len(b_only_wins),
            "cand_wins": len(both_wins) + len(c_only_wins),
            "base_win_rate": (len(both_wins) + len(b_only_wins)) / len(paired) if paired else None,
            "cand_win_rate": (len(both_wins) + len(c_only_wins)) / len(paired) if paired else None,
            "both_win": len(both_wins),
            "both_loss": len(both_loss),
            "cand_flipped_win": len(c_only_wins),
            "cand_regressed_loss": len(b_only_wins),
            "mcnemar_exact_p": mcnemar_exact(len(c_only_wins), len(b_only_wins)),
        },
        "base": b_sum,
        "cand": c_sum,
        "top_increased_cards": sorted(card_diffs, key=lambda x: -x["diff"])[:15],
        "top_decreased_cards": sorted(card_diffs, key=lambda x: x["diff"])[:15],
        "strategy_card_diffs": sorted(
            [x for x in card_diffs if x["group"] in ("exhaust", "cycle")],
            key=lambda x: -x["diff"],
        ),
        "flipped_win_cases": [_case_info(s) for s in c_only_wins[:5]],
        "regressed_loss_cases": [_case_info(s) for s in b_only_wins[:5]],
    }


def main() -> int:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Baseline checkpoint (.pt)")
    ap.add_argument("--cand", type=Path, required=True, help="Candidate checkpoint (.pt)")
    ap.add_argument("--panel", type=Path, default=repo / "eval" / "panels" / "IRONCLAD-a10-dev1000.json")
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--host-config", default=str(repo / "py" / "configs" / "hosts" / "linux_lowmem.toml"))
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--transport", default="pipe" if sys.platform == "win32" else "stdio")
    ap.add_argument("--weights", choices=("ema", "online"), default="ema")
    ap.add_argument("--out", type=Path, default=repo / "runs" / "ab_eval")
    args = ap.parse_args()

    full_panel = load_panel(args.panel)
    seeds = full_panel.seeds[: args.n_seeds]
    sub_panel = Panel(
        name=f"{full_panel.name}-first{len(seeds)}",
        seeds=seeds,
        lineups=full_panel.lineups,
        ascensions=full_panel.ascensions,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[AB Eval] Running BASE ({args.base.name}) on {len(seeds)} paired A10 seeds with {args.envs} envs...", flush=True)
    base_res = run_one_model(args.base, sub_panel, args.host_config, args.envs, "ema", args.out, "base", args.transport)
    print(f"[AB Eval] BASE done in {base_res['seconds']:.1f}s ({base_res['decisions_per_s']:.1f} dec/s) | WR={base_res['summary']['all']['win_rate']*100:.2f}%", flush=True)

    print(f"[AB Eval] Running CAND ({args.cand.name}, weights={args.weights}) on {len(seeds)} paired A10 seeds with {args.envs} envs...", flush=True)
    cand_res = run_one_model(args.cand, sub_panel, args.host_config, args.envs, args.weights, args.out, f"cand_{args.weights}", args.transport)
    print(f"[AB Eval] CAND done in {cand_res['seconds']:.1f}s ({cand_res['decisions_per_s']:.1f} dec/s) | WR={cand_res['summary']['all']['win_rate']*100:.2f}%", flush=True)

    report = build_report(base_res, cand_res)
    report_path = args.out / f"ab_report_{len(seeds)}seeds_{args.weights}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[AB Eval] Saved report to {report_path}", flush=True)
    print(json.dumps(report["paired_win"], indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
