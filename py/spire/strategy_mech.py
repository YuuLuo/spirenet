"""Zero-init public-information combat strategy and deck-cycling features.

``model.strategy_mech = True`` adds draw-pile two-turn firepower, safe persistent-relic setup,
and active-cycle/exhaust-thinning features without changing the tokenizer or wire format.  The
only trainable tensors are two bias-free, exactly-zero global projections, so enabling or
migrating the module has exact Step-0 forward parity in fp32 and bf16.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .persistent_relics import build_persistent_relic_table
from .relic_mech import S_ENERGY, MechShared, MechSlots, build_mech_shared
from .schema import CardCol, G, ItemZone, PowerCol, RelicCol, RelicFlag, Zone
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

# Static card-table columns.
C_DAMAGE = 0
C_BLOCK = 1
C_COST = 2
C_ATTACK = 3
C_BASIC = 4
C_BAD = 5
C_EXHAUST_KW = 6
C_EXHAUST_TEXT = 7
C_DRAW = 8
C_ZERO = 9
N_CARD_STATIC = 10

# Global feature columns (45).
SM_IN_COMBAT = 0
SM_DRAW_COUNT = 1
SM_DRAW_ATTACK_COUNT = 2
SM_DRAW_ATTACK_FRACTION = 3
SM_NEXT_DRAW_DAMAGE = 4
SM_HAND_ATTACK = 5
SM_HAND_BLOCK = 6
SM_ENEMY_TOTAL_EHP = 7
SM_ENEMY_MIN_EHP = 8
SM_TWO_TURN_MIN_MARGIN = 9
SM_TWO_TURN_TOTAL_MARGIN = 10
SM_TURNS_TO_RESHUFFLE = 11
SM_ENERGY = 12
SM_STRENGTH = 13
SM_ENEMY_VULNERABLE = 14
SM_NEARLY_WON = 15
SM_TURN_SAFE = 16
SM_RELIC_OPTIMAL = 17
SM_RELIC_ONE_SAFE = 18
SM_RELIC_TWO_SAFE = 19
SM_RELIC_SETUP_SCORE = 20
SM_CYCLE_SIZE = 21
SM_CYCLE_LE5 = 22
SM_CYCLE_LE10 = 23
SM_CYCLE_LE15 = 24
SM_CYCLE_BASIC = 25
SM_CYCLE_BAD = 26
SM_CYCLE_EXHAUST_KW = 27
SM_CYCLE_EXHAUST_TEXT = 28
SM_CYCLE_DRAW = 29
SM_CYCLE_ZERO = 30
SM_DECK_BASIC = 31
SM_DECK_BAD = 32
SM_DECK_EXHAUST_KW = 33
SM_DECK_EXHAUST_TEXT = 34
SM_DECK_DRAW = 35
SM_DECK_ZERO = 36
SM_EXHAUST_COUNT = 37
SM_HAND_COUNT = 38
SM_DISCARD_COUNT = 39
SM_ENEMY_COUNT = 40
SM_TWO_TURN_MIN_LETHAL = 41
SM_TWO_TURN_TOTAL_LETHAL = 42
SM_CYCLE_COMBO_DENSITY = 43
SM_DRAW_DAMAGE_DENSITY = 44
SM_GLOBAL_IN_DIM = 45


def _opt_id(vocab: Vocab | None, category: str, name: str) -> int:
    if vocab is None or category not in vocab.categories:
        return -1
    return int(vocab[category].index.get(name, -1))


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def build_strategy_card_table(catalog: Catalog | None, n_cards: int | None = None) -> np.ndarray:
    """Build base-level damage/block/cost/type/cycling tables from ``catalog.json``."""
    if catalog is None:
        return np.zeros((0 if n_cards is None else n_cards, N_CARD_STATIC), np.float32)
    vocab = catalog.vocab
    entries = vocab["card"].entries if "card" in vocab.categories else ()
    rows = len(entries) if n_cards is None else int(n_cards)
    out = np.zeros((rows, N_CARD_STATIC), np.float32)
    for idx, levels in catalog.entries.get("card", {}).items():
        if not 0 <= idx < rows or not isinstance(levels, list) or not levels:
            continue
        rec: Mapping[str, Any] = levels[0]
        if not isinstance(rec, Mapping):
            continue
        variables = rec.get("vars") or {}
        damage = (variables.get("Damage") or {}).get("base", 0)
        hits = (variables.get("HitCount") or {}).get("base", 1)
        block = (variables.get("Block") or {}).get("base", 0)
        cost = rec.get("energy_cost", -1)
        out[idx, C_DAMAGE] = max(0.0, float(damage or 0) * max(1.0, float(hits or 1)))
        out[idx, C_BLOCK] = max(0.0, float(block or 0))
        out[idx, C_COST] = float(cost) if isinstance(cost, (int, float)) else -1.0
        out[idx, C_ATTACK] = float(rec.get("type") == "Attack")
        out[idx, C_BASIC] = float(bool(rec.get("is_basic_strike_or_defend")))
        out[idx, C_BAD] = float(rec.get("type") in ("Status", "Curse"))
        text = str(rec.get("text") or "").lower()
        out[idx, C_EXHAUST_KW] = float("Exhaust" in (rec.get("keywords") or ()))
        out[idx, C_EXHAUST_TEXT] = float("exhaust" in text)
        out[idx, C_DRAW] = float("draw" in text and "Cards" in variables)
        out[idx, C_ZERO] = float(cost == 0)
    return out


def strategy_mech_init(d_model: int) -> dict[str, Tensor]:
    """Exactly-zero trainable state (no random draws)."""
    return {
        "global_in.weight": torch.zeros(d_model, SM_GLOBAL_IN_DIM),
        "global_post.weight": torch.zeros(d_model, SM_GLOBAL_IN_DIM),
    }


class StrategyMechModule(nn.Module):
    """Static-shape public strategy features with exact-zero output projections."""

    zero_init_param_names = ("global_in.weight", "global_post.weight")

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int, init_std: float = 0.02,
                 *, vocab: Vocab | None = None) -> None:
        super().__init__()
        del init_std
        self.d_model = int(d_model)
        v = vocab if vocab is not None else (None if catalog is None else catalog.vocab)
        self.n_card_rows = layout.regions["card"][1]
        self.n_power_rows = layout.regions["power"][1]
        self.n_relic_rows = layout.regions["relic"][1]
        self.register_buffer("card_table", torch.from_numpy(build_strategy_card_table(catalog, self.n_card_rows)),
                             persistent=False)
        self.register_buffer("persistent_thresholds", torch.from_numpy(
            build_persistent_relic_table(v, catalog, self.n_relic_rows)), persistent=False)
        self._mech_slots = MechSlots.from_layout(layout)
        self.register_buffer("_seat_cols", torch.tensor(self._mech_slots.seat_cols_tuple, dtype=torch.long),
                             persistent=False)
        self.register_buffer(
            "_turn_cols",
            torch.tensor(self._mech_slots.turn_cols_tuple, dtype=torch.long)
            if self._mech_slots.has_turn else torch.empty(0, dtype=torch.long),
            persistent=False,
        )
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_count = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_id = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._pw_id = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amount = layout.slot(Ent.POWER, PowerCol.AMOUNT)
        self._r_id = layout.slot(Ent.RELIC, RelicCol.RELIC_ID)
        self._r_counter = layout.slot(Ent.RELIC, RelicCol.COUNTER)
        self._r_flags = layout.slot(Ent.RELIC, RelicCol.FLAGS)
        self._id_strength = _opt_id(v, "power", "STRENGTH_POWER")
        self._id_vulnerable = _opt_id(v, "power", "VULNERABLE_POWER")
        noncombat_mask = torch.zeros(SM_GLOBAL_IN_DIM, dtype=torch.float32)
        noncombat_mask[SM_CYCLE_SIZE:SM_EXHAUST_COUNT] = 1.0
        noncombat_mask[SM_CYCLE_COMBO_DENSITY] = 1.0
        self.register_buffer("_noncombat_mask", noncombat_mask.unsqueeze(0), persistent=False)
        self.register_buffer("_ones_mask", torch.ones(1, SM_GLOBAL_IN_DIM, dtype=torch.float32), persistent=False)
        self.global_in = nn.Linear(SM_GLOBAL_IN_DIM, d_model, bias=False)
        self.global_post = nn.Linear(SM_GLOBAL_IN_DIM, d_model, bias=False)
        self.reset_deterministic()

    def reset_deterministic(self, init_std: float = 0.02) -> None:
        del init_std
        init = strategy_mech_init(self.d_model)
        with torch.no_grad():
            self.global_in.weight.copy_(init["global_in.weight"])
            self.global_post.weight.copy_(init["global_post.weight"])

    def extract_features(self, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor, B: int, T: int,
                         *, shared: MechShared | None = None) -> Tensor:
        """Return ``(B, 45)`` features; no host reads or data-dependent Python branches."""
        with torch.no_grad():
            if shared is None:
                shared = build_mech_shared(
                    self._mech_slots, self._seat_cols,
                    self._turn_cols if self._mech_slots.has_turn else None,
                    None, types, raw, rel, dest, B, T,
                    need_relic=True, need_class=True, need_tactical=False,
                )
            assert shared.is_card is not None and shared.is_enemy_alive is not None
            assert shared.is_pow is not None and shared.pw_on_p is not None and shared.pw_on_e is not None
            dev = shared.dev
            sink_b, sink_rows = shared.sink_b, shared.sink_b_rows
            b_tok = shared.b_tok
            is_glob = (types == int(Ent.GLOBAL)) & shared.tok_ok
            combat_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(is_glob, b_tok, sink_rows), (raw[:, self._g_in_combat] > 0).float()
            )[:B] > 0.5
            combat_f = combat_b.float()

            # Cards and active cycle (HAND + DRAW + DISCARD, explicitly not PLAY or EXHAUST).
            is_card = shared.is_card
            cid = torch.where(is_card, raw[:, self._c_id].long(), 0).clamp(0, self.n_card_rows - 1)
            static = self.card_table[cid]
            zone = raw[:, self._c_zone]
            own = is_card & (raw[:, self._c_seat] == shared.act_seat_of_tok)
            count = raw[:, self._c_count].float().clamp_min(1.0)
            hand = own & (zone == int(Zone.HAND))
            draw = own & (zone == int(Zone.DRAW))
            discard = own & (zone == int(Zone.DISCARD))
            exhaust = own & (zone == int(Zone.EXHAUST))
            deck = own & (zone == int(Zone.DECK))
            cycle = own & combat_b[b_tok] & (hand | draw | discard)
            cycle = cycle | (own & (~combat_b[b_tok]) & deck)

            card_vals = torch.cat([
                (count * hand).unsqueeze(1), (count * draw).unsqueeze(1),
                (count * discard).unsqueeze(1), (count * exhaust).unsqueeze(1),
                (count * deck).unsqueeze(1), (count * cycle).unsqueeze(1),
                (count * static[:, C_ATTACK] * hand).unsqueeze(1),
                (count * static[:, C_ATTACK] * draw).unsqueeze(1),
                (count * static[:, C_DAMAGE] * hand).unsqueeze(1),
                (count * static[:, C_DAMAGE] * draw).unsqueeze(1),
                (count * static[:, C_BLOCK] * hand).unsqueeze(1),
            ], dim=1)
            cb = torch.zeros(B + sink_b, card_vals.shape[1], device=dev, dtype=torch.float32).index_add(
                0, torch.where(own, b_tok, sink_rows), card_vals
            )[:B]
            hand_n, draw_n, discard_n, exhaust_n, deck_n, cycle_n = cb[:, 0:6].unbind(1)
            hand_attacks, draw_attacks = cb[:, 6], cb[:, 7]
            hand_damage, draw_damage, hand_block = cb[:, 8], cb[:, 9], cb[:, 10]

            # Acting-seat Strength and enemy Vulnerable.
            pw_id = raw[:, self._pw_id].long()
            pw_amt = raw[:, self._pw_amount].float().clamp_min(0.0)
            strength_vals = torch.where((pw_id == self._id_strength) & (self._id_strength > 0), pw_amt, 0.0)
            vuln_vals = torch.where((pw_id == self._id_vulnerable) & (self._id_vulnerable > 0), pw_amt, 0.0)
            strength_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(shared.pw_on_p, shared.rel0_b, sink_rows), strength_vals
            )[:B]
            vuln_b = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(shared.pw_on_e, shared.rel0_b, sink_rows), vuln_vals,
                reduce="amax", include_self=True,
            )[:B]
            vuln_mult = 1.0 + 0.5 * (vuln_b > 0.0).float()
            hand_attack_est = (hand_damage + strength_b * hand_attacks) * vuln_mult
            draw_attack_est = (draw_damage + strength_b * draw_attacks) * vuln_mult
            expected_draw = draw_attack_est * draw_n.clamp(max=5.0) / draw_n.clamp_min(1.0)

            # Living enemy effective HP, minimum and total.
            enemy = shared.is_enemy_alive
            ehp = shared.cr_hp.clamp_min(0.0) + shared.cr_block
            enemy_total = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(enemy, b_tok, sink_rows), ehp
            )[:B]
            enemy_min = torch.full((B + sink_b,), 1e9, device=dev, dtype=torch.float32).scatter_reduce(
                0, torch.where(enemy, b_tok, sink_rows), ehp, reduce="amin", include_self=True
            )[:B]
            enemy_min = torch.where(enemy_min >= 1e8, torch.zeros_like(enemy_min), enemy_min)
            enemy_count = torch.zeros(B + sink_b, device=dev, dtype=torch.float32).index_add(
                0, torch.where(enemy, b_tok, sink_rows), enemy.float()
            )[:B]
            two_turn = hand_attack_est + expected_draw
            margin_min = two_turn - enemy_min
            margin_total = two_turn - enemy_total
            nearly_won = ((enemy_total <= hand_attack_est * 1.25) | (enemy_total <= 25.0)).float()

            # Persistent-counter setup conjunctions.
            is_relic = shared.is_relic & shared.tok_ok
            rid = torch.where(is_relic, raw[:, self._r_id].long(), 0).clamp(0, self.n_relic_rows - 1)
            threshold = self.persistent_thresholds[rid]
            counter = raw[:, self._r_counter].float()
            owned_relic = (is_relic & (raw[:, self._mech_slots.r_zone] == int(ItemZone.OWNED))
                           & (raw[:, self._mech_slots.r_seat] == shared.act_seat_of_tok)
                           & ((raw[:, self._r_flags] & int(RelicFlag.USED_UP)) == 0) & (threshold >= 2.0))
            optimal = owned_relic & (counter == threshold - 1.0)
            one = owned_relic & (counter == threshold - 2.0)
            two = owned_relic & (threshold >= 3.0) & (counter == threshold - 3.0)
            if shared.turn_b is None or shared.has_turn_b is None:
                turn_safe = torch.zeros(B, device=dev, dtype=torch.float32)
            else:
                turn_safe = ((shared.turn_b[:, 3] <= 0.0) & shared.has_turn_b).float()
            safe = turn_safe * nearly_won
            relic_vals = torch.stack([
                optimal.float(), (one.float() * safe[b_tok]), (two.float() * safe[b_tok]),
                optimal.float() + 0.5 * one.float(),
            ], dim=1)
            relic_b = torch.zeros(B + sink_b, 4, device=dev, dtype=torch.float32).index_add(
                0, torch.where(owned_relic, b_tok, sink_rows), relic_vals
            )[:B]

            # Cycle/deck densities. Static weighted sums are pooled independently of zone membership,
            # so compute them directly from each zone mask rather than from the mixed card pool above.
            weighted = count.unsqueeze(1) * static
            cycle_static = torch.zeros(B + sink_b, N_CARD_STATIC, device=dev, dtype=torch.float32).index_add(
                0, torch.where(cycle, b_tok, sink_rows), weighted
            )[:B]
            deck_static = torch.zeros(B + sink_b, N_CARD_STATIC, device=dev, dtype=torch.float32).index_add(
                0, torch.where(deck, b_tok, sink_rows), weighted
            )[:B]
            cycle_den = cycle_n.clamp_min(1.0)
            deck_den = deck_n.clamp_min(1.0)
            cycle_ratio = cycle_static / cycle_den.unsqueeze(1)
            deck_ratio = deck_static / deck_den.unsqueeze(1)
            combo_density = (cycle_ratio[:, C_EXHAUST_TEXT] + cycle_ratio[:, C_DRAW]
                             + cycle_ratio[:, C_ZERO]) / 3.0
            draw_damage_density = draw_attack_est / draw_n.clamp_min(1.0)

            features = torch.stack([
                combat_f,
                _symlog(draw_n), _symlog(draw_attacks), draw_attacks / draw_n.clamp_min(1.0),
                _symlog(expected_draw), _symlog(hand_attack_est), _symlog(hand_block),
                _symlog(enemy_total), _symlog(enemy_min), _symlog(margin_min), _symlog(margin_total),
                _symlog(draw_n / 5.0), shared.seat_b[:, S_ENERGY].clamp_min(0.0), _symlog(strength_b),
                _symlog(vuln_b), nearly_won, turn_safe,
                (relic_b[:, 0] > 0.0).float(), relic_b[:, 1].clamp(max=1.0), relic_b[:, 2].clamp(max=1.0),
                relic_b[:, 3].clamp(max=2.0),
                _symlog(cycle_n), (cycle_n <= 5.0).float(), (cycle_n <= 10.0).float(),
                (cycle_n <= 15.0).float(),
                cycle_ratio[:, C_BASIC], cycle_ratio[:, C_BAD], cycle_ratio[:, C_EXHAUST_KW],
                cycle_ratio[:, C_EXHAUST_TEXT], cycle_ratio[:, C_DRAW], cycle_ratio[:, C_ZERO],
                deck_ratio[:, C_BASIC], deck_ratio[:, C_BAD], deck_ratio[:, C_EXHAUST_KW],
                deck_ratio[:, C_EXHAUST_TEXT], deck_ratio[:, C_DRAW], deck_ratio[:, C_ZERO],
                _symlog(exhaust_n), _symlog(hand_n), _symlog(discard_n), _symlog(enemy_count),
                (margin_min >= 0.0).float(), (margin_total >= 0.0).float(), combo_density,
                _symlog(draw_damage_density),
            ], dim=1)
            # Cycle/deck features remain active outside combat; combat-only features are zeroed there.
            features = features * torch.where(
                combat_b.unsqueeze(1), self._ones_mask, self._noncombat_mask
            )
            return features

    def forward(self, types: Tensor, raw: Tensor, rel: Tensor, dest: Tensor, B: int, T: int,
                out_dtype: torch.dtype, *, shared: MechShared | None = None) -> tuple[Tensor, Tensor, Tensor]:
        features = self.extract_features(types, raw, rel, dest, B, T, shared=shared).to(out_dtype)
        ent = torch.zeros((types.shape[0], self.d_model), device=types.device, dtype=out_dtype)
        return (
            ent,
            F.linear(features, self.global_in.weight.to(out_dtype)),
            F.linear(features, self.global_post.weight.to(out_dtype)),
        )
