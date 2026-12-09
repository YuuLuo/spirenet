"""Zero-initialized pure-Python Silent Shiv Control v1 module (``model.silent_shiv_v1``).

Stacks cleanly ON TOP OF ``SilentControlV1Module`` and ``SilentControlV2Module`` (preserving
ALL pre-trained weights bit-for-bit at Step 0 via zero-initialized output projections:
``LayerNorm(no-affine) -> Linear(F, H) -> GELU(tanh) -> zero-init Linear(H, d_model, bias=False)``)
to resolve the three structural Silent Shiv/Accuracy architectural blind spots:

1. **Branch 1 — Combat Acting-Seat ``Zone.HAND`` ``Ent.CARD`` (18 -> 48 -> ``d_model``)**:
   - Full-deck Shiv engine visibility across ALL combat zones (``HAND + DRAW + DISCARD + PLAY``)
     plus active ``INFINITE_BLADES_POWER``, fixing ``silent_control_v1``'s hand-only count.
   - Same-turn counterfactual damage & ordering signals for ``ACCURACY``, ``PHANTOM_BLADES``,
     and ``FAN_OF_KNIVES``: immediate same-turn damage gain across energy-feasible Shiv/gen
     cards in hand, rest-of-fight deck scaling, and a sharp ``play_buff_first_warn`` signal
     on ``SHIV`` / Shiv generators whenever a playable buff sits unplayed in hand.
   - Hand-overflow Shiv burn warning (``hand_size - 1 + gen_shivs > 10``), ``KNIFE_TRAP``
     exhausted-Shiv count & 0-Shiv guard, ``STORM_OF_STEEL`` low-hand & unplayed-Accuracy guard,
     and ``FINISHER`` pre-Shiv ordering signal.
   - Defensive / Poison-lethal safety context (``under_threat``, ``all_foes_poison_lethal``)
     so the network balances playing 1E Powers against lethal block turns.

2. **Branch 2 — Combat ``Zone.CHOICE`` ``Ent.CARD`` (8 -> 32 -> ``d_model``)**:
   - Explicit Shiv-core keep signals during combat discard prompts (``TO_DISCARD`` /
     ``GAMBLING_CHIP`` / ``GAMBLERS_BREW``), protecting ``ACCURACY``, ``PHANTOM_BLADES``,
     ``FAN_OF_KNIVES``, and Shiv generators when the deck has an active Shiv engine.

3. **Branch 3 — Out-of-Combat Candidate ``Ent.CARD`` (10 -> 48 -> ``d_model``)**:
   - Active on ``Zone.OFFER`` / ``Zone.CHOICE`` / ``Zone.DECK`` outside combat
     (``CARD_REWARD``, ``SHOP``, ``REST`` upgrade, ``CARD_SELECT`` upgrade/pick).
   - Crosses candidate card role (``ACCURACY``, Shiv generator, ``PHANTOM_BLADES``/``FAN_OF_KNIVES``/
     ``INFINITE_BLADES``) with full ``Zone.DECK`` counts (``deck_shiv_gen_cnt``, ``deck_acc_cnt``,
     ``deck_pb_cnt``, ``deck_poison_cnt``) and upgrade-prompt context.

All operations use static padded tensor shapes (ZERO ``.item()``, ZERO host syncs, ZERO Python
loops over ``B``/``T``) with exact ``0.0`` Step-0 forward parity on CPU and CUDA.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .schema import (
    CardCol,
    CardSelectSub,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    IntentCol,
    Kind,
    PowerCol,
    SeatCol,
    Zone,
)
from .tokenize import SYMLOG_CLIP, Ent, TokenLayout
from .vocab import Catalog, Vocab

SILENT_SHIV_V1_INIT_SEED = 0x53494C53  # "SILS"
SHIV1_HAND_DIM = 18
SHIV1_HAND_HIDDEN = 48
SHIV1_CHOICE_DIM = 8
SHIV1_CHOICE_HIDDEN = 32
SHIV1_MACRO_DIM = 10
SHIV1_MACRO_HIDDEN = 48
_SS_SINK = 256

_KW_BIT_UNPLAYABLE = 3  # CardKeyword.Unplayable = 4

_SHIV_GEN_BASE_UPG: Mapping[str, tuple[float, float]] = {
    "BLADE_DANCE": (3.0, 4.0),
    "CLOAK_AND_DAGGER": (1.0, 2.0),
    "LEADING_STRIKE": (2.0, 2.0),
    "UP_MY_SLEEVE": (3.0, 4.0),
    "HIDDEN_DAGGERS": (2.0, 2.0),
    "BLADE_OF_INK": (2.0, 3.0),
    "BLADE_SYMPHONY": (2.0, 2.0),
    "FAN_OF_KNIVES": (4.0, 5.0),
}
_POISON_CARDS: frozenset[str] = frozenset({
    "DEADLY_POISON",
    "POISONED_STAB",
    "NOXIOUS_FUMES",
    "BOUNCING_FLASK",
    "CORROSIVE_WAVE",
    "BUBBLE_BUBBLE",
    "HAZE",
    "OUTBREAK",
    "SNAKEBITE",
    "ACCELERANT",
    "MIRAGE",
    "ENVENOM",
})

# Card metadata columns (n_card_rows, _SS_CARD_COLS)
_S_SHIV_BASE = 0
_S_SHIV_UPG = 1
_S_IS_SHIV = 2
_S_IS_SHIV_GEN = 3
_S_IS_ACCURACY = 4
_S_IS_PHANTOM = 5
_S_IS_FAN = 6
_S_IS_INF_BLADES = 7
_S_IS_STORM = 8
_S_IS_KNIFE_TRAP = 9
_S_IS_FINISHER = 10
_S_IS_POISON = 11
_SS_CARD_COLS = 12


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-SYMLOG_CLIP, SYMLOG_CLIP)


def _lookup_id(vocab: Vocab | None, cat: str, *names: str) -> int:
    if vocab is None or cat not in vocab.categories:
        return 0
    idx = vocab[cat].index
    for nm in names:
        v = idx.get(nm)
        if v is not None and v > 0:
            return int(v)
    return 0


def build_silent_shiv_card_table(catalog: Catalog | None, n_card_rows: int) -> np.ndarray:
    tbl = np.zeros((n_card_rows, _SS_CARD_COLS), dtype=np.float32)
    if catalog is None:
        return tbl
    vocab = catalog.vocab
    c_idx = vocab["card"].index if "card" in vocab.categories else {}

    def _cid(name: str) -> int:
        v = c_idx.get(name, 0)
        return int(v) if 0 < v < n_card_rows else 0

    for nm, (b0, b1) in _SHIV_GEN_BASE_UPG.items():
        cid = _cid(nm)
        if cid:
            tbl[cid, _S_SHIV_BASE] = b0
            tbl[cid, _S_SHIV_UPG] = b1
            tbl[cid, _S_IS_SHIV_GEN] = 1.0

    for nm, col in (
        ("SHIV", _S_IS_SHIV),
        ("ACCURACY", _S_IS_ACCURACY),
        ("PHANTOM_BLADES", _S_IS_PHANTOM),
        ("FAN_OF_KNIVES", _S_IS_FAN),
        ("INFINITE_BLADES", _S_IS_INF_BLADES),
        ("STORM_OF_STEEL", _S_IS_STORM),
        ("KNIFE_TRAP", _S_IS_KNIFE_TRAP),
        ("FINISHER", _S_IS_FINISHER),
    ):
        cid = _cid(nm)
        if cid:
            tbl[cid, col] = 1.0
            if nm in ("INFINITE_BLADES", "STORM_OF_STEEL"):
                tbl[cid, _S_IS_SHIV_GEN] = 1.0

    for nm in _POISON_CARDS:
        cid = _cid(nm)
        if cid:
            tbl[cid, _S_IS_POISON] = 1.0

    return tbl


class SilentShivControlV1Module(nn.Module):
    """Zero-initialized 3-branch Silent Shiv/Accuracy tactical & macro residual module."""

    def __init__(self, layout: TokenLayout, catalog: Catalog | None, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

        # Global / Decision / Seat / Creature / Card / Power / Intent slots
        self._g_in_combat = layout.slot(Ent.GLOBAL, G.IN_COMBAT)
        self._g_kind_sub = layout.derived_slot[Ent.GLOBAL]["kind_sub"]

        self._dec_kind = layout.slot(Ent.DECISION, G.KIND)
        self._dec_act_seat = layout.slot(Ent.DECISION, G.ACTING_SEAT)
        self._dec_prompt_key = layout.slot(Ent.DECISION, G.PROMPT_KEY)

        self._seat_idx = layout.slot(Ent.SEAT, SeatCol.SEAT)
        self._seat_energy = layout.slot(Ent.SEAT, SeatCol.ENERGY)

        self._cre_kind = layout.slot(Ent.CREATURE, CreatureCol.KIND)
        self._cre_seat = layout.slot(Ent.CREATURE, CreatureCol.SEAT)
        self._cre_alive = layout.slot(Ent.CREATURE, CreatureCol.ALIVE)
        self._cre_hp = layout.slot(Ent.CREATURE, CreatureCol.HP)
        self._cre_block = layout.slot(Ent.CREATURE, CreatureCol.BLOCK)

        self._c_zone = layout.slot(Ent.CARD, CardCol.ZONE)
        self._c_seat = layout.slot(Ent.CARD, CardCol.SEAT)
        self._c_count = layout.slot(Ent.CARD, CardCol.COUNT)
        self._c_cid = layout.slot(Ent.CARD, CardCol.CARD_ID)
        self._c_upg = layout.slot(Ent.CARD, CardCol.UPGRADE_LEVEL)
        self._c_ecost = layout.slot(Ent.CARD, CardCol.ENERGY_COST)
        self._c_cflags = layout.slot(Ent.CARD, CardCol.COST_FLAGS)
        self._c_kw = layout.slot(Ent.CARD, CardCol.KEYWORD_BITS)
        self._c_unplay = layout.slot(Ent.CARD, CardCol.UNPLAYABLE_REASON)

        self._pw_pid = layout.slot(Ent.POWER, PowerCol.POWER_ID)
        self._pw_amt = layout.slot(Ent.POWER, PowerCol.AMOUNT)

        self._in_dmg0 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT0)
        self._in_dmg1 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT1)
        self._in_dmg2 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT2)
        self._in_dmg3 = layout.slot(Ent.INTENT, IntentCol.DMG_SEAT3)
        self._in_hits = layout.slot(Ent.INTENT, IntentCol.HITS)

        vocab = None if catalog is None else catalog.vocab
        n_card_rows = max(int(layout.regions["card"][1]), 1)
        card_tbl = build_silent_shiv_card_table(catalog, n_card_rows)
        self.register_buffer("card_tbl", torch.from_numpy(card_tbl), persistent=False)

        # Vocab IDs (0 = PAD, safe no-op if absent)
        self._id_pw_accuracy = _lookup_id(vocab, "power", "ACCURACY_POWER")
        self._id_pw_phantom = _lookup_id(vocab, "power", "PHANTOM_BLADES_POWER")
        self._id_pw_inf_blades = _lookup_id(vocab, "power", "INFINITE_BLADES_POWER")
        self._id_pw_fan = _lookup_id(vocab, "power", "FAN_OF_KNIVES_POWER")
        self._id_pw_poison = _lookup_id(vocab, "power", "POISON_POWER")
        self._id_pw_accelerant = _lookup_id(vocab, "power", "ACCELERANT_POWER")
        self._id_pw_envenom = _lookup_id(vocab, "power", "ENVENOM_POWER")
        self._id_pw_afterimage = _lookup_id(vocab, "power", "AFTERIMAGE_POWER")

        self._pk_to_discard = _lookup_id(vocab, "prompt_key", "card_selection/TO_DISCARD")
        self._pk_gambling_chip = _lookup_id(vocab, "prompt_key", "relics/GAMBLING_CHIP.selectionScreenPrompt")
        self._pk_gamblers_brew = _lookup_id(vocab, "prompt_key", "potions/GAMBLERS_BREW.selectionScreenPrompt")
        self._pk_mock_discard = _lookup_id(vocab, "prompt_key", "cards/MOCK_SKILL_CARD.discardSelectionPrompt")

        # 3 zero-init residual branches
        self.hand_norm = nn.LayerNorm(SHIV1_HAND_DIM, elementwise_affine=False)
        self.hand_in = nn.Linear(SHIV1_HAND_DIM, SHIV1_HAND_HIDDEN)
        self.hand_out = nn.Linear(SHIV1_HAND_HIDDEN, d_model, bias=False)

        self.choice_norm = nn.LayerNorm(SHIV1_CHOICE_DIM, elementwise_affine=False)
        self.choice_in = nn.Linear(SHIV1_CHOICE_DIM, SHIV1_CHOICE_HIDDEN)
        self.choice_out = nn.Linear(SHIV1_CHOICE_HIDDEN, d_model, bias=False)

        self.macro_norm = nn.LayerNorm(SHIV1_MACRO_DIM, elementwise_affine=False)
        self.macro_in = nn.Linear(SHIV1_MACRO_DIM, SHIV1_MACRO_HIDDEN)
        self.macro_out = nn.Linear(SHIV1_MACRO_HIDDEN, d_model, bias=False)

        self.reset_deterministic(0.02)

    def reset_deterministic(self, init_std: float) -> None:
        g = torch.Generator(device="cpu").manual_seed(SILENT_SHIV_V1_INIT_SEED)
        for lin_in, lin_out in (
            (self.hand_in, self.hand_out),
            (self.choice_in, self.choice_out),
            (self.macro_in, self.macro_out),
        ):
            w = torch.empty(lin_in.weight.shape, dtype=torch.float32).normal_(0.0, init_std, generator=g)
            with torch.no_grad():
                lin_in.weight.copy_(w.to(lin_in.weight.dtype))
                if lin_in.bias is not None:
                    lin_in.bias.zero_()
                lin_out.weight.zero_()

    def _accum_pw_int(
        self,
        src_types: Tensor,
        src_raw: Tensor,
        src_owner: Tensor,
        is_act_player_flat: Tensor,
        is_foe_alive_flat: Tensor,
        act_seat_b: Tensor,
        B: int,
        T: int,
        BT: int,
        player_pw_b: Tensor,
        foe_poison_flat: Tensor,
        incoming_dmg_b: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        dev = src_types.device
        M = src_types.shape[0]
        sink = _SS_SINK if dev.type == "cuda" else 1
        sink_b_rows = B + (torch.arange(M, device=dev) & (sink - 1))
        sink_bt_rows = BT + (torch.arange(M, device=dev) & (sink - 1))

        own_valid = (src_owner >= 0) & (src_owner < BT)
        own_safe = torch.where(own_valid, src_owner, 0)
        b_src = (own_safe // T).clamp(0, B - 1)

        is_pw = (src_types == int(Ent.POWER)) & own_valid
        pw_pid = src_raw[:, self._pw_pid].long()
        pw_amt = src_raw[:, self._pw_amt].float().clamp_min(0.0)
        pw_on_p = is_pw & is_act_player_flat[own_safe]
        pw_on_e = is_pw & is_foe_alive_flat[own_safe]

        def _peq(pid: int) -> Tensor:
            return (pw_pid > 0) & (pw_pid == pid)

        # Player powers (7 dims: acc, pb, inf_blades, fan, accelerant, envenom, afterimage)
        p_vals = torch.stack(
            [
                torch.where(_peq(self._id_pw_accuracy), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_phantom), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_inf_blades), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_fan), pw_amt.clamp_min(1.0), 0.0),
                torch.where(_peq(self._id_pw_accelerant), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_envenom), pw_amt, 0.0),
                torch.where(_peq(self._id_pw_afterimage), pw_amt, 0.0),
            ],
            dim=1,
        ) * pw_on_p.float().unsqueeze(1)
        player_pw_b = player_pw_b + torch.zeros((B + sink, 7), device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_p, b_src, sink_b_rows), p_vals
        )[:B]

        e_pois = torch.where(pw_on_e & _peq(self._id_pw_poison), pw_amt, 0.0)
        foe_poison_flat = foe_poison_flat + torch.zeros(BT + sink, device=dev, dtype=torch.float32).index_add(
            0, torch.where(pw_on_e, own_safe, sink_bt_rows), e_pois
        )[:BT]

        # Incoming attack damage to acting seat
        is_int_e = (src_types == int(Ent.INTENT)) & own_valid & is_foe_alive_flat[own_safe]
        seat_s = act_seat_b[b_src]
        d0 = src_raw[:, self._in_dmg0].float()
        d1 = src_raw[:, self._in_dmg1].float()
        d2 = src_raw[:, self._in_dmg2].float()
        d3 = src_raw[:, self._in_dmg3].float()
        dmg_s = torch.where(
            seat_s == 0, d0, torch.where(seat_s == 1, d1, torch.where(seat_s == 2, d2, d3))
        ).clamp_min(0.0)
        hits_s = src_raw[:, self._in_hits].float().clamp_min(1.0)
        inc_s = torch.where(is_int_e & (dmg_s > 0.0), dmg_s * hits_s, 0.0)
        incoming_dmg_b = incoming_dmg_b + torch.zeros(B + sink, device=dev, dtype=torch.float32).index_add(
            0, torch.where(is_int_e, b_src, sink_b_rows), inc_s
        )[:B]

        return player_pw_b, foe_poison_flat, incoming_dmg_b

    def extract_features(
        self,
        tok_types: Tensor,
        tok_raw: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        dtype: torch.dtype,
        *,
        tok_owner: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = tok_types.device
        with torch.no_grad():
            tt = tok_types.view(B, T)
            tr = tok_raw.view(B, T, -1)

            # ---- 1. GLOBAL / DECISION / SEAT ----
            is_glob_bt = tt == int(Ent.GLOBAL)
            in_combat_b = torch.where(is_glob_bt, tr[:, :, self._g_in_combat].long(), 0).sum(dim=1) > 0
            kind_sub_b = torch.where(is_glob_bt, tr[:, :, self._g_kind_sub].long(), 0).sum(dim=1) & 15

            is_dec_bt = tt == int(Ent.DECISION)
            act_seat_b = torch.where(is_dec_bt, tr[:, :, self._dec_act_seat].long().clamp(0, 3), 0).sum(dim=1)
            act_seat_b1 = act_seat_b.unsqueeze(1)
            dec_kind_b = torch.where(is_dec_bt, tr[:, :, self._dec_kind].long(), 0).sum(dim=1)
            pk_b = torch.where(is_dec_bt, tr[:, :, self._dec_prompt_key].long(), 0).sum(dim=1)

            is_card_select_b = dec_kind_b == int(Kind.CARD_SELECT)
            is_rest_b = dec_kind_b == int(Kind.REST)
            is_offer_kind_b = (dec_kind_b == int(Kind.CARD_REWARD)) | (dec_kind_b == int(Kind.SHOP)) | (dec_kind_b == int(Kind.BUNDLE))
            is_upgrade_ctx_b = is_rest_b | (is_card_select_b & (kind_sub_b == int(CardSelectSub.DECK_UPGRADE)))
            is_disc_prompt_b = (
                is_card_select_b
                & (
                    (kind_sub_b == int(CardSelectSub.HAND_DISCARD))
                    | (
                        (pk_b > 0)
                        & (
                            (pk_b == self._pk_to_discard)
                            | (pk_b == self._pk_gambling_chip)
                            | (pk_b == self._pk_gamblers_brew)
                            | (pk_b == self._pk_mock_discard)
                        )
                    )
                )
            )

            is_seat_bt = (tt == int(Ent.SEAT)) & (tr[:, :, self._seat_idx].long() == act_seat_b1)
            act_energy_b = torch.where(is_seat_bt, tr[:, :, self._seat_energy].float().clamp_min(0.0), 0.0).sum(dim=1)

            # ---- 2. CREATURES & POWERS ----
            is_cre_bt = tt == int(Ent.CREATURE)
            cre_kind_bt = tr[:, :, self._cre_kind].long()
            cre_seat_bt = tr[:, :, self._cre_seat].long()
            cre_alive_bt = tr[:, :, self._cre_alive].long() > 0
            cre_hp_bt = tr[:, :, self._cre_hp].float().clamp_min(0.0)
            cre_blk_bt = tr[:, :, self._cre_block].float().clamp_min(0.0)

            is_act_player_bt = is_cre_bt & (cre_kind_bt == int(CreatureKind.PLAYER)) & (cre_seat_bt == act_seat_b1)
            act_block_b = torch.where(is_act_player_bt, cre_blk_bt, 0.0).sum(dim=1)
            is_foe_alive_bt = is_cre_bt & (cre_kind_bt == int(CreatureKind.ENEMY)) & cre_alive_bt & (cre_hp_bt > 0.5)
            n_alive_foes_b = is_foe_alive_bt.float().sum(dim=1)

            player_pw_b = torch.zeros((B, 7), device=dev, dtype=torch.float32)
            foe_poison_flat = torch.zeros(BT, device=dev, dtype=torch.float32)
            incoming_dmg_b = torch.zeros(B, device=dev, dtype=torch.float32)

            is_act_p_flat = is_act_player_bt.reshape(BT)
            is_foe_flat = is_foe_alive_bt.reshape(BT)
            if kid_types is not None and kid_raw is not None and kid_owner is not None and kid_types.numel() > 0:
                player_pw_b, foe_poison_flat, incoming_dmg_b = self._accum_pw_int(
                    kid_types, kid_raw, kid_owner, is_act_p_flat, is_foe_flat, act_seat_b,
                    B, T, BT, player_pw_b, foe_poison_flat, incoming_dmg_b,
                )
            if tok_owner is not None:
                player_pw_b, foe_poison_flat, incoming_dmg_b = self._accum_pw_int(
                    tok_types, tok_raw, tok_owner, is_act_p_flat, is_foe_flat, act_seat_b,
                    B, T, BT, player_pw_b, foe_poison_flat, incoming_dmg_b,
                )

            acc_pw_b = player_pw_b[:, 0]
            pb_pw_b = player_pw_b[:, 1]
            ib_pw_b = player_pw_b[:, 2]
            fan_pw_b = player_pw_b[:, 3]
            accel_pw_b = player_pw_b[:, 4]
            envenom_pw_b = player_pw_b[:, 5]
            afterimage_pw_b = player_pw_b[:, 6]

            # Exact uncapped Poison EOT lethality guard (prevents reckless 1E Accuracy when Poison already wins)
            foe_pois_bt = foe_poison_flat.view(B, T)
            trig_b1 = (1.0 + accel_pw_b).unsqueeze(1)
            k_p = torch.minimum(foe_pois_bt, trig_b1)
            eot_p = k_p * foe_pois_bt - 0.5 * k_p * (k_p - 1.0)
            any_nonlethal_foe_b = (is_foe_alive_bt & (eot_p < cre_hp_bt - 0.5)).any(dim=1)
            all_foes_poison_lethal_b = (n_alive_foes_b > 0.5) & (~any_nonlethal_foe_b)
            under_threat_b = (incoming_dmg_b > act_block_b + 0.5).float()
            heavy_threat_b = ((incoming_dmg_b - act_block_b).clamp_min(0.0) / 20.0).clamp(0.0, 2.0)

            # ---- 3. CARD TABLE LOOKUP (B, T) ----
            is_card_bt = tt == int(Ent.CARD)
            c_zone_bt = tr[:, :, self._c_zone].long()
            c_seat_bt = tr[:, :, self._c_seat].long()
            c_cnt_bt = tr[:, :, self._c_count].float().clamp_min(1.0)
            c_cid_bt = tr[:, :, self._c_cid].long().clamp(0, self.card_tbl.shape[0] - 1)
            c_upg_bt = tr[:, :, self._c_upg].float().clamp_min(0.0)
            c_ecost_raw = tr[:, :, self._c_ecost].float()
            c_ecost_bt = c_ecost_raw.clamp_min(0.0)
            c_cflags_bt = tr[:, :, self._c_cflags].long()
            c_kw_bt = tr[:, :, self._c_kw].long()
            c_unplay_bt = tr[:, :, self._c_unplay].long()

            cm = self.card_tbl[c_cid_bt]  # (B, T, _SS_CARD_COLS)
            is_shiv = cm[:, :, _S_IS_SHIV] > 0.5
            is_shiv_gen = cm[:, :, _S_IS_SHIV_GEN] > 0.5
            is_acc = cm[:, :, _S_IS_ACCURACY] > 0.5
            is_pb = cm[:, :, _S_IS_PHANTOM] > 0.5
            is_fan = cm[:, :, _S_IS_FAN] > 0.5
            is_ib = cm[:, :, _S_IS_INF_BLADES] > 0.5
            is_storm = cm[:, :, _S_IS_STORM] > 0.5
            is_kt = cm[:, :, _S_IS_KNIFE_TRAP] > 0.5
            is_fin = cm[:, :, _S_IS_FINISHER] > 0.5
            is_pois_c = cm[:, :, _S_IS_POISON] > 0.5

            c_costs_x = (c_cflags_bt & int(CostFlag.COSTS_X)) != 0
            c_unplay_kw = (c_kw_bt & (1 << _KW_BIT_UNPLAYABLE)) != 0

            seat_ok_bt = (c_seat_bt == act_seat_b1) | (c_seat_bt < 0)
            is_hand_bt = is_card_bt & (c_zone_bt == int(Zone.HAND)) & seat_ok_bt & in_combat_b.unsqueeze(1)
            is_hand_f = is_hand_bt.float()
            hand_size_b = is_hand_f.sum(dim=1)

            can_play_bt = (
                is_hand_bt
                & (~c_unplay_kw)
                & (c_unplay_bt == 0)
                & (c_costs_x | (c_ecost_raw <= act_energy_b.unsqueeze(1) + 0.5))
            )
            can_play_f = can_play_bt.float()

            # Full-deck combat counts (HAND + DRAW + DISCARD + PLAY) + active InfiniteBlades
            in_comb_pile_bt = (
                is_card_bt
                & seat_ok_bt
                & in_combat_b.unsqueeze(1)
                & (
                    (c_zone_bt == int(Zone.HAND))
                    | (c_zone_bt == int(Zone.DRAW))
                    | (c_zone_bt == int(Zone.DISCARD))
                    | (c_zone_bt == int(Zone.PLAY))
                )
            )
            comb_cnt_f = torch.where(in_comb_pile_bt, c_cnt_bt, 0.0)
            deck_shiv_gen_comb_b = (comb_cnt_f * is_shiv_gen.float()).sum(dim=1) + 2.0 * ib_pw_b.clamp(0.0, 2.0)
            deck_acc_comb_b = (comb_cnt_f * is_acc.float()).sum(dim=1) + (acc_pw_b / 4.0).clamp(0.0, 4.0)

            is_exh_bt = is_card_bt & seat_ok_bt & in_combat_b.unsqueeze(1) & (c_zone_bt == int(Zone.EXHAUST))
            exhaust_shiv_cnt_b = torch.where(is_exh_bt & is_shiv, c_cnt_bt, 0.0).sum(dim=1)

            # ---- 4. Branch 1: Combat HAND (18 dims) ----
            card_gen_shivs = (
                torch.where(c_upg_bt > 0.5, cm[:, :, _S_SHIV_UPG], cm[:, :, _S_SHIV_BASE])
                + is_storm.float() * (hand_size_b.unsqueeze(1) - 1.0).clamp_min(0.0)
            )
            # Energy-feasible Shiv hits in hand THIS turn
            # (a) Right now at current energy:
            hand_shiv_now_b = (can_play_f * (is_shiv.float() + card_gen_shivs)).sum(dim=1)
            # (b) After spending 1E on a playable Accuracy / PhantomBlades:
            rem_e_after_1 = (act_energy_b - 1.0).clamp_min(0.0).unsqueeze(1)
            can_play_after_1 = (
                can_play_bt & (c_costs_x | (c_ecost_bt <= rem_e_after_1 + 0.5))
            ).float()
            # Exclude FanOfKnives itself if we check Accuracy before it, etc.
            shiv_hits_after_1e_b = (
                can_play_after_1 * (is_shiv.float() + torch.where(is_acc | is_pb, 0.0, card_gen_shivs))
            ).sum(dim=1)

            # Playable unplayed buff powers currently sitting in hand
            playable_acc_bt = can_play_bt & is_acc
            playable_pb_bt = can_play_bt & is_pb
            playable_fan_bt = can_play_bt & is_fan
            has_playable_acc_b = playable_acc_bt.any(dim=1)
            has_playable_pb_b = playable_pb_bt.any(dim=1)
            has_playable_fan_b = playable_fan_bt.any(dim=1)
            max_playable_acc_amt_b = torch.where(
                playable_acc_bt, torch.where(c_upg_bt > 0.5, 6.0, 4.0), 0.0
            ).amax(dim=1)
            min_acc_cost_b = torch.where(playable_acc_bt, c_ecost_bt, 99.0).amin(dim=1)
            min_pb_cost_b = torch.where(playable_pb_bt, c_ecost_bt, 99.0).amin(dim=1)
            min_fan_cost_b = torch.where(playable_fan_bt, c_ecost_bt, 99.0).amin(dim=1)

            # Per-card immediate & scaling values for Accuracy / PhantomBlades / FanOfKnives / InfiniteBlades
            acc_per_shiv = torch.where(c_upg_bt > 0.5, 6.0, 4.0)
            pb_bonus_val = torch.where(c_upg_bt > 0.5, 11.0, 8.0)

            f0_acc_imm_dmg = is_acc.float() * _symlog(acc_per_shiv * shiv_hits_after_1e_b.unsqueeze(1))
            f1_acc_deck_scale = (
                is_acc.float()
                * (acc_per_shiv / 6.0)
                * (deck_shiv_gen_comb_b.unsqueeze(1) / 4.0).clamp(0.0, 2.5)
                * (~all_foes_poison_lethal_b).float().unsqueeze(1)
            )
            f2_pb_imm_scale = (
                is_pb.float()
                * (pb_bonus_val / 11.0)
                * (
                    (shiv_hits_after_1e_b > 0.5).float().unsqueeze(1)
                    + 0.5 * (deck_shiv_gen_comb_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0)
                )
            )
            f3_fan_val = (
                is_fan.float()
                * ((n_alive_foes_b >= 1.5).float().unsqueeze(1) + 0.5 * (deck_shiv_gen_comb_b.unsqueeze(1) / 4.0).clamp(0.0, 2.0))
            )
            f4_ib_val = is_ib.float() * (1.0 + _symlog(acc_pw_b + pb_pw_b + envenom_pw_b + afterimage_pw_b).unsqueeze(1))

            # Sharp ordering warnings on SHIV and Shiv generators when a buff is playable FIRST
            is_shiv_or_gen_nonbuff = is_shiv | (is_shiv_gen & (~is_fan))
            can_afford_acc_then_this = (
                has_playable_acc_b.unsqueeze(1)
                & (c_ecost_bt + min_acc_cost_b.unsqueeze(1) <= act_energy_b.unsqueeze(1) + 0.5)
            )
            can_afford_pb_then_this = (
                has_playable_pb_b.unsqueeze(1)
                & (c_ecost_bt + min_pb_cost_b.unsqueeze(1) <= act_energy_b.unsqueeze(1) + 0.5)
            )
            can_afford_fan_then_this = (
                has_playable_fan_b.unsqueeze(1)
                & (n_alive_foes_b >= 1.5).unsqueeze(1)
                & (c_ecost_bt + min_fan_cost_b.unsqueeze(1) <= act_energy_b.unsqueeze(1) + 0.5)
            )
            # Playing 0E Shiv before playable Accuracy/PB ALWAYS forfeits damage; playing generator before buff forfeits if enough energy for both
            shiv_card_hits = is_shiv.float() + torch.where(is_fan, 0.0, card_gen_shivs)
            f5_warn_acc_first = (
                is_shiv_or_gen_nonbuff.float()
                * can_afford_acc_then_this.float()
                * _symlog(max_playable_acc_amt_b.unsqueeze(1) * shiv_card_hits.clamp_min(1.0))
            )
            f6_warn_pb_or_fan_first = (
                is_shiv_or_gen_nonbuff.float()
                * (can_afford_pb_then_this.float() + 0.7 * can_afford_fan_then_this.float())
            )

            # Hand overflow warning on Shiv generators (hand_size - 1 + gen_shivs > 10)
            overflow_cnt = ((hand_size_b.unsqueeze(1) - 1.0 + card_gen_shivs) - 10.0).clamp_min(0.0)
            f7_overflow_warn = (card_gen_shivs > 0.5).float() * (~is_storm).float() * (overflow_cnt / 4.0).clamp(0.0, 2.0)

            # KnifeTrap exhaust count & 0-Shiv guard
            f8_kt_val = is_kt.float() * _symlog(exhaust_shiv_cnt_b.unsqueeze(1))
            f9_kt_zero_warn = is_kt.float() * (exhaust_shiv_cnt_b < 0.5).float().unsqueeze(1)

            # StormOfSteel hand value, wasteful low-hand warn, and burning unplayed Accuracy warn
            f10_storm_val = is_storm.float() * ((hand_size_b.unsqueeze(1) - 1.0).clamp_min(0.0) / 8.0).clamp(0.0, 1.5)
            f11_storm_warn = is_storm.float() * (
                (hand_size_b <= 2.5).float().unsqueeze(1) + has_playable_acc_b.float().unsqueeze(1)
            )

            # Finisher ordering (wait until playable Shivs/gens in hand are played first!)
            f12_finisher_wait = is_fin.float() * _symlog(hand_shiv_now_b.unsqueeze(1))

            # Boosted Shiv damage per hit (active Accuracy + PhantomBlades + FanOfKnives)
            f13_shiv_dmg_scale = (
                (is_shiv | is_shiv_gen).float()
                * _symlog(4.0 + acc_pw_b.unsqueeze(1) + 0.5 * pb_pw_b.unsqueeze(1) + 2.0 * (fan_pw_b > 0.5).float().unsqueeze(1))
            )
            # Full-deck Shiv engine density & active Accuracy context
            f14_deck_shiv_ctx = (deck_shiv_gen_comb_b.unsqueeze(1) / 4.0).clamp(0.0, 2.5).expand(B, T)
            f15_deck_acc_ctx = (deck_acc_comb_b.unsqueeze(1) / 2.0).clamp(0.0, 2.5).expand(B, T)
            # Safety context so model balances 1E Power vs lethal block / Poison-lethal end-turn
            f16_threat_ctx = (under_threat_b * (0.5 + 0.5 * heavy_threat_b)).unsqueeze(1).expand(B, T)
            f17_poison_lethal_ctx = all_foes_poison_lethal_b.float().unsqueeze(1).expand(B, T)

            # Restrict broadcast context cols (14..17) to Shiv-relevant cards or when deck has a Shiv engine
            shiv_card_or_engine = (
                is_shiv | is_shiv_gen | is_acc | is_pb | is_fan | is_ib | is_kt | is_fin
                | (deck_shiv_gen_comb_b.unsqueeze(1) >= 1.5)
                | (deck_acc_comb_b.unsqueeze(1) >= 0.5)
            ).float()
            hand_feats_bt = (
                torch.stack(
                    [
                        f0_acc_imm_dmg,
                        f1_acc_deck_scale,
                        f2_pb_imm_scale,
                        f3_fan_val,
                        f4_ib_val,
                        f5_warn_acc_first,
                        f6_warn_pb_or_fan_first,
                        f7_overflow_warn,
                        f8_kt_val,
                        f9_kt_zero_warn,
                        f10_storm_val,
                        f11_storm_warn,
                        f12_finisher_wait,
                        f13_shiv_dmg_scale,
                        f14_deck_shiv_ctx * shiv_card_or_engine,
                        f15_deck_acc_ctx * shiv_card_or_engine,
                        f16_threat_ctx * (is_acc | is_pb | is_fan | is_ib).float(),
                        f17_poison_lethal_ctx * (is_acc | is_pb | is_fan | is_ib | is_shiv_gen).float(),
                    ],
                    dim=-1,
                )
                * is_hand_f.unsqueeze(-1)
            )
            hand_mask = (is_hand_bt & (hand_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            hand_feats = hand_feats_bt.reshape(BT, SHIV1_HAND_DIM).to(dtype)

            # ---- 5. Branch 2: Combat Zone.CHOICE Discard Protection (8 dims) ----
            is_choice_bt = (
                is_card_bt
                & (c_zone_bt == int(Zone.CHOICE))
                & seat_ok_bt
                & in_combat_b.unsqueeze(1)
                & is_card_select_b.unsqueeze(1)
            )
            is_choice_f = is_choice_bt.float()
            is_disc_f = is_disc_prompt_b.float().unsqueeze(1).expand(B, T)
            is_payoff_c = (is_acc | is_pb | is_fan | is_ib).float()
            has_shiv_engine_b1 = (deck_shiv_gen_comb_b >= 1.5).float().unsqueeze(1)
            has_acc_engine_b1 = (deck_acc_comb_b >= 0.5).float().unsqueeze(1)

            choice_feats_bt = (
                torch.stack(
                    [
                        is_disc_f * is_payoff_c,
                        is_disc_f * is_acc.float(),
                        is_disc_f * is_shiv_gen.float(),
                        is_disc_f * is_shiv.float(),
                        is_payoff_c * (deck_shiv_gen_comb_b.unsqueeze(1) / 4.0).clamp(0.0, 2.5),
                        is_shiv_gen.float() * (deck_acc_comb_b.unsqueeze(1) / 2.0).clamp(0.0, 2.5),
                        is_disc_f * is_payoff_c * has_shiv_engine_b1,
                        is_disc_f * is_shiv_gen.float() * has_acc_engine_b1,
                    ],
                    dim=-1,
                )
                * is_choice_f.unsqueeze(-1)
            )
            choice_mask = (is_choice_bt & (choice_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            choice_feats = choice_feats_bt.reshape(BT, SHIV1_CHOICE_DIM).to(dtype)

            # ---- 6. Branch 3: Out-of-Combat Drafting & Upgrading (10 dims) ----
            out_combat_b1 = (~in_combat_b).unsqueeze(1)
            is_deck_ooc_bt = is_card_bt & (c_zone_bt == int(Zone.DECK)) & seat_ok_bt & out_combat_b1
            deck_cnt_f = torch.where(is_deck_ooc_bt, c_cnt_bt, 0.0)
            ooc_shiv_gen_b = (deck_cnt_f * is_shiv_gen.float()).sum(dim=1)
            ooc_acc_b = (deck_cnt_f * is_acc.float()).sum(dim=1)
            ooc_pb_b = (deck_cnt_f * is_pb.float()).sum(dim=1)
            ooc_poison_b = (deck_cnt_f * is_pois_c.float()).sum(dim=1)

            is_cand_ooc_bt = (
                is_card_bt
                & out_combat_b1
                & (
                    (c_zone_bt == int(Zone.OFFER))
                    | (c_zone_bt == int(Zone.CHOICE))
                    | (is_deck_ooc_bt & is_upgrade_ctx_b.unsqueeze(1))
                )
            )
            is_cand_f = is_cand_ooc_bt.float()
            is_unupg_f = (c_upg_bt < 0.5).float()
            is_offer_f = is_offer_kind_b.float().unsqueeze(1).expand(B, T)
            is_upg_ctx_f = is_upgrade_ctx_b.float().unsqueeze(1).expand(B, T)
            is_other_payoff = (is_pb | is_fan | is_ib).float()
            is_any_shiv_core = (is_acc | is_shiv_gen | is_pb | is_fan | is_ib).float()
            no_poison_b1 = (ooc_poison_b <= 1.5).float().unsqueeze(1)

            macro_feats_bt = (
                torch.stack(
                    [
                        is_offer_f * is_acc.float(),                                                        # 0
                        is_offer_f * is_shiv_gen.float(),                                                   # 1
                        is_offer_f * is_other_payoff,                                                       # 2
                        is_acc.float() * (ooc_shiv_gen_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),               # 3: Accuracy x deck Shiv gens
                        is_shiv_gen.float() * ((ooc_acc_b + 0.5 * ooc_pb_b).unsqueeze(1)).clamp(0.0, 3.0),  # 4: Shiv gen x deck Accuracy/PB
                        is_other_payoff * (ooc_shiv_gen_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),              # 5: PB/FoK/IB x deck Shiv gens
                        is_any_shiv_core * no_poison_b1,                                                    # 6: Shiv pivot when no Poison
                        is_upg_ctx_f * is_acc.float() * is_unupg_f * (ooc_shiv_gen_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5),  # 7: Upgrade Accuracy!
                        is_upg_ctx_f * is_shiv_gen.float() * is_unupg_f * (1.0 + ooc_acc_b.unsqueeze(1).clamp(0.0, 3.0)),  # 8: Upgrade Shiv gen!
                        is_upg_ctx_f * is_other_payoff * is_unupg_f * (ooc_shiv_gen_b.unsqueeze(1) / 3.0).clamp(0.0, 2.5), # 9: Upgrade PB/FoK/IB!
                    ],
                    dim=-1,
                )
                * is_cand_f.unsqueeze(-1)
            )
            macro_mask = (is_cand_ooc_bt & (macro_feats_bt.abs().sum(dim=-1) > 0.0)).reshape(BT).to(dtype)
            macro_feats = macro_feats_bt.reshape(BT, SHIV1_MACRO_DIM).to(dtype)

        return hand_feats, hand_mask, choice_feats, choice_mask, macro_feats, macro_mask

    def apply_post_kid_tok(
        self,
        P_tok: Tensor,
        types: Tensor,
        raw: Tensor,
        dest: Tensor,
        kid_types: Tensor | None,
        kid_raw: Tensor | None,
        kid_owner: Tensor | None,
        T: int,
        BT: int,
        B: int,
        N: int,
        *,
        tok_types: Tensor | None = None,
        tok_raw: Tensor | None = None,
        tok_owner: Tensor | None = None,
        pre_feats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        if pre_feats is None:
            if tok_types is None or tok_raw is None:
                full_types = types.new_zeros(N + 2).index_copy(0, dest, types)
                full_raw = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
                tok_types = full_types[:BT]
                tok_raw = full_raw[:BT]
            hand_feats, hand_mask, choice_feats, choice_mask, macro_feats, macro_mask = self.extract_features(
                tok_types, tok_raw, kid_types, kid_raw, kid_owner, T, BT, B, P_tok.dtype, tok_owner=tok_owner
            )
        else:
            hand_feats, hand_mask, choice_feats, choice_mask, macro_feats, macro_mask = pre_feats

        h_hand = F.gelu(self.hand_in(self.hand_norm(hand_feats)), approximate="tanh")
        d_hand = self.hand_out(h_hand) * hand_mask.unsqueeze(1)

        h_choice = F.gelu(self.choice_in(self.choice_norm(choice_feats)), approximate="tanh")
        d_choice = self.choice_out(h_choice) * choice_mask.unsqueeze(1)

        h_macro = F.gelu(self.macro_in(self.macro_norm(macro_feats)), approximate="tanh")
        d_macro = self.macro_out(h_macro) * macro_mask.unsqueeze(1)

        return P_tok + (d_hand + d_choice + d_macro).to(P_tok.dtype)
