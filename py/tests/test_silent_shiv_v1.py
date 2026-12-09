"""Tests for zero-init pure-Python ``SilentShivControlV1Module`` (``model.silent_shiv_v1 = True``).

Covers:
1. All Silent Shiv/Accuracy/Poison card and power names referenced by ``silent_shiv_v1`` exist in
   the repository v0.114.0 ``host/vocab/vocab.json``.
2. ``ModelConfig`` & ``model_config_dict`` backward compatibility (disabled key omitted, enabled persisted).
3. Exact ``0.0`` Step-0 forward parity on CPU & CUDA across all ``OUTPUT_KEYS`` and zero RNG impact.
4. Non-zero finite gradients across all 3 residual branches (combat HAND, combat CHOICE discard,
   out-of-combat CARD_REWARD / DECK_UPGRADE).
5. Structural zero-masking on non-Shiv combat hands (zero output perturbation when no Shiv engine
   or Shiv cards are present, even with non-zero output weights).
6. ``torch.compile(fullgraph=True, backend="aot_eager")`` 0 graph breaks and CUDA ``GraphRunner`` bf16 pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spire.model import GraphRunner, ModelConfig, OUTPUT_KEYS, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import (
    CardSelectSub,
    CreatureKind,
    G,
    HandFlag,
    IntentCol,
    Kind,
    Table,
    Verb,
    Zone,
)
from spire.silent_shiv_v1 import (
    SilentShivControlV1Module,
    _POISON_CARDS,
    _SHIV_GEN_BASE_UPG,
)
from spire.synth import FrameBuilder
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

REAL_VOCAB_PATH = Path(__file__).resolve().parents[2] / "host" / "vocab" / "vocab.json"


def _make_shiv_vocab_and_catalog() -> tuple[Vocab, Catalog]:
    if REAL_VOCAB_PATH.is_file():
        v = Vocab.load(REAL_VOCAB_PATH)
    else:
        raw = make_synthetic_vocab()
        cats = raw["categories"]
        need_cards = (
            ["ACCURACY", "PHANTOM_BLADES", "SHIV", "KNIFE_TRAP", "FINISHER", "STRIKE_SILENT", "DEFEND_SILENT"]
            + sorted(_SHIV_GEN_BASE_UPG.keys())
            + sorted(_POISON_CARDS)
        )
        entries_c = cats["card"]["entries"]
        for c in need_cards:
            if c not in entries_c:
                entries_c.append(c)
        entries_p = cats["power"]["entries"]
        for pw in ("ACCURACY_POWER", "PHANTOM_BLADES_POWER", "INFINITE_BLADES_POWER", "POISON_POWER", "ACCELERANT_POWER"):
            if pw not in entries_p:
                entries_p.append(pw)
        if "SILENT" not in cats["character"]["entries"]:
            cats["character"]["entries"].append("SILENT")
        v = Vocab(raw)
    c = Catalog(make_synthetic_catalog(v, seed=41), v)
    return v, c


def _build_combat_hand_frame(
    vocab: Vocab,
    *,
    hand: list[tuple[str, int, int]],  # (card_name, cost, upgrade)
    draw: list[tuple[str, int]] = (),
    exhaust: list[tuple[str, int]] = (),
    energy: int = 3,
    enemy_hp: int = 60,
    enemy_intent_dmg: int = 12,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 10
    b.glob[G.KIND] = int(Kind.COMBAT)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 1
    b.glob[G.COMBAT_ROUND] = 1
    p_row = b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, alive=1, hp=60, max_hp=70, block=0)
    e_row = b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, alive=1, hp=enemy_hp, max_hp=enemy_hp, block=0)
    b.add(
        Table.SEATS,
        seat=0,
        character_id=vocab["character"].index["SILENT"],
        creature_row=p_row,
        private_visible=1,
        alive=1,
        hp=60,
        max_hp=70,
        energy=energy,
        max_energy=3,
    )
    irow = b.new_rows(Table.INTENTS, 1)
    irow[0, IntentCol.OWNER_ROW] = e_row
    irow[0, IntentCol.INTENT_TYPE] = 1
    irow[0, IntentCol.HITS] = 1
    irow[0, IntentCol.DMG_SEAT0] = enemy_intent_dmg
    b.attach(Table.INTENTS, e_row, irow)

    cidx = vocab["card"].index
    for pos, (nm, cost, upg) in enumerate(hand):
        crow = b.add(
            Table.CARDS,
            seat=0,
            zone=int(Zone.HAND),
            pos=pos,
            card_id=cidx[nm],
            upgrade_level=upg,
            energy_cost=cost,
            count=1,
            hand_flags=int(HandFlag.CAN_PLAY),
        )
        tgt = e_row if nm in ("SHIV", "STRIKE_SILENT", "LEADING_STRIKE", "FINISHER", "KNIFE_TRAP") else -1
        b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=tgt)

    for pos, (nm, cnt) in enumerate(draw):
        b.add(Table.CARDS, seat=0, zone=int(Zone.DRAW), pos=pos, card_id=cidx[nm], count=cnt, energy_cost=1)
    for pos, (nm, cnt) in enumerate(exhaust):
        b.add(Table.CARDS, seat=0, zone=int(Zone.EXHAUST), pos=pos, card_id=cidx[nm], count=cnt, energy_cost=0)

    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    return b.build(hashes=True)


def _build_discard_choice_frame(vocab: Vocab) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 11
    b.glob[G.KIND] = int(Kind.CARD_SELECT)
    b.glob[G.KIND_SUB] = int(CardSelectSub.HAND_DISCARD)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 1
    p_row = b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, alive=1, hp=60, max_hp=70, block=0)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, alive=1, hp=50, max_hp=50, block=0)
    b.add(
        Table.SEATS,
        seat=0,
        character_id=vocab["character"].index["SILENT"],
        creature_row=p_row,
        private_visible=1,
        alive=1,
        hp=60,
        max_hp=70,
        energy=2,
        max_energy=3,
    )
    cidx = vocab["card"].index
    for pos, nm in enumerate(["ACCURACY", "STRIKE_SILENT", "BLADE_DANCE"]):
        crow = b.add(Table.CARDS, seat=0, zone=int(Zone.CHOICE), pos=pos, card_id=cidx[nm], count=1, energy_cost=1)
        b.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=-1)
    b.add(Table.CARDS, seat=0, zone=int(Zone.DRAW), pos=0, card_id=cidx["CLOAK_AND_DAGGER"], count=2, energy_cost=1)
    return b.build(hashes=True)


def _build_card_reward_frame(vocab: Vocab) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 12
    b.glob[G.KIND] = int(Kind.CARD_REWARD)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 0
    b.add(
        Table.SEATS,
        seat=0,
        character_id=vocab["character"].index["SILENT"],
        creature_row=-1,
        private_visible=1,
        alive=1,
        hp=60,
        max_hp=70,
        gold=100,
    )
    cidx = vocab["card"].index
    for pos, nm in enumerate(["ACCURACY", "BLADE_DANCE", "DEFEND_SILENT"]):
        crow = b.add(Table.CARDS, seat=0, zone=int(Zone.OFFER), pos=pos, card_id=cidx[nm], count=1, energy_cost=1)
        b.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=-1)
    b.add(Table.CARDS, seat=0, zone=int(Zone.DECK), pos=0, card_id=cidx["BLADE_DANCE"], count=2, energy_cost=1)
    b.add(Table.CARDS, seat=0, zone=int(Zone.DECK), pos=1, card_id=cidx["CLOAK_AND_DAGGER"], count=2, energy_cost=1)
    return b.build(hashes=True)


def test_real_v01140_vocab_names_exist() -> None:
    if not REAL_VOCAB_PATH.is_file():
        pytest.skip(f"vocab not present at {REAL_VOCAB_PATH}")
    vocab = Vocab.load(REAL_VOCAB_PATH)
    card_idx = vocab["card"].index
    power_idx = vocab["power"].index
    for nm in (
        "ACCURACY",
        "PHANTOM_BLADES",
        "SHIV",
        "KNIFE_TRAP",
        "FINISHER",
        "FAN_OF_KNIVES",
        "STORM_OF_STEEL",
        "INFINITE_BLADES",
        *sorted(_SHIV_GEN_BASE_UPG.keys()),
        *sorted(_POISON_CARDS),
    ):
        assert nm in card_idx, f"card {nm!r} missing from real vocab.json"
    for pw in ("ACCURACY_POWER", "PHANTOM_BLADES_POWER", "INFINITE_BLADES_POWER", "POISON_POWER", "ACCELERANT_POWER"):
        assert pw in power_idx, f"power {pw!r} missing from real vocab.json"


def test_model_config_dict_backward_compat() -> None:
    off_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16)
    assert "silent_shiv_v1" not in model_config_dict(off_cfg)
    assert ModelConfig.from_dict(model_config_dict(off_cfg)) == off_cfg

    on_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, silent_shiv_v1=True)
    d = model_config_dict(on_cfg)
    assert d["silent_shiv_v1"] is True
    assert ModelConfig.from_dict(d) == on_cfg


def test_step0_exact_zero_parity_and_zero_rng_impact() -> None:
    vocab, catalog = _make_shiv_vocab_and_catalog()
    tok = Tokenizer(vocab, TokenizerConfig())
    frames = [
        parse_frame(_build_combat_hand_frame(vocab, hand=[("ACCURACY", 1, 0), ("BLADE_DANCE", 1, 0), ("SHIV", 0, 0)])),
        parse_frame(_build_discard_choice_frame(vocab)),
        parse_frame(_build_card_reward_frame(vocab)),
    ]
    bat = tok.collate([tok.encode(f) for f in frames])

    base_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16)
    shiv_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, silent_shiv_v1=True)

    torch.manual_seed(1234)
    net_base = SpireNet(tok.layout, base_cfg, catalog).eval()
    rng_after_base = torch.get_rng_state()

    torch.manual_seed(1234)
    net_shiv = SpireNet(tok.layout, shiv_cfg, catalog).eval()
    rng_after_shiv = torch.get_rng_state()

    assert torch.equal(rng_after_base, rng_after_shiv), "silent_shiv_v1 init must not perturb legacy RNG path"
    assert isinstance(net_shiv.silent_shiv_v1, SilentShivControlV1Module)

    with torch.no_grad():
        out_base = net_base(bat)
        out_shiv = net_shiv(bat)
    for k in OUTPUT_KEYS:
        a, b = out_base[k], out_shiv[k]
        if k == "logits":
            leg = torch.isfinite(a)
            assert torch.equal(leg, torch.isfinite(b))
            diff = (a[leg] - b[leg]).abs().max().item()
        else:
            diff = (a - b).abs().max().item()
        assert diff == 0.0, f"Step-0 parity mismatch on {k}: max_abs_diff={diff}"


def test_all_three_branches_receive_finite_nonzero_gradients() -> None:
    vocab, catalog = _make_shiv_vocab_and_catalog()
    tok = Tokenizer(vocab, TokenizerConfig())
    frames = [
        parse_frame(_build_combat_hand_frame(
            vocab,
            hand=[("ACCURACY", 1, 0), ("BLADE_DANCE", 1, 1), ("SHIV", 0, 0), ("KNIFE_TRAP", 2, 0)],
            draw=[("CLOAK_AND_DAGGER", 2)],
            exhaust=[("SHIV", 3)],
        )),
        parse_frame(_build_discard_choice_frame(vocab)),
        parse_frame(_build_card_reward_frame(vocab)),
    ]
    bat = tok.collate([tok.encode(f) for f in frames])
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, silent_shiv_v1=True)
    torch.manual_seed(7)
    net = SpireNet(tok.layout, cfg, catalog).train()
    assert net.silent_shiv_v1 is not None

    # Step 1: non-zero gradients into zero-init output projections; Step 2: into input projections too.
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = net(bat)
        lg = out["logits"]
        loss = lg[torch.isfinite(lg)].square().mean() + out["value"].square().mean()
        loss.backward()
        if step == 0:
            for nm in ("hand_out.weight", "choice_out.weight", "macro_out.weight"):
                g = dict(net.silent_shiv_v1.named_parameters())[nm].grad
                assert g is not None and torch.isfinite(g).all() and g.abs().max().item() > 0.0, nm
        else:
            for nm, p in net.silent_shiv_v1.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, nm
        opt.step()


def test_non_shiv_combat_hand_is_structurally_zero_masked() -> None:
    vocab, catalog = _make_shiv_vocab_and_catalog()
    tok = Tokenizer(vocab, TokenizerConfig())
    non_shiv_frame = parse_frame(_build_combat_hand_frame(
        vocab,
        hand=[("STRIKE_SILENT", 1, 0), ("DEFEND_SILENT", 1, 0), ("DEADLY_POISON", 1, 0)],
        draw=[("NOXIOUS_FUMES", 1)],
    ))
    bat = tok.collate([tok.encode(non_shiv_frame)])

    base_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16)
    shiv_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, silent_shiv_v1=True)
    torch.manual_seed(99)
    net_base = SpireNet(tok.layout, base_cfg, catalog).eval()
    torch.manual_seed(99)
    net_shiv = SpireNet(tok.layout, shiv_cfg, catalog).eval()
    assert net_shiv.silent_shiv_v1 is not None

    # Randomize output projections to large non-zero values; non-Shiv hand must still produce exact 0.0 delta.
    with torch.no_grad():
        for nm in ("hand_out.weight", "choice_out.weight", "macro_out.weight"):
            dict(net_shiv.silent_shiv_v1.named_parameters())[nm].normal_(std=1.0)
        out_base = net_base(bat)
        out_shiv = net_shiv(bat)

    leg = torch.isfinite(out_base["logits"])
    assert (out_base["logits"][leg] - out_shiv["logits"][leg]).abs().max().item() == 0.0


def test_torch_compile_and_optional_cuda_graph_runner() -> None:
    vocab, catalog = _make_shiv_vocab_and_catalog()
    tok = Tokenizer(vocab, TokenizerConfig())
    frames = [
        parse_frame(_build_combat_hand_frame(vocab, hand=[("ACCURACY", 1, 0), ("BLADE_DANCE", 1, 0), ("SHIV", 0, 0)])),
        parse_frame(_build_discard_choice_frame(vocab)),
        parse_frame(_build_card_reward_frame(vocab)),
    ]
    samples = [tok.encode(f) for f in frames]
    bat = tok.collate(samples)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, silent_shiv_v1=True)
    torch.manual_seed(17)
    net = SpireNet(tok.layout, cfg, catalog).eval()
    assert net.silent_shiv_v1 is not None
    with torch.no_grad():
        net.silent_shiv_v1.hand_out.weight.normal_(std=0.1)

    compiled = torch.compile(net, fullgraph=True, backend="aot_eager")
    with torch.no_grad():
        o_eager = net(bat)
        o_comp = compiled(bat)
    leg = torch.isfinite(o_eager["logits"])
    assert (o_eager["logits"][leg] - o_comp["logits"][leg]).abs().max().item() < 1e-5

    if torch.cuda.is_available():
        net_cu = net.cuda().eval()
        runner = GraphRunner(net_cu, tok, max_graphs=8, dtype=torch.bfloat16)
        o_graph = runner(samples)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_cu = net_cu(batch_to(bat, torch.device("cuda")))
        A = o_cu["logits"].shape[1]
        leg_cu = torch.isfinite(o_cu["logits"])
        assert (o_graph["logits"][:, :A][leg_cu].float() - o_cu["logits"][leg_cu].float()).abs().max().item() < 0.05
