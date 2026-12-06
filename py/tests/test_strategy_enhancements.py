from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ppo_stubs import StubNet, StubTokenizer, obs_frame
from spire.ipc import decode_segment, pack_segment
from spire.learner import Learner, PPOConfig, _param_groups
from spire.migrate_strategy_mech import migrate_checkpoint, verify_zero_step_strategy_mech
from spire.model import ModelConfig, SpireNet
from spire.persistent_relics import PERSISTENT_RELIC_VARS, build_persistent_relic_table
from spire.rewards import Facts, Outcome, RewardConfig, RoomIds, episode_targets
from spire.rollout import EpisodeMeta, GAEConfig, Segment, SegmentEnd, gae
from spire.schema import Kind, MsgType, Result, TerminalReason
from spire.strategy_mech import (
    SM_CYCLE_COMBO_DENSITY,
    SM_CYCLE_SIZE,
    SM_EXHAUST_COUNT,
    SM_GLOBAL_IN_DIM,
    SM_IN_COMBAT,
    SM_NEXT_DRAW_DAMAGE,
    SM_RELIC_ONE_SAFE,
    SM_RELIC_OPTIMAL,
    SM_TURN_SAFE,
    StrategyMechModule,
)
from spire.taste import load_table
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import TrainConfig, config_dict, load_config
from spire.vocab import Catalog, Vocab
from test_class_deck_mech import _build_rich_combat_frame

REAL_DIR = Path(__file__).resolve().parents[2] / "host" / "vocab"
REAL_VOCAB = REAL_DIR / "vocab.json"
REAL_CATALOG = REAL_DIR / "catalog.json"
RUN_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "runs" / "CUSTOM-ironclad-19m-strategy-win.json"
TASTE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ironclad_exhaust_taste_v01140.json"


class _RB(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.advantages)


@pytest.fixture(scope="module")
def real_vc() -> tuple[Vocab, Catalog]:
    if not REAL_VOCAB.is_file() or not REAL_CATALOG.is_file():
        pytest.skip("real v0.114.0 vocab/catalog unavailable")
    vocab = Vocab.load(REAL_VOCAB)
    return vocab, Catalog.load(REAL_CATALOG, vocab)


def _fact(in_combat: bool, hp: float, *, combat_round: int = 1, setup: float = 0.0,
          terminal: bool = False, result: int = int(Result.IN_PROGRESS)) -> Facts:
    return Facts(
        int(MsgType.TERMINAL if terminal else MsgType.OBS), result,
        int(Kind.COMBAT if in_combat else Kind.REWARD), 1, 0, in_combat, hp, 2, False,
        terminal_reason=int(TerminalReason.DEATH) if terminal and result == Result.LOSS else 0,
        combat_round=combat_round, relic_setup_score=setup,
    )


def test_reward_defaults_and_combat_end_turn_relic_bonus(vocab: Vocab) -> None:
    rooms = RoomIds.from_vocab(vocab)
    facts = [_fact(True, 0.8, combat_round=1), _fact(True, 0.7, combat_round=1, setup=0.5),
             _fact(True, 0.7, combat_round=2, setup=1.0), _fact(False, 0.7)]
    legacy = episode_targets(facts, rooms, RewardConfig(gamma=0.9))
    np.testing.assert_allclose(legacy.components["hp"][:2], [0.9 * 0.07 - 0.08, 0.9 * 0.07 - 0.07], atol=1e-7)
    assert "relic_setup" not in legacy.components

    cfg = RewardConfig(gamma=0.9, hp_combat_end_only=True, discount_mode="turn", relic_setup_bonus=0.006)
    targets = episode_targets(facts, rooms, cfg)
    np.testing.assert_allclose(targets.components["hp"][:3], [0.0, 0.0, 0.9 * 0.07], atol=1e-7)
    np.testing.assert_allclose(targets.components["relic_setup"], [0.0, 0.0, 0.006], atol=1e-7)
    np.testing.assert_array_equal(targets.turn_change, [False, True, False])
    np.testing.assert_allclose(targets.turn_step, [1.0, 0.9, 0.9])
    np.testing.assert_allclose(targets.rewards, sum(targets.components64.values()), atol=1e-7)

    lost = episode_targets(facts[:3] + [_fact(False, 0.0, terminal=True, result=int(Result.LOSS), setup=1.0)],
                           rooms, cfg)
    assert lost.outcome == Outcome.LOSS
    np.testing.assert_array_equal(lost.components["relic_setup"], np.zeros(3))
    with pytest.raises(ValueError):
        RewardConfig(discount_mode="hour")
    with pytest.raises(ValueError):
        RewardConfig(relic_setup_bonus=-1.0)


def test_default_config_serialization_omits_new_fields() -> None:
    ppo = PPOConfig().to_dict()
    assert "policy_warmup_updates" not in ppo and "strategy_mech_lr_mult" not in ppo
    assert "lam_bridge" not in ppo["gae"] and "turn_micro_gae" not in ppo["gae"]
    raw = config_dict(TrainConfig(run_name="legacy"))
    assert not {"hp_combat_end_only", "discount_mode", "relic_setup_bonus"} & raw["rewards"].keys()
    assert "lam_bridge" not in raw["ppo"]["gae"] and "turn_micro_gae" not in raw["ppo"]["gae"]
    assert "policy_warmup_updates" not in raw["ppo"] and "strategy_mech_lr_mult" not in raw["ppo"]
    assert "strategy_mech" not in raw["model"] and "migrate_strategy_mech" not in raw


def _segment(turn: bool = False) -> Segment:
    n = 4
    seg = Segment(
        EpisodeMeta(0, 0, (2,), 0), 0, [None] * n,
        np.zeros(n, np.int64), np.zeros(n, np.float32), np.zeros(n, np.float32),
        np.zeros(n, np.int8), np.full(n, 2, np.int16), np.zeros(n, np.int64),
        end=SegmentEnd.TERMINAL,
    )
    seg.combat_id = np.asarray([-1, 0, 0, -1], np.int32)
    seg.rewards = np.asarray([0, 0, 0, 1], np.float32)
    if turn:
        seg.turn_change = np.asarray([0, 1, 0, 0], np.int8)
        seg.turn_step = np.asarray([1.0, 0.9, 0.9, 0.9], np.float32)
    return seg


def test_gae_bridge_turn_and_default_bit_identity() -> None:
    base_cfg = GAEConfig(gamma=1.0, macro_micro=True, lam_micro=0.5, lam_macro=0.99)
    for stitch in (False, True):
        cfg = replace(base_cfg, stitch_segments=stitch)
        seg = _segment()
        old_adv, old_ret = gae([seg], cfg)
        new_adv, new_ret = gae([seg], replace(cfg, lam_bridge=0.0, turn_micro_gae=False))
        np.testing.assert_array_equal(old_adv, new_adv)
        np.testing.assert_array_equal(old_ret, new_ret)

        bridged = gae([seg], replace(cfg, lam_bridge=0.35))[0]
        assert bridged[2] == pytest.approx(0.35, abs=1e-6)
        assert bridged[1] == pytest.approx(0.175, abs=1e-6)

        turned = gae([_segment(True)], replace(cfg, lam_bridge=0.35, turn_micro_gae=True))[0]
        assert turned[2] == pytest.approx(0.35, abs=1e-5)
        assert turned[1] == pytest.approx(0.9 * 0.5 * 0.35, abs=1e-5)
        assert turned[0] == pytest.approx(0.9 ** 2 * 0.99, abs=1e-5)  # macro option discount is per turn
        with pytest.raises(ValueError):
            GAEConfig(lam_bridge=1.1)


def test_turn_ipc_roundtrip(vocab: Vocab) -> None:
    frame = obs_frame(Kind.COMBAT, 1, 0, True, [80])
    sample = Tokenizer(vocab).encode(frame)
    seg = _segment(True)
    seg.samples = [sample] * len(seg)
    for name, dtype in (("win", np.float32), ("win_mask", bool), ("floors_left", np.float32),
                        ("hp_post", np.float32), ("hp_mask", bool)):
        setattr(seg, name, np.zeros(len(seg), dtype))
    out = decode_segment(pack_segment(seg))
    np.testing.assert_array_equal(out.turn_change, seg.turn_change)
    np.testing.assert_array_equal(out.turn_step, seg.turn_step)
    legacy = _segment(False)
    legacy.samples = [sample] * len(legacy)
    for name, dtype in (("win", np.float32), ("win_mask", bool), ("floors_left", np.float32),
                        ("hp_post", np.float32), ("hp_mask", bool)):
        setattr(legacy, name, np.zeros(len(legacy), dtype))
    old = decode_segment(pack_segment(legacy))
    assert old.turn_change is None and old.turn_step is None


def test_slim_ema_warm_start_and_policy_warmup(tmp_path: Path) -> None:
    cfg = PPOConfig(policy_warmup_updates=2)
    original = Learner(StubNet(StubTokenizer().n_features), StubTokenizer(), cfg, device="cpu")
    original.updates = original.version = 7
    original.samples_seen = 123
    full = tmp_path / "full.pt"
    original.save(full)
    ck = torch.load(full, map_location="cpu", weights_only=True)
    for key in ("model", "optimizer", "ret_moments", "rng"):
        ck.pop(key, None)
    slim = tmp_path / "slim.pt"
    torch.save(ck, slim)

    loaded = Learner(StubNet(StubTokenizer().n_features), StubTokenizer(), cfg, device="cpu")
    loaded.load(slim, allow_config_change=True)
    assert loaded.updates == 7 and loaded.samples_seen == 123
    assert loaded._warmup_start_update == 7 and loaded._policy_warmup_active()
    assert not loaded.opt.state
    for key, value in loaded.ema.state_dict().items():
        assert torch.equal(value, loaded.model.state_dict()[key])
    rb = _RB(advantages=np.asarray([1.0, -2.0], np.float32), kinds=np.zeros(2, np.int8),
             n_seats=np.ones(2, np.int8))
    np.testing.assert_array_equal(loaded._policy_advantages(rb), np.zeros(2, np.float32))
    np.testing.assert_array_equal(loaded._ent_coef(rb), np.zeros(2, np.float32))
    loaded.updates += 2
    assert not loaded._policy_warmup_active()


def test_verified_persistent_relics(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    table = build_persistent_relic_table(vocab, catalog)
    assert not {"INCENSE_BURNER", "SUNDIAL", "INK_BOTTLE"} & vocab["relic"].index.keys()
    expected = {"PEN_NIB": 10, "NUNCHAKU": 10, "HAPPY_FLOWER": 3, "PENDULUM": 3,
                "POLLINOUS_CORE": 4, "IRON_CLUB": 4, "TUNING_FORK": 10, "JOSS_PAPER": 5}
    for name, threshold in expected.items():
        assert name in PERSISTENT_RELIC_VARS
        assert table[vocab["relic"].index[name]] == threshold


def test_strategy_feature_responsiveness(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True), native=False)
    module = StrategyMechModule(tok.layout, catalog, 64).eval()
    frame = _build_rich_combat_frame(
        vocab,
        hand_cards=[("BLUDGEON", 3, True, 0), ("DEFEND_IRONCLAD", 1, True, 0)],
        draw_cards=[("POMMEL_STRIKE", 2, 0, 0), ("BURNING_PACT", 1, 0, 0)],
        discard_cards=[("TRUE_GRIT", 1, 0, 0)],
        exhaust_cards=[("DEFEND_IRONCLAD", 2, 0)],
        relics=[("PEN_NIB", 2, 9, 0), ("NUNCHAKU", 2, 8, 0)],
        player_powers=[("STRENGTH_POWER", 2)], enemy_powers=[("VULNERABLE_POWER", 1)],
        with_fc_calc=True,
    )
    from spire.proto import parse_frame
    import test_class_deck_mech as tcdm
    pf = parse_frame(frame)
    # Without a TURN row, turn_safe must stay 0.0 (no false positive).
    batch_noturn = tok.collate([tok.encode(pf)])
    feat_noturn = module.extract_features(
        batch_noturn["types"], batch_noturn["raw"], batch_noturn["rel"], batch_noturn["dest"],
        *batch_noturn["tok_mask"].shape,
    )
    assert feat_noturn[0, SM_TURN_SAFE] == 0.0
    # Build the same frame with a real safe TURN row (OWNER_ROW=0, HP=60, INCOMING=0, HP_LOSS_NOW=0).
    orig_fb = tcdm.FrameBuilder
    class _SafeTurnFB(orig_fb):
        def build(self, *args, **kwargs):
            if self.calc is not None and self.calc[0].shape[0] == 0:
                t = np.zeros((1, 11), np.int64)
                t[0, 1] = 60
                self.calc = (t, self.calc[1], self.calc[2])
            return super().build(*args, **kwargs)
    tcdm.FrameBuilder = _SafeTurnFB
    try:
        frame_safe = _build_rich_combat_frame(
            vocab,
            hand_cards=[("BLUDGEON", 3, True, 0), ("DEFEND_IRONCLAD", 1, True, 0)],
            draw_cards=[("POMMEL_STRIKE", 2, 0, 0), ("BURNING_PACT", 1, 0, 0)],
            discard_cards=[("TRUE_GRIT", 1, 0, 0)],
            exhaust_cards=[("DEFEND_IRONCLAD", 2, 0)],
            relics=[("PEN_NIB", 2, 9, 0), ("NUNCHAKU", 2, 8, 0)],
            player_powers=[("STRENGTH_POWER", 2)], enemy_powers=[("VULNERABLE_POWER", 1)],
            with_fc_calc=True,
        )
    finally:
        tcdm.FrameBuilder = orig_fb
    pf_safe = parse_frame(frame_safe)
    batch = tok.collate([tok.encode(pf_safe)])
    B, T = batch["tok_mask"].shape
    feat = module.extract_features(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T)
    assert feat.shape == (1, SM_GLOBAL_IN_DIM)
    assert feat[0, SM_NEXT_DRAW_DAMAGE] > 0.0
    assert feat[0, SM_RELIC_OPTIMAL] == 1.0 and feat[0, SM_RELIC_ONE_SAFE] > 0.0
    assert feat[0, SM_TURN_SAFE] == 1.0
    assert feat[0, SM_CYCLE_SIZE] > 0.0 and feat[0, SM_EXHAUST_COUNT] > 0.0
    assert feat[0, SM_CYCLE_COMBO_DENSITY] > 0.0
    # Multi-batch (B > 1) mixed combat/non-combat parity & shape safety.
    noncombat = parse_frame(tcdm._build_deck_screen_frame(
        vocab, kind=Kind.CARD_REWARD, char_name="IRONCLAD",
        deck_cards=[("STRIKE_IRONCLAD", 4), ("BURNING_PACT", 1)],
        offer_cards=["FEEL_NO_PAIN"], with_fc_calc=True,
    ))
    batch4 = tok.collate([tok.encode(pf_safe), tok.encode(noncombat),
                          tok.encode(pf_safe), tok.encode(noncombat)])
    B4, T4 = batch4["tok_mask"].shape
    feat4 = module.extract_features(batch4["types"], batch4["raw"], batch4["rel"], batch4["dest"], B4, T4)
    assert feat4.shape == (4, SM_GLOBAL_IN_DIM)
    assert torch.allclose(feat4[0], feat[0], atol=1e-6)
    assert feat4[1, SM_IN_COMBAT] == 0.0 and feat4[1, SM_NEXT_DRAW_DAMAGE] == 0.0
    assert torch.count_nonzero(module.global_in.weight) == 0
    assert torch.count_nonzero(module.global_post.weight) == 0
    if torch.cuda.is_available():
        from spire.model import GraphRunner
        cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32,
                          relic_mech=True, strategy_mech=True)
        net = SpireNet(tok.layout, cfg, catalog).to("cuda:0").eval()
        gr = GraphRunner(net, tok)
        out_g = gr([tok.encode(pf_safe), tok.encode(noncombat)])
        assert torch.isfinite(out_g["value"]).all()


def test_strategy_zero_step_fp32_bf16(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True), native=False)
    off_cfg = ModelConfig(d_model=64, n_layers=1, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    on_cfg = replace(off_cfg, strategy_mech=True)
    torch.manual_seed(123)
    off = SpireNet(tok.layout, off_cfg, catalog).eval()
    rng_off = torch.get_rng_state().clone()
    torch.manual_seed(123)
    on = SpireNet(tok.layout, on_cfg, catalog).eval()
    assert torch.equal(rng_off, torch.get_rng_state())
    for key, value in off.state_dict().items():
        assert torch.equal(value, on.state_dict()[key])
    frame = _build_rich_combat_frame(
        vocab, hand_cards=[("STRIKE_IRONCLAD", 1, True, 0)],
        draw_cards=[("POMMEL_STRIKE", 1, 0, 0)], relics=[("PEN_NIB", 2, 9, 0)], with_fc_calc=True,
    )
    assert verify_zero_step_strategy_mech(off, on, tok, [frame], bf16=False)["passed"]
    assert verify_zero_step_strategy_mech(off, on, tok, [frame], bf16=True)["passed"]


def test_strategy_full_slim_migration_and_warm_start(real_vc: tuple[Vocab, Catalog], tmp_path: Path) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    off_cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16)
    off = SpireNet(tok.layout, off_cfg, catalog)
    optimizer = torch.optim.AdamW(_param_groups(off, 0.0), lr=3e-4)
    state = off.state_dict()
    config = PPOConfig(policy_warmup_updates=2).to_dict()
    extra = {
        "model_config": off_cfg.to_dict(), "tokenizer": asdict(tok.config),
        "vocab": str(REAL_VOCAB), "catalog": str(REAL_CATALOG),
        "vocab_hash": vocab.hash, "catalog_hash": catalog.hash,
    }
    ck = {"format": 1, "model": state, "ema": state, "optimizer": optimizer.state_dict(),
          "config": config, "counters": {"version": 3, "updates": 7, "samples_seen": 99}, "extra": extra}
    src = tmp_path / "source.pt"
    torch.save(ck, src)
    full_out = migrate_checkpoint(src, tmp_path / "full-migrated.pt", lr_mult=10.0)
    assert full_out["has_optimizer"] and full_out["added_params"] == 2

    slim_ck = dict(ck)
    slim_ck.pop("model")
    slim_ck.pop("optimizer")
    slim = tmp_path / "slim.pt"
    torch.save(slim_ck, slim)
    slim_path = tmp_path / "slim-migrated.pt"
    slim_out = migrate_checkpoint(slim, slim_path, lr_mult=10.0)
    assert not slim_out["has_optimizer"]
    migrated = torch.load(slim_path, map_location="cpu", weights_only=True)
    assert "model" not in migrated and migrated.get("optimizer") is None
    assert all(torch.count_nonzero(value) == 0 for key, value in migrated["ema"].items()
               if key.startswith("strategy_mech."))

    on_cfg = replace(off_cfg, strategy_mech=True)
    on = SpireNet(tok.layout, on_cfg, catalog)
    learner = Learner(on, tok, PPOConfig(policy_warmup_updates=2, strategy_mech_lr_mult=10.0), device="cpu")
    learner.load(slim_path, allow_config_change=True)
    assert learner.updates == 7 and learner._warmup_start_update == 7
    assert learner._policy_warmup_active() and not learner.opt.state
    assert sum(bool(group.get("strategy_mech")) for group in learner.opt.param_groups) == 1


def test_real_taste_and_run_config(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, _ = real_vc
    _, families = load_table(str(TASTE_CONFIG), vocab)
    ironclad = families[vocab["character"].index["IRONCLAD"]]
    assert {family.name for family in ironclad} == {"exhaust_engine", "thin_cycle_combo"}
    cfg = load_config(RUN_CONFIG)
    model = cfg.model.config()
    assert model.strategy_mech and model.public_inputs_v2 and model.structured_obs
    assert model.plan_slots == 1 and model.value_bins == 51 and model.seat_symmetry
    assert cfg.ppo.strategy_mech_lr_mult == 10.0
    assert cfg.ppo.gae.lam_bridge == 0.35 and cfg.ppo.gae.turn_micro_gae
    assert cfg.rewards.hp_combat_end_only and cfg.rewards.discount_mode == "turn"
    assert cfg.rewards.relic_setup_bonus == 0.006
    assert cfg.actor.reset_flags == 15131 and 4 <= cfg.hosts.envs_per_actor <= 14 and cfg.actor.use_graphs
    assert cfg.hosts.real_config == "configs/hosts/windows_lowmem.toml"
    assert not cfg.migrate_strategy_mech and cfg.resume_from == ""
