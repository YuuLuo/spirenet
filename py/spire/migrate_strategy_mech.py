"""Lossless migration adding zero-init ``StrategyMechModule`` weights.

Full checkpoints preserve all existing online/EMA weights and AdamW state. Slim EMA checkpoints
are migrated in place without inventing an online model or optimizer. Usage::

    python -B -m spire.migrate_strategy_mech --src in.pt --dst out.pt --lr-mult 10.0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict

PREFIX = "strategy_mech."


def strategy_mech_added_keys(net: SpireNet) -> tuple[str, ...]:
    assert net.config.strategy_mech and net.strategy_mech is not None
    return tuple(k for k in net.state_dict() if k.startswith(PREFIX))


def migrate_strategy_mech_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy old weights bit-for-bit and append the two exact-zero strategy projections."""
    assert net.config.strategy_mech and net.strategy_mech is not None
    expected = net.state_dict()
    added = set(strategy_mech_added_keys(net))
    assert added
    assert set(state) == set(expected) - added, (
        f"source keys mismatch: missing={sorted((set(expected) - added) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - added))[:5]}"
    )
    out: dict[str, Tensor] = {}
    for key, value in state.items():
        assert value.shape == expected[key].shape and value.dtype == expected[key].dtype
        out[key] = value.detach().clone()
    for key in expected:
        if key in added:
            out[key] = expected[key].detach().cpu().clone()
    for rel_name in net.strategy_mech.zero_init_param_names:
        key = PREFIX + rel_name
        assert key in out and torch.count_nonzero(out[key]) == 0
    return {key: out[key] for key in expected}


def migrate_strategy_mech_optimizer(saved: dict[str, Any], net: SpireNet,
                                    optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Preserve old Adam state and add fresh state for dedicated ``strategy_mech`` groups."""
    assert net.config.strategy_mech and net.strategy_mech is not None
    assert not optimizer.state, "strategy migration must precede optimizer updates"
    added_names = set(strategy_mech_added_keys(net))
    names = {id(p): name for name, p in net.named_parameters()}
    current = optimizer.state_dict()
    base_pairs = [(new, live) for new, live in zip(current["param_groups"], optimizer.param_groups)
                  if not live.get("strategy_mech")]
    sm_pairs = [(new, live) for new, live in zip(current["param_groups"], optimizer.param_groups)
                if live.get("strategy_mech")]
    assert len(saved["param_groups"]) == len(base_pairs), "migration cannot change existing optimizer groups"
    remap: dict[int, tuple[int, str, torch.nn.Parameter, bool]] = {}
    added: list[tuple[int, torch.nn.Parameter, bool]] = []
    groups = []
    for old, (new, live) in zip(saved["param_groups"], base_pairs):
        existing = []
        amsgrad = bool(old["amsgrad"])
        for after_id, param in zip(new["params"], live["params"]):
            name = names[id(param)]
            if name in added_names:
                added.append((after_id, param, amsgrad))
            else:
                existing.append((after_id, name, param, amsgrad))
        assert len(old["params"]) == len(existing), "existing parameter count changed"
        for before_id, target in zip(old["params"], existing):
            assert before_id not in remap
            remap[before_id] = target
        groups.append({**copy.deepcopy(old), "params": new["params"]})

    ref_old = saved["param_groups"][0]
    ref_amsgrad = bool(ref_old["amsgrad"])
    base_lr = float(ref_old["lr"]) / float(ref_old.get("lr_mult", 1.0))
    ref_template = {
        k: copy.deepcopy(v) for k, v in ref_old.items()
        if k not in ("params", "plan", "public_inputs_v2", "critic", "fool_mech", "crystal_mech",
                     "class_deck_mech", "strategy_mech", "lr_mult")
    }
    for new, live in sm_pairs:
        for after_id, param in zip(new["params"], live["params"]):
            assert names[id(param)] in added_names
            added.append((after_id, param, ref_amsgrad))
        lr_mult = float(new.get("lr_mult", 1.0))
        groups.append({
            **copy.deepcopy(ref_template),
            **{k: copy.deepcopy(v) for k, v in new.items()
               if k in ("weight_decay", "lr_mult", "strategy_mech")},
            "lr": float(base_lr * lr_mult), "params": new["params"],
        })
    assert len(added) == len(added_names)
    assert set(saved["state"]) <= set(remap)
    state: dict[int, dict[str, Tensor]] = {}
    step_ref: Tensor | None = None
    for before_id, entry in saved["state"].items():
        after_id, name, param, _ = remap[before_id]
        for key, value in entry.items():
            assert key == "step" or value.shape == param.shape, f"{name}.{key}: Adam state shape mismatch"
        state[after_id] = {key: value.detach().clone() for key, value in entry.items()}
        step_ref = entry["step"]
    if step_ref is not None:
        for new_id, param, amsgrad in added:
            keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if amsgrad else ("exp_avg", "exp_avg_sq")
            state[new_id] = {
                "step": torch.zeros_like(step_ref),
                **{key: torch.zeros(param.shape, dtype=param.dtype) for key in keys},
            }
    return {"state": state, "param_groups": groups}


@torch.inference_mode()
def verify_zero_step_strategy_mech(orig_net: SpireNet, mig_net: SpireNet, tok: Any, frames: Sequence[Any],
                                   *, bf16: bool = False) -> dict[str, Any]:
    """Assert bit-exact parity on real frames; this test helper is outside the neural forward."""
    from .proto import Frame, parse_frame

    assert not orig_net.config.strategy_mech and mig_net.config.strategy_mech
    orig_net.eval()
    mig_net.eval()
    dev = next(orig_net.parameters()).device
    parsed = [f if isinstance(f, Frame) else parse_frame(f) for f in frames]
    samples = [tok.encode(f) for f in parsed]
    batch = {k: v.to(dev) for k, v in tok.collate(samples).items()}
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
        out_a = orig_net(batch)
        out_b = mig_net(batch)
    max_diff = {key: 0.0 for key in OUTPUT_KEYS}
    bit_exact = True
    for key in OUTPUT_KEYS:
        a, b = out_a[key], out_b[key]
        bit_exact &= torch.equal(a, b)
        finite = torch.isfinite(a) & torch.isfinite(b)
        assert torch.equal(torch.isfinite(a), torch.isfinite(b))
        max_diff[key] = float((a[finite] - b[finite]).abs().max().item()) if bool(finite.any()) else 0.0
    return {
        "passed": bit_exact and all(v == 0.0 for v in max_diff.values()),
        "bit_exact": bit_exact, "n_frames": len(parsed), "device": str(dev),
        "dtype": "bf16" if bf16 else "fp32", "max_abs_diff": max_diff,
    }


def migrate_checkpoint(src: Path, dst: Path, *, vocab_path: Path | None = None,
                       catalog_path: Path | None = None, overwrite: bool = False, lr_mult: float = 1.0,
                       verify_frames: Sequence[Path] | None = None) -> dict[str, Any]:
    """Migrate a full or slim format-1 checkpoint on CPU."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert math.isfinite(lr_mult) and lr_mult > 0.0
    assert overwrite or not dst.exists(), f"{dst} already exists; use --overwrite explicitly"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before_m = build(ModelConfig, extra["model_config"])
    before_t = build(TokenizerConfig, extra["tokenizer"])
    assert not before_m.strategy_mech, "source already has strategy_mech"
    after_m = replace(before_m, strategy_mech=True)
    vocab_src = str(vocab_path) if vocab_path is not None else str(extra.get("vocab", "synthetic"))
    vocab = Vocab(make_synthetic_vocab()) if vocab_src == "synthetic" else Vocab.load(vocab_src)
    if "vocab_hash" in extra:
        assert int(vocab.hash) == int(extra["vocab_hash"])
    catalog_src = str(catalog_path) if catalog_path is not None else str(extra.get("catalog", ""))
    catalog = load_catalog(catalog_src, vocab) if catalog_src else None
    if "catalog_hash" in extra:
        assert (0 if catalog is None else int(catalog.hash)) == int(extra["catalog_hash"])
    tok = Tokenizer(vocab, before_t, native=False)
    net = SpireNet(tok.layout, after_m, catalog)
    migrated = {key: migrate_strategy_mech_weights(ck[key], net) for key in ("model", "ema")
                if ck.get(key) is not None}
    assert migrated, "source has neither model nor EMA weights"
    verify_report = None
    if verify_frames:
        orig_net = SpireNet(tok.layout, before_m, catalog)
        weight_key = "ema" if "ema" in migrated else "model"
        orig_net.load_state_dict(ck[weight_key], strict=True)
        net.load_state_dict(migrated[weight_key], strict=True)
        verify_report = verify_zero_step_strategy_mech(
            orig_net, net, tok, [Path(p).read_bytes() for p in verify_frames]
        )
        assert verify_report["passed"], verify_report

    out = {**ck, **migrated}
    if ck.get("optimizer") is not None:
        saved_groups = ck["optimizer"]["param_groups"]
        def mult(tag: str, config_key: str) -> float:
            group = next((g for g in saved_groups if g.get(tag)), None)
            return float(group.get("lr_mult", ck["config"].get(config_key, 1.0))) if group else 1.0
        pv2 = mult("public_inputs_v2", "public_inputs_v2_lr_mult")
        fm = mult("fool_mech", "fool_mech_lr_mult")
        cm = mult("crystal_mech", "crystal_mech_lr_mult")
        cdm = mult("class_deck_mech", "class_deck_mech_lr_mult")
        if after_m.critic is not None:
            from .critic import optimizer_groups
            groups = optimizer_groups(net, float(ck["config"]["weight_decay"]),
                                      float(ck["config"].get("critic", {}).get("lr", 3e-4)),
                                      public_inputs_v2_lr_mult=pv2, fool_mech_lr_mult=fm,
                                      crystal_mech_lr_mult=cm, class_deck_mech_lr_mult=cdm,
                                      strategy_mech_lr_mult=lr_mult)
        else:
            plan_group = next((g for g in saved_groups if g.get("plan")), None)
            plan_mult = float(plan_group.get("lr_mult", ck["config"].get("plans", {}).get("plan_lr_mult", 1.0))) \
                if plan_group else 1.0
            groups = _param_groups(net, float(ck["config"]["weight_decay"]), plan_lr_mult=plan_mult,
                                   public_inputs_v2_lr_mult=pv2, fool_mech_lr_mult=fm,
                                   crystal_mech_lr_mult=cm, class_deck_mech_lr_mult=cdm,
                                   strategy_mech_lr_mult=lr_mult, split_plan=plan_group is not None)
        optimizer = torch.optim.AdamW(groups, lr=float(ck["config"]["lr"]))
        out["optimizer"] = migrate_strategy_mech_optimizer(ck["optimizer"], net, optimizer)
    if isinstance(out.get("config"), Mapping):
        config = dict(out["config"])
        if lr_mult != 1.0:
            config["strategy_mech_lr_mult"] = float(lr_mult)
        else:
            config.pop("strategy_mech_lr_mult", None)
        out["config"] = config
    extra["model_config"] = model_config_dict(after_m)
    out["extra"] = extra
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst)
    added = strategy_mech_added_keys(net)
    counters = ck.get("counters") or {}
    group_summary = []
    if out.get("optimizer") is not None:
        for index, group in enumerate(out["optimizer"]["param_groups"]):
            tag = next((name for name in ("critic", "plan", "public_inputs_v2", "fool_mech", "crystal_mech",
                                          "class_deck_mech", "strategy_mech") if group.get(name)), "base")
            group_summary.append({"idx": index, "tag": tag, "n_params": len(group["params"]),
                                  "lr": float(group["lr"]), "lr_mult": float(group.get("lr_mult", 1.0)),
                                  "weight_decay": float(group.get("weight_decay", 0.0))})
    summary: dict[str, Any] = {
        "src": str(src), "dst": str(dst), "version": int(counters.get("version", 0)),
        "samples_seen": int(counters.get("samples_seen", 0)), "d_model": int(after_m.d_model),
        "strategy_mech": True, "strategy_mech_lr_mult": float(lr_mult),
        "has_optimizer": out.get("optimizer") is not None, "optimizer_groups": group_summary,
        "added_params": len(added), "added_numel": sum(int(net.state_dict()[k].numel()) for k in added),
    }
    if verify_report is not None:
        summary["verify_zero_step"] = verify_report
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate a checkpoint to model.strategy_mech = True")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--catalog", type=Path, default=None)
    parser.add_argument("--lr-mult", type=float, default=1.0)
    parser.add_argument("--verify-frames", type=Path, nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(migrate_checkpoint(args.src, args.dst, vocab_path=args.vocab,
                                        catalog_path=args.catalog, overwrite=args.overwrite,
                                        lr_mult=args.lr_mult, verify_frames=args.verify_frames), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
