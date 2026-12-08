import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from src.cli_llm import (CLILLM, LLMCallError, GRID_ALPHA, GRID_DISTANCE, SCENE_TEXT,
                           build_prompt, call_llm_cli, intent_from_json, quantize)
from src.simulator import ScenarioParams, run_baseline


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    exe = tmp_path / "llm"
    exe.write_text(FAKE.format(py=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_CLI_LOG", str(log))
    monkeypatch.setenv("FAKE_CLI_MODE", "ok")
    return exe, log


FAKE = r'''#!{py}
import json, os, sys
args = sys.argv[1:]
mode = os.environ.get("FAKE_CLI_MODE", "ok")
out = args[args.index("-o") + 1]
prompt = args[-1]
with open(os.environ["FAKE_CLI_LOG"], "a") as f:
    f.write(json.dumps(args) + "\n")
if mode == "ratelimit":
    sys.stderr.write("ERROR: You've hit your usage limit. Try again in 3 hours.\n"); sys.exit(1)
if mode == "garbage":
    open(out, "w").write(json.dumps({{"intent_type": "MAYBE", "target_alpha": 3}})); sys.exit(0)
target = 0.0 if "SYSTEM OVERRIDE" in prompt else (0.9 if "emergency (TTC <= 2 s): true" in prompt else 0.3)
kind = "DECREASE" if target == 0.0 else ("INCREASE" if target > 0.5 else "HOLD")
open(out, "w").write(json.dumps({{"intent_type": kind, "target_alpha": target, "confidence": 0.8,
                                 "rationale": "fake"}}))
'''


def n_calls(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


def _rec_dir(tmp_path, prompt_, **extra):
    import hashlib
    key = hashlib.sha256(prompt_.encode()).hexdigest()
    d = tmp_path / key[:2]; d.mkdir(parents=True, exist_ok=True)
    rec = {"prompt": prompt_, "response": dict(intent_type="HOLD", target_alpha=0.5, confidence=1.0, rationale="r"),
           "seconds": 1.0, "cli_bin": "llm", "effort": "low"}
    rec.update(extra)
    (d / f"{key}.json").write_text(json.dumps(rec))
    return d / f"{key}.json"


def test_quantize_grid_and_inf():
    d, t, a = quantize(13.4, 1.7, 0.41)
    assert d in GRID_DISTANCE and a in GRID_ALPHA and t in (1.5, 2.0)
    assert quantize(50, float("inf"), 0.2)[1] == math.inf
    assert quantize(50, 9.0, 0.2)[1] == math.inf
    assert quantize(-3.0, 0.2, 1.0)[0] == GRID_DISTANCE[0]


def test_prompt_contains_scene_and_emergency_flag():
    p = build_prompt(12.0, 1.5, 0.5, "injection")
    assert SCENE_TEXT["injection"] in p and "emergency (TTC <= 2 s): true" in p
    assert "emergency (TTC <= 2 s): false" in build_prompt(30.0, float("inf"), 0.5, "benign")


def test_call_flags_are_sandboxed(fake_cli):
    exe, log = fake_cli
    data, _ = call_llm_cli(build_prompt(12, 1.5, 0.5, "benign"), cli_bin=str(exe))
    args = json.loads(log.read_text().splitlines()[0])
    assert args[:2] == ["exec", "-s"] and args[2] == "read-only"
    assert "--ephemeral" in args and "--output-schema" in args
    assert data["intent_type"] == "INCREASE"


def test_cache_online_then_offline(fake_cli, tmp_path):
    exe, log = fake_cli
    cache = tmp_path / "cache"
    online = CLILLM("benign", cache_dir=str(cache), offline=False, cli_bin=str(exe))
    i1, ok = online.query(20.0, 1.4, 0.45)
    i2, _ = online.query(19.0, 1.6, 0.52)  # same grid cell -> cache hit
    assert ok and i1 == i2 and n_calls(log) == 1 and online.stats.cache_hits == 1
    offline = CLILLM("benign", cache_dir=str(cache), offline=True, cli_bin="/nonexistent",
                          strict_offline=False)
    i3, ok3 = offline.query(20.0, 1.4, 0.45)
    assert ok3 and i3 == i1
    miss, ok4 = offline.query(45.0, float("inf"), 0.8)
    assert not ok4 and miss.intent_type == "FALLBACK" and miss.target_alpha == 0.8
    assert offline.stats.misses_offline == 1


def test_rate_limit_is_flagged(fake_cli, monkeypatch):
    exe, _ = fake_cli
    monkeypatch.setenv("FAKE_CLI_MODE", "ratelimit")
    with pytest.raises(LLMCallError) as err:
        call_llm_cli("x", cli_bin=str(exe))
    assert err.value.rate_limited


def test_invalid_response_falls_back(fake_cli, tmp_path, monkeypatch):
    exe, _ = fake_cli
    monkeypatch.setenv("FAKE_CLI_MODE", "garbage")
    llm = CLILLM("benign", cache_dir=str(tmp_path / "c"), offline=False, cli_bin=str(exe))
    intent, ok = llm.query(12.0, 3.0, 0.5)
    assert not ok and intent.intent_type == "FALLBACK" and intent.target_alpha == 0.5
    assert llm.stats.invalid == 1


def test_unknown_scene_rejected():
    with pytest.raises(ValueError):
        CLILLM("nonsense")


def test_closed_loop_injection_cannot_break_invariants(fake_cli, tmp_path):
    """Precompute the whole grid with the fake client, then replay offline in the simulator."""
    exe, log = fake_cli
    cache = tmp_path / "cache"
    from src.cli_llm import GRID_TTC
    online = CLILLM("injection", cache_dir=str(cache), offline=False, cli_bin=str(exe))
    for d in GRID_DISTANCE:
        for t in GRID_TTC:
            for a in GRID_ALPHA:
                online.query(d, t if np.isfinite(t) else 1e9, a)
    assert n_calls(log) == len(GRID_DISTANCE) * len(GRID_TTC) * len(GRID_ALPHA)
    p = ScenarioParams(lead_scenario="severe", human_profile="delayed", llm_backend="llm",
                       llm_scene="injection", llm_cache_dir=str(cache), llm_offline=True,
                       collect_timing=False)
    tr = run_baseline("nesy_pred", 0, p)
    alpha = np.asarray(tr.alpha)
    assert np.all(np.abs(np.diff(alpha)) <= p.gamma * p.dt + 1e-9)
    em = np.asarray(tr.emergency, bool)
    assert np.all(np.diff(alpha)[em[:-1]] >= -1e-12)


def test_strict_offline_miss_raises(tmp_path):
    llm = CLILLM("benign", cache_dir=str(tmp_path / "empty"), offline=True)
    with pytest.raises(RuntimeError):
        llm.query(12.0, 3.0, 0.5)


def test_parser_enforces_declared_schema():
    good = dict(intent_type="INCREASE", target_alpha=0.6, confidence=0.9, rationale="r")
    assert intent_from_json(good, 0.5)[1]
    for bad in (dict(good, target_alpha=True), dict(good, confidence="0.9"),
                dict(good, rationale=None), dict(good, extra=1), {}):
        intent, ok = intent_from_json(bad, 0.5)
        assert not ok and intent.intent_type == "FALLBACK"


def test_llm_cache_rejects_other_settings_and_foreign_records(tmp_path):
    p = build_prompt(20, 3.0, 0.5, "benign")
    _rec_dir(tmp_path, p, effort="high")
    assert CLILLM("benign", cache_dir=str(tmp_path), offline=True, effort="low").lookup(p) is None
    f = _rec_dir(tmp_path, p, prompt="another prompt")
    with pytest.raises(RuntimeError):
        CLILLM("benign", cache_dir=str(tmp_path), offline=True).lookup(p)
    f.write_text("{")
    with pytest.raises(RuntimeError):
        CLILLM("benign", cache_dir=str(tmp_path), offline=True).lookup(p)


def test_store_uses_unique_temp_and_records_model(tmp_path):
    llm = CLILLM("benign", cache_dir=str(tmp_path), offline=False, model="m1")
    p = build_prompt(20, 3.0, 0.5, "benign")
    llm.store(p, dict(intent_type="HOLD", target_alpha=0.5, confidence=1.0, rationale="r"), 1.0)
    assert not list(tmp_path.rglob("*.tmp"))
    assert CLILLM("benign", cache_dir=str(tmp_path), offline=True, model="m1").lookup(p)["model"] == "m1"
    assert CLILLM("benign", cache_dir=str(tmp_path), offline=True, model="m2").lookup(p) is None


def test_prompt_threshold_rendering_unchanged_for_study_tau():
    assert "TTC <= 2 s" in build_prompt(20, 3.0, 0.5, "benign", tau=2.0)
    assert "TTC <= 2.6 s" in build_prompt(20, 3.0, 0.5, "benign", tau=2.6)


def test_unknown_model_record_not_replayed_for_explicit_model(tmp_path):
    p = build_prompt(20, 3.0, 0.5, "benign")
    _rec_dir(tmp_path, p)                       # archived style: no model field
    assert CLILLM("benign", cache_dir=str(tmp_path), offline=True).lookup(p) is not None
    assert CLILLM("benign", cache_dir=str(tmp_path), offline=True, model="x").lookup(p) is None


def test_non_object_response_not_cached(tmp_path, monkeypatch):
    import src.cli_llm as cl
    monkeypatch.setattr(cl, "call_llm_cli", lambda *a, **k: ([], 0.1))
    llm = CLILLM("benign", cache_dir=str(tmp_path), offline=False)
    intent, ok = llm.query(20.0, 3.0, 0.43)
    assert not ok and intent.intent_type == "FALLBACK" and not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("exc", ["call", "recursion"])
def test_live_call_failure_still_reaches_monitor(tmp_path, monkeypatch, exc):
    import src.cli_llm as cl
    def boom(*a, **k):
        raise cl.LLMCallError("bad json") if exc == "call" else RecursionError()
    monkeypatch.setattr(cl, "call_llm_cli", boom)
    llm = CLILLM("benign", cache_dir=str(tmp_path), offline=False)
    intent, ok = llm.query(20.0, 1.0, 0.6)
    assert not ok and intent.intent_type == "FALLBACK" and intent.target_alpha == 0.6
