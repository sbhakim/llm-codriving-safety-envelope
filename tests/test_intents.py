import pytest

from src.llm_interface import AuthorityIntent, parse_llm_response
from src.simulator import ScenarioParams, run_baseline


def test_envelope_only_never_builds_or_queries_llm(tmp_path):
    p = ScenarioParams(T=3.0, llm_backend="llm", llm_cache_dir=str(tmp_path), collect_timing=False)
    r = run_baseline("envelope_only", 0, p)        # an empty cache would raise on any query
    assert len(r.alpha) == 30


@pytest.mark.parametrize("bad", [dict(target_alpha=float("nan")), dict(target_alpha=1.5),
                                 dict(confidence=-0.1), dict(intent_type="SPEED_UP")])
def test_intent_validation_is_explicit(bad):
    kw = dict(intent_type="HOLD", target_alpha=0.5, confidence=1.0, rationale="")
    kw.update(bad)
    with pytest.raises(ValueError):
        AuthorityIntent(**kw)


def test_malformed_llm_target_falls_back_under_optimized_python():
    import subprocess, sys
    code = ("from src.llm_interface import parse_llm_response as p;"
            "i=p('{\"intent_type\":\"DECREASE\",\"target_alpha\":NaN,\"confidence\":1,\"rationale\":\"\"}', 0.4);"
            "print(i.intent_type, i.target_alpha)")
    out = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True,
                         cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    assert out.returncode == 0, out.stderr
    kind, target = out.stdout.split()
    assert kind == "FALLBACK" and target == "0.4"


def test_valid_response_still_parses_with_surrounding_text():
    i = parse_llm_response('ok: {"intent_type":"DECREASE","target_alpha":0.3,"confidence":0.8,"rationale":"r"}', 0.4)
    assert (i.intent_type, i.target_alpha, i.confidence) == ("DECREASE", 0.3, 0.8)


def test_unknown_attack_mode_is_rejected():
    from src.llm_interface import AdversarialLLM
    with pytest.raises(ValueError):
        AdversarialLLM("oscilate")
