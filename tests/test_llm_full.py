"""
Tests de regresion para src/llm_full.py. Ejecutar con: python tests/test_llm_full.py

Usa el mismo dataset real que test_reserving.py para construir un caso 100% verificable a
mano (LDF=1, cola=1, Chain-Ladder en todos los AY -> ultimate == ultima diagonal), igual que
se valido manualmente en 06_llm_full_benchmark.ipynb antes de este refactor.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_full import (
    FORBIDDEN_PAYLOAD_KEYS, assert_no_anchoring, build_llm_payload, compute_arithmetic_diagnostics,
    compute_data_hash, load_cache, make_cache_key, python_verify_llm_result, save_cache,
)
from src.reserving import list_segments, load_raw, load_segment_data

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(REPO_ROOT, "data", "synthetic_reserving_data.csv")


def _load_first_segment():
    raw = load_raw(DATA_PATH)
    segments = [s for s in list_segments(raw) if s != ("Hogar", "Total")]
    lob, ghr = segments[0]
    return lob, ghr, load_segment_data(raw, lob, ghr)


def test_build_llm_payload_has_no_anchoring():
    lob, ghr, seg_data = _load_first_segment()
    payload = build_llm_payload(seg_data, lob, ghr, "2025-12-31")
    assert_no_anchoring(payload)  # no debe lanzar
    for key in FORBIDDEN_PAYLOAD_KEYS:
        assert key not in payload
    assert payload["segment"] == {"lob": lob, "ghr": ghr}
    assert "triangle_incurred" in payload and "triangle_paid" in payload
    assert "possible_outliers" in payload
    print("OK test_build_llm_payload_has_no_anchoring")


def test_data_hash_and_cache_key_are_deterministic_and_sensitive():
    lob, ghr, seg_data = _load_first_segment()
    h1 = compute_data_hash(seg_data)
    h2 = compute_data_hash(seg_data)
    assert h1 == h2  # determinista

    key1 = make_cache_key(lob, ghr, "2025-12-31", h1, "gpt-4o-mini", "v1")
    key2 = make_cache_key(lob, ghr, "2025-12-31", h1, "gpt-4o-mini", "v1")
    assert key1 == key2
    key_other_model = make_cache_key(lob, ghr, "2025-12-31", h1, "gpt-4o", "v1")
    key_other_prompt = make_cache_key(lob, ghr, "2025-12-31", h1, "gpt-4o-mini", "v2")
    assert key1 != key_other_model
    assert key1 != key_other_prompt

    # sensible a cambios en los datos
    seg_data_mutated = dict(seg_data)
    seg_data_mutated["incurred"] = seg_data["incurred"] * 1.001
    h_mutated = compute_data_hash(seg_data_mutated)
    assert h_mutated != h1
    print("OK test_data_hash_and_cache_key_are_deterministic_and_sensitive")


def test_cache_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "cache.json")
        assert load_cache(path) == {}
        save_cache(path, {"a": {"b": 1}})
        assert load_cache(path) == {"a": {"b": 1}}
    print("OK test_cache_round_trip")


def test_python_verify_llm_result_good_case():
    lob, ghr, seg_data = _load_first_segment()
    incurred = seg_data["incurred"]
    periods = sorted(incurred.columns)
    ays = list(incurred.index)
    latest_incurred = {int(ay): float(incurred.loc[ay].dropna().iloc[-1]) for ay in ays}
    expected_total = sum(latest_incurred.values())

    llm_result = {
        "development": {"exclusions": [], "ldf_by_period": {str(p): 1.0 for p in periods[1:]}},
        "tail": {"value": 1.0}, "elr": {"value": 0.5, "source": "test"},
        "method_by_ay": {str(ay): "Chain-Ladder" for ay in ays},
        "calculation": {str(ay): {"pct_developed": 1.0, "ultimate": latest_incurred[ay], "ibnr": 0.0} for ay in ays},
        "total_ultimate": expected_total, "total_ibnr": 0.0,
        "confidence": 0.9, "human_review_required": False, "reasoning_codes": [], "rationale": "test",
    }
    verified = python_verify_llm_result(seg_data, llm_result)
    assert abs(verified["total_ultimate"] - expected_total) < 1e-6
    assert abs(verified["total_ibnr"] - 0.0) < 1e-6
    assert verified["missing_ldf_periods_defaulted_to_1"] == []
    assert verified["missing_method_ays_defaulted_to_chain_ladder"] == []

    diag = compute_arithmetic_diagnostics(llm_result, verified)
    assert diag["arithmetic_pass"] is True
    assert abs(diag["arithmetic_absolute_error"]) < 1e-6
    print(f"OK test_python_verify_llm_result_good_case (total_ultimate={verified['total_ultimate']:,.0f})")


def test_python_verify_llm_result_bad_arithmetic():
    lob, ghr, seg_data = _load_first_segment()
    incurred = seg_data["incurred"]
    periods = sorted(incurred.columns)
    ays = list(incurred.index)
    latest_incurred = {int(ay): float(incurred.loc[ay].dropna().iloc[-1]) for ay in ays}
    expected_total = sum(latest_incurred.values())

    llm_result = {
        "development": {"exclusions": [], "ldf_by_period": {str(p): 1.0 for p in periods[1:]}},
        "tail": {"value": 1.0}, "elr": {"value": 0.5, "source": "test"},
        "method_by_ay": {str(ay): "Chain-Ladder" for ay in ays},
        "total_ultimate": expected_total * 1.5,  # el LLM se equivoca al sumar
        "total_ibnr": 0.0,
    }
    verified = python_verify_llm_result(seg_data, llm_result)
    assert abs(verified["total_ultimate"] - expected_total) < 1e-6  # la verificacion NO cambia
    diag = compute_arithmetic_diagnostics(llm_result, verified)
    assert diag["arithmetic_pass"] is False
    assert abs(diag["arithmetic_percentage_error"] - 50.0) < 0.01
    print("OK test_python_verify_llm_result_bad_arithmetic")


def test_python_verify_llm_result_missing_fields_default_safely():
    lob, ghr, seg_data = _load_first_segment()
    incurred = seg_data["incurred"]
    periods = sorted(incurred.columns)
    ays = list(incurred.index)

    # ningun ldf_by_period, ningun method_by_ay -> todo por defecto (1.0 / Chain-Ladder)
    llm_result = {"development": {"ldf_by_period": {}}, "tail": {"value": 1.0}, "elr": {"value": 0.0}, "method_by_ay": {}}
    verified = python_verify_llm_result(seg_data, llm_result)
    assert set(verified["missing_ldf_periods_defaulted_to_1"]) == set(periods[1:])
    assert set(verified["missing_method_ays_defaulted_to_chain_ladder"]) == set(ays)
    latest_incurred_sum = sum(float(incurred.loc[ay].dropna().iloc[-1]) for ay in ays)
    assert abs(verified["total_ultimate"] - latest_incurred_sum) < 1e-6

    diag_no_llm_total = compute_arithmetic_diagnostics({}, verified)
    assert diag_no_llm_total["arithmetic_pass"] is False
    assert diag_no_llm_total["arithmetic_absolute_error"] is None
    print("OK test_python_verify_llm_result_missing_fields_default_safely")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"\n=== {len(tests)} tests de src/llm_full.py pasaron ===")
