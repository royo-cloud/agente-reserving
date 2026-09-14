"""
Tests de regresion para src/reserving.py. Se ejecutan con:

    python tests/test_reserving.py

Sin pytest ni ningun framework nuevo -- el proyecto no ha usado ninguno hasta ahora y esto
son asserts simples, consistente con como se ha probado todo lo demas (headless, por script).

Los valores de referencia de compute_line_results() (linea Autos/Danos Propios, configuracion
por defecto) son los que ya se observaron en las pruebas manuales de 04_multilinea_synthesis_agent
antes de este refactor -- sirven para confirmar que centralizar el motor en src/ no cambio el
resultado numerico de nada.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from src.reserving import (
    apply_assumptions, backtest_ave_by_diagonal, bounds_flags, build_reserve_walk_table,
    candidate_averages, canonical_method, cdf_from_dev, check_completeness, check_paid_le_incurred,
    compute_line_results, compute_reserve_walk, default_exclusion, derive_elr_a_priori,
    fit_exponential_tail, fit_tail_chainladder, individual_factors, latest_diagonal,
    latest_dev_period, list_segments, load_raw, load_segment_data, make_default_line_state,
    select_method_auto, selected_ldf_from_candidates,
)

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic_reserving_data.csv")


# --- Fixture 100% hand-verificable: triangulo pequeno, factores conocidos a mano ---
def _toy_triangle():
    # 3 AYs, 3 periodos; ultima diagonal: AY1 dev3, AY2 dev2, AY3 dev1
    return pd.DataFrame(
        {1: [100.0, 200.0, 300.0], 2: [150.0, 300.0, None], 3: [180.0, None, None]},
        index=[2021, 2022, 2023],
    )


def test_individual_factors():
    t = _toy_triangle()
    f = individual_factors(t)
    assert abs(f.loc[2021, 2] - 1.5) < 1e-9
    assert abs(f.loc[2022, 2] - 1.5) < 1e-9
    assert abs(f.loc[2021, 3] - 1.2) < 1e-9
    assert pd.isna(f.loc[2022, 3]) and pd.isna(f.loc[2023, 2])
    print("OK test_individual_factors")


def test_cdf_from_dev_and_latest_helpers():
    t = _toy_triangle()
    ldf = pd.Series({2: 1.5, 3: 1.2})
    cdf = cdf_from_dev(t, ldf, tail=1.1)
    # cdf[3] = tail = 1.1 ; cdf[2] = tail*ldf[3] = 1.32 ; cdf[1] = cdf[2]*ldf[2] = 1.98
    assert abs(cdf[3] - 1.1) < 1e-9
    assert abs(cdf[2] - 1.32) < 1e-9
    assert abs(cdf[1] - 1.98) < 1e-9

    latest = latest_diagonal(t)
    assert latest[2021] == 180.0 and latest[2022] == 300.0 and latest[2023] == 300.0
    latest_d = latest_dev_period(t)
    assert latest_d[2021] == 3 and latest_d[2022] == 2 and latest_d[2023] == 1
    print("OK test_cdf_from_dev_and_latest_helpers")


def test_canonical_method():
    assert canonical_method("volume - all") == "Volume - all"
    assert canonical_method("Volume - all") == "Volume - all"
    assert canonical_method("no existe") == "no existe"  # sin strict, se devuelve tal cual
    try:
        canonical_method("no existe", strict=True)
        raise AssertionError("Deberia haber lanzado ValueError")
    except ValueError:
        pass
    print("OK test_canonical_method")


def test_select_method_auto_thresholds():
    assert select_method_auto(0.95) == "Chain-Ladder"
    assert select_method_auto(0.70) == "Chain-Ladder"
    assert select_method_auto(0.69) == "Bornhuetter-Ferguson"
    assert select_method_auto(0.30) == "Bornhuetter-Ferguson"
    assert select_method_auto(0.29) == "Expected Loss"
    print("OK test_select_method_auto_thresholds")


def test_default_exclusion_and_bounds_flags():
    t = _toy_triangle()
    excl = default_exclusion(t, n_recent=1)
    # columna 2: 2 AYs disponibles (2021,2022), se incluyen los 1 mas reciente (2022) -> se excluye 2021
    assert (2021, 2) in excl
    assert (2022, 2) not in excl

    factors = individual_factors(t)
    ldf = pd.Series({2: 1.5, 3: 1.2})
    flagged = bounds_flags(factors, ldf, exclude=set(), threshold=0.20)
    # factor(2021,2)=1.5 == ldf[2] -> no flag; factor(2022,2)=1.5 == ldf[2] -> no flag; factor(2021,3)=1.2==ldf[3]-> no flag
    assert flagged == set()
    ldf_off = pd.Series({2: 1.0, 3: 1.2})  # ldf[2] muy distinto de los factores reales (1.5)
    flagged_off = bounds_flags(factors, ldf_off, exclude=set(), threshold=0.20)
    assert (2021, 2) in flagged_off and (2022, 2) in flagged_off
    print("OK test_default_exclusion_and_bounds_flags")


def test_candidate_averages_volume_and_simple():
    t = _toy_triangle()
    factors = individual_factors(t)
    candidates = candidate_averages(t, factors, exclude=set())
    # columna 2: solo 2 AYs (2021, 2022), ambos con factor 1.5 -> toda media coincide en 1.5
    assert abs(candidates.loc["Volume - all", 2] - 1.5) < 1e-9
    assert abs(candidates.loc["Simple - all", 2] - 1.5) < 1e-9
    assert abs(candidates.loc["Lowest - all", 2] - 1.5) < 1e-9
    assert abs(candidates.loc["Highest - all", 2] - 1.5) < 1e-9
    # columna 3: solo un AY (2021) con factor 1.2 -> toda media = 1.2
    assert abs(candidates.loc["Volume - all", 3] - 1.2) < 1e-9
    print("OK test_candidate_averages_volume_and_simple")


def test_fit_exponential_tail_insufficient_data():
    ldf = pd.Series({2: 1.3})
    tail, note = fit_exponential_tail(ldf)
    assert tail == 1.0
    assert "insuficientes" in note.lower()
    print("OK test_fit_exponential_tail_insufficient_data")


def test_fit_tail_chainladder_degenerate_case():
    """Con muy pocos LDF utilizables, chainladder.TailCurve debe caer en cola=1.0 (igual que
    fit_exponential_tail con datos insuficientes), no reventar."""
    t = _toy_triangle()
    ldf = pd.Series({2: 1.05})  # un solo factor -> insuficiente para ajustar una curva
    tail, note = fit_tail_chainladder(t, ldf)
    assert tail == 1.0
    assert "chainladder" in note.lower()
    print("OK test_fit_tail_chainladder_degenerate_case")


def test_derive_elr_a_priori():
    cl_ultimate = pd.Series({2021: 200.0, 2022: 400.0, 2023: 900.0})
    premium = pd.Series({2021: 400.0, 2022: 800.0, 2023: 1000.0})
    pct_developed = pd.Series({2021: 1.0, 2022: 0.95, 2023: 0.10})
    elr = derive_elr_a_priori(cl_ultimate, premium, pct_developed, maturity_threshold=0.9)
    # AYs maduros: 2021, 2022 -> ELR = (200+400)/(400+800) = 0.5
    assert abs(elr - 0.5) < 1e-9
    print("OK test_derive_elr_a_priori")


def test_apply_assumptions_degenerate_case():
    """ldf=1 en todos los periodos, tail=1, Chain-Ladder en todos los AY -> ultimate == ultima
    diagonal, ibnr == 0. Verificable a mano, sin depender de cdf_from_dev."""
    t = _toy_triangle()
    premium = pd.Series({2021: 1000.0, 2022: 1000.0, 2023: 1000.0})
    company_ultimate = pd.Series({2021: 999.0, 2022: 999.0, 2023: 999.0})
    ldf = pd.Series({2: 1.0, 3: 1.0})
    method_by_ay = {ay: "Chain-Ladder" for ay in t.index}

    result = apply_assumptions(t, premium, company_ultimate, ldf, tail=1.0, elr=0.5, method_by_ay=method_by_ay)
    expected_total = 180.0 + 300.0 + 300.0  # latest diagonal de cada AY
    assert abs(result["total_ultimate"] - expected_total) < 1e-9
    assert abs(result["total_ibnr"] - 0.0) < 1e-9
    assert list(result["summary"].columns) == [
        "pct_desarrollado", "metodo_final", "incurrido_actual", "ultimate_final", "ibnr_final",
        "ultimate_company", "diferencia_%_vs_company",
    ]
    print("OK test_apply_assumptions_degenerate_case")


def test_apply_assumptions_bf_and_el():
    t = _toy_triangle()
    premium = pd.Series({2021: 1000.0, 2022: 1000.0, 2023: 1000.0})
    company_ultimate = pd.Series({2021: 999.0, 2022: 999.0, 2023: 999.0})
    ldf = pd.Series({2: 1.5, 3: 1.2})
    elr = 0.4
    method_by_ay = {2021: "Chain-Ladder", 2022: "Bornhuetter-Ferguson", 2023: "Expected Loss"}
    result = apply_assumptions(t, premium, company_ultimate, ldf, tail=1.0, elr=elr, method_by_ay=method_by_ay)

    cdf = cdf_from_dev(t, ldf, 1.0)  # cdf[1]=1.8, cdf[2]=1.2, cdf[3]=1.0
    # AY 2021 (Chain-Ladder): latest=180 en dev3, cdf[3]=1.0 -> ultimate=180
    assert abs(result["summary"].loc[2021, "ultimate_final"] - 180.0) < 1e-9
    # AY 2022 (BF): latest=300 en dev2, pct_developed=1/cdf[2]=1/1.2
    pct_2022 = 1 / cdf[2]
    expected_bf = 300.0 + elr * 1000.0 * (1 - pct_2022)
    assert abs(result["summary"].loc[2022, "ultimate_final"] - expected_bf) < 1e-6
    # AY 2023 (Expected Loss): ultimate = elr * premium = 0.4*1000 = 400
    assert abs(result["summary"].loc[2023, "ultimate_final"] - 400.0) < 1e-9
    print("OK test_apply_assumptions_bf_and_el")


def test_compute_reserve_walk():
    prior = [
        {"reserva_total": 1000.0, "pagado_actual": 500.0, "ultimate_por_ay": {"2021": 100.0, "2022": 200.0}},
    ]
    # sin cambios: mismo pagado, mismo ultimate para los AY conocidos, sin AY nuevo
    same = [
        {"reserva_total": 1000.0, "pagado_actual": 500.0, "ultimate_por_ay": {"2021": 100.0, "2022": 200.0}},
    ]
    walk = compute_reserve_walk(prior, same)
    assert walk["nueva_exposicion"] == 0.0
    assert walk["pagos_entre_evaluaciones"] == 0.0
    assert walk["cambio_ultimate_conocido"] == 0.0
    assert walk["unpaid_prior"] == walk["unpaid_actual"] == 1000.0

    # con cambios: se paga 50 mas, el ultimate de 2022 sube a 250, y aparece un AY nuevo 2023 con ultimate 80
    changed = [
        {"reserva_total": None, "pagado_actual": 550.0, "ultimate_por_ay": {"2021": 100.0, "2022": 250.0, "2023": 80.0}},
    ]
    walk2 = compute_reserve_walk(prior, changed)
    assert walk2["nueva_exposicion"] == 80.0
    assert walk2["pagos_entre_evaluaciones"] == 50.0
    assert walk2["cambio_ultimate_conocido"] == 50.0  # (100+250) - (100+200)
    expected_unpaid_actual = 1000.0 + 80.0 - 50.0 + 50.0
    assert abs(walk2["unpaid_actual"] - expected_unpaid_actual) < 1e-9

    assert compute_reserve_walk([], same) is None
    print("OK test_compute_reserve_walk")


def test_build_reserve_walk_table_labels_and_signs():
    walk = {
        "unpaid_prior": 1000.0, "nueva_exposicion": 80.0,
        "pagos_entre_evaluaciones": 50.0, "cambio_ultimate_conocido": 50.0, "unpaid_actual": 1080.0,
    }
    df = build_reserve_walk_table(walk, "2026-01-01")
    assert df.loc[0, "concepto"].startswith("Reserva no pagada al 2026-01-01")
    assert df.loc[0, "importe"] == 1000.0
    assert df.loc[2, "importe"] == -50.0  # "menos pagos" se muestra en negativo
    assert df.loc[4, "importe"] == 1080.0
    print("OK test_build_reserve_walk_table_labels_and_signs")


def test_backtest_ave_by_diagonal():
    t = _toy_triangle()
    ldf = pd.Series({2: 1.5, 3: 1.2})
    agg = backtest_ave_by_diagonal(t, ldf)
    # transicion 1->2 de AY2021 (dev1=100,dev2=150) cae en eval_year=2021+2-1=2022:
    #   expected_dev = 100*(1.5-1) = 50 ; actual_dev = 150-100 = 50 (el unico item de 2022)
    assert abs(agg.loc[2022, "expected_dev"] - 50.0) < 1e-9
    assert abs(agg.loc[2022, "actual_dev"] - 50.0) < 1e-9
    assert abs(agg.loc[2022, "inesperado"]) < 1e-9
    # eval_year=2023 agrega DOS transiciones: 2->3 de AY2021 (dev2=150,dev3=180 -> expected
    # 150*0.2=30, actual=30) y 1->2 de AY2022 (dev1=200,dev2=300 -> expected=100, actual=100)
    assert abs(agg.loc[2023, "expected_dev"] - 130.0) < 1e-9
    assert abs(agg.loc[2023, "actual_dev"] - 130.0) < 1e-9
    print("OK test_backtest_ave_by_diagonal")


def test_load_raw_and_segment_data_against_real_csv():
    if not os.path.exists(DATA_PATH):
        print("SKIP test_load_raw_and_segment_data_against_real_csv (no se encuentra el CSV)")
        return
    raw = load_raw(DATA_PATH)
    segments = list_segments(raw)
    assert ("Autos", "Daños Propios") in segments
    assert len(segments) == 6  # 5 lineas independientes + el rollup Hogar/Total

    seg_data = load_segment_data(raw, "Autos", "Daños Propios")
    assert set(["incurred", "paid", "premium", "company_ultimate", "exposure", "reported_counts",
                "closed_counts", "factors", "data_issues"]).issubset(seg_data.keys())
    assert seg_data["data_issues"] == []  # datos sinteticos, sin huecos ni pagado>incurrido

    accident_years = sorted(seg_data["incurred"].index)
    cfg = make_default_line_state(seg_data["incurred"], accident_years)
    result = compute_line_results(seg_data, cfg)

    # Valores de referencia observados antes del refactor (misma linea, config por defecto):
    # ultimate 50,680,484 | ibnr 4,611,174 (ver render_agent_vs_actuary en pruebas de 04_...ipynb)
    assert abs(result["total_ultimate"] - 50_680_484) < 1.0
    assert abs(result["total_ibnr"] - 4_611_174) < 1.0
    print(f"OK test_load_raw_and_segment_data_against_real_csv "
          f"(ultimate={result['total_ultimate']:,.0f}, ibnr={result['total_ibnr']:,.0f})")


def test_fit_tail_chainladder_against_real_csv():
    if not os.path.exists(DATA_PATH):
        print("SKIP test_fit_tail_chainladder_against_real_csv (no se encuentra el CSV)")
        return
    raw = load_raw(DATA_PATH)
    seg_data = load_segment_data(raw, "Autos", "Daños Propios")
    incurred, factors = seg_data["incurred"], seg_data["factors"]
    exclude = default_exclusion(incurred)
    candidates = candidate_averages(incurred, factors, exclude)
    ldf = selected_ldf_from_candidates(candidates, "Volume - 10 Ex hi/lo", {})

    tail, note = fit_tail_chainladder(incurred, ldf)
    # Valor observado con estos mismos datos y este mismo LDF (chainladder.TailCurve,
    # curve='inverse_power'/Sherman) -- fija el comportamiento para detectar regresiones.
    assert abs(tail - 1.0966279406864352) < 1e-6, f"cola chainladder cambio: {tail}"

    cfg = make_default_line_state(incurred, sorted(incurred.index))
    cfg["tail_mode"] = "chainladder"
    result = compute_line_results(seg_data, cfg)
    assert abs(result["tail"] - tail) < 1e-9
    assert "chainladder" in result["tail_note"].lower()
    print(f"OK test_fit_tail_chainladder_against_real_csv (tail={tail:.6f}, "
          f"total_ultimate={result['total_ultimate']:,.0f})")


def test_check_functions():
    t = _toy_triangle()
    assert check_completeness(t) == []  # triangulo "completo" respecto a si mismo (max AY = 2023)

    incomplete = t.copy()
    incomplete.loc[2023, 1] = None
    issues = check_completeness(incomplete)
    assert any("2023" in i for i in issues)

    paid_ok = t * 0.8
    assert check_paid_le_incurred(paid_ok, t) == []
    paid_bad = t.copy()
    paid_bad.loc[2021, 1] = 99999.0
    assert check_paid_le_incurred(paid_bad, t) != []
    print("OK test_check_functions")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
    print(f"\n=== {len(tests)} tests de src/reserving.py pasaron ===")
