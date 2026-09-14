"""
Motor actuarial compartido del proyecto (Data / Development / Methods Agent).

Una sola fuente de verdad para la carga de datos y el calculo de reserving, usada por
03_development_methods_agent.ipynb, 04_multilinea_synthesis_agent.ipynb,
05_documentation_agent.ipynb y 06_llm_full_benchmark.ipynb. Todo lo de aqui son funciones
puras: reciben los datos que necesitan como argumento (nunca leen un `raw`/`segment_data`
global) y devuelven resultados nuevos, sin mutar nada que no sea el propio argumento `exclude`
que el llamador decide pasar.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DATASET_PAID = "Paid Claims"
DATASET_INCURRED = "Incurred Claims"
DATASET_OUTSTANDING = "Outstanding Claims"
DATASET_RECOVERIES = "Recoveries"
DATASET_PAID_ALAE = "Paid ALAE"
DATASET_REPORTED_COUNTS = "Reported Claim Counts"
DATASET_OPEN_COUNTS = "Open Claim Counts"
DATASET_CLOSED_COUNTS = "Closed Claim Counts"
DATASET_EXPOSURE = "Exposure Measure"
DATASET_PREMIUM = "Ultimate Premiums"
DATASET_IBNR_COMPANY = "IBNR (Company)"
DATASET_ULTIMATE_COMPANY = "Ultimate Cost (Company)"
DATASET_GROSS_TO_NET = "Gross to Net Ratio (Company)"

AVERAGE_METHODS = [
    "Volume - 1", "Volume - 2", "Volume - 3", "Volume - 4", "Volume - 5",
    "Volume - all", "Vol + 0.9 - all", "Simple - all", "Lowest - all",
    "Highest - all", "Volume - 10 Ex hi/lo",
]
REQUIRED_METHODS = {"Chain-Ladder", "Bornhuetter-Ferguson", "Expected Loss"}
DEFAULT_GLOBAL_METHOD = "Volume - 10 Ex hi/lo"
DEFAULT_N_YEARS_LDF = 5
BOUNDS_THRESHOLD = 0.20
MATURITY_THRESHOLD_CHAIN_LADDER = 0.70
MATURITY_THRESHOLD_BF = 0.30
MATURITY_THRESHOLD_ELR_MATURE = 0.90


# ---------------------------------------------------------------------------
# JSON — carga con valor por defecto y guardado, usado por el histórico de
# checkpoints (04/05) y por la caché de LLM_FULL (06).
# ---------------------------------------------------------------------------

def load_json_or_default(path: str, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def load_raw(data_path: str) -> pd.DataFrame:
    """Lee el CSV fuente y añade accident_year / evaluation_year / development_period."""
    raw = pd.read_csv(data_path, parse_dates=["Origin_Date", "Development_Date"])
    raw["accident_year"] = raw["Origin_Date"].dt.year
    raw["evaluation_year"] = raw["Development_Date"].dt.year
    raw["development_period"] = raw["evaluation_year"] - raw["accident_year"] + 1
    return raw


def get_triangle(raw: pd.DataFrame, lob: str, ghr: str, dataset_type: str) -> pd.DataFrame:
    sub = raw[(raw["LOB"] == lob) & (raw["GHR"] == ghr) & (raw["Dataset_type"] == dataset_type)]
    return sub.pivot(index="accident_year", columns="development_period", values="Value").sort_index()


def get_annual(raw: pd.DataFrame, lob: str, ghr: str, dataset_type: str) -> pd.Series:
    sub = raw[(raw["LOB"] == lob) & (raw["GHR"] == ghr) & (raw["Dataset_type"] == dataset_type)]
    return sub.set_index("accident_year")["Value"].sort_index()


def list_segments(raw: pd.DataFrame) -> list[tuple[str, str]]:
    return raw[["LOB", "GHR"]].drop_duplicates().sort_values(["LOB", "GHR"]).apply(tuple, axis=1).tolist()


def load_segment_data(raw: pd.DataFrame, lob: str, ghr: str) -> dict:
    """Todo lo que un segmento (linea LOB/GHR) necesita: triangulos, series anuales, factores
    ATA individuales y problemas de completitud/consistencia ya detectados."""
    incurred = get_triangle(raw, lob, ghr, DATASET_INCURRED)
    paid = get_triangle(raw, lob, ghr, DATASET_PAID)
    return dict(
        incurred=incurred, paid=paid,
        premium=get_annual(raw, lob, ghr, DATASET_PREMIUM),
        company_ultimate=get_annual(raw, lob, ghr, DATASET_ULTIMATE_COMPANY),
        exposure=get_annual(raw, lob, ghr, DATASET_EXPOSURE),
        reported_counts=get_triangle(raw, lob, ghr, DATASET_REPORTED_COUNTS),
        closed_counts=get_triangle(raw, lob, ghr, DATASET_CLOSED_COUNTS),
        factors=individual_factors(incurred),
        data_issues=check_completeness(incurred) + check_paid_le_incurred(paid, incurred),
    )


# ---------------------------------------------------------------------------
# Validación (Data Agent)
# ---------------------------------------------------------------------------

def check_completeness(triangle: pd.DataFrame) -> list[str]:
    issues = []
    latest_ay = triangle.index.max()
    max_dev = triangle.columns.max()
    for ay in triangle.index:
        expected_max_dev = min(max_dev, latest_ay - ay + 1)
        observed = triangle.loc[ay].dropna()
        expected_periods = [d for d in triangle.columns if d <= expected_max_dev]
        missing = [d for d in expected_periods if d not in observed.index]
        if missing:
            issues.append(f"AY {ay}: faltan periodos {missing}")
    return issues


def check_paid_le_incurred(paid: pd.DataFrame, incurred: pd.DataFrame) -> list[str]:
    issues = []
    for ay in incurred.index:
        for dev in incurred.columns:
            p, i = paid.loc[ay, dev], incurred.loc[ay, dev]
            if pd.notna(p) and pd.notna(i) and p > i + 1e-6:
                issues.append(f"AY {ay}, dev {dev}: pagado > incurrido")
    return issues


def check_diagonal_currency(triangle: pd.DataFrame, valuation_year: int) -> list[str]:
    latest_ay = triangle.index.max()
    if latest_ay != valuation_year:
        return [f"El año de ocurrencia más reciente es {latest_ay}, pero la valoración esperada es {valuation_year}."]
    return []


# ---------------------------------------------------------------------------
# Development Agent — factores ATA y medias candidatas
# ---------------------------------------------------------------------------

def individual_factors(triangle: pd.DataFrame) -> pd.DataFrame:
    cols = sorted(triangle.columns)
    factors = pd.DataFrame(index=triangle.index, columns=cols[1:], dtype=float)
    for c1, c2 in zip(cols[:-1], cols[1:]):
        factors[c2] = triangle[c2] / triangle[c1]
    return factors


def default_exclusion(triangle: pd.DataFrame, n_recent: int = DEFAULT_N_YEARS_LDF) -> set:
    """Estado inicial: se incluyen los n_recent años más recientes de cada columna."""
    cols = sorted(triangle.columns)
    exclude = set()
    for c1, c2 in zip(cols[:-1], cols[1:]):
        pair = triangle[[c1, c2]].dropna()
        older = pair.sort_index(ascending=False).index[n_recent:]
        exclude.update((ay, c2) for ay in older)
    return exclude


def candidate_averages(triangle: pd.DataFrame, factors: pd.DataFrame, exclude: set) -> pd.DataFrame:
    """Para cada periodo, las 11 medias candidatas sobre los años NO excluidos."""
    cols = sorted(triangle.columns)
    out = pd.DataFrame(index=AVERAGE_METHODS, columns=cols[1:], dtype=float)
    for c1, c2 in zip(cols[:-1], cols[1:]):
        pair = triangle[[c1, c2]].dropna()
        ays_all = [ay for ay in pair.index if (ay, c2) not in exclude]
        if not ays_all:
            ays_all = list(pair.index)
        ays_desc = sorted(ays_all, reverse=True)
        indiv = factors.loc[ays_all, c2]

        def vol_weighted(ays):
            return pair.loc[ays, c2].sum() / pair.loc[ays, c1].sum() if ays else float("nan")

        for n in range(1, 6):
            out.loc[f"Volume - {n}", c2] = vol_weighted(ays_desc[:n])
        out.loc["Volume - all", c2] = vol_weighted(ays_all)

        max_ay = max(ays_all)
        w = {ay: 0.9 ** (max_ay - ay) for ay in ays_all}
        out.loc["Vol + 0.9 - all", c2] = (
            sum(w[ay] * pair.loc[ay, c2] for ay in ays_all) / sum(w[ay] * pair.loc[ay, c1] for ay in ays_all)
        )
        out.loc["Simple - all", c2] = indiv.mean()
        out.loc["Lowest - all", c2] = indiv.min()
        out.loc["Highest - all", c2] = indiv.max()

        ays_10 = ays_desc[:10]
        if len(ays_10) >= 3:
            v = factors.loc[ays_10, c2]
            trimmed = [ay for ay in ays_10 if ay not in (v.idxmax(), v.idxmin())]
        else:
            trimmed = ays_10
        out.loc["Volume - 10 Ex hi/lo", c2] = vol_weighted(trimmed)
    return out


def canonical_method(name: str, strict: bool = False) -> str:
    """Normaliza el nombre de un método contra AVERAGE_METHODS (case-insensitive). Con
    strict=True lanza un ValueError claro -no un KeyError de pandas- si no existe de verdad."""
    if name in AVERAGE_METHODS:
        return name
    match = next((m for m in AVERAGE_METHODS if m.lower() == name.lower()), None)
    if match is not None:
        return match
    if strict:
        raise ValueError(f"Método '{name}' no reconocido. Métodos válidos: {AVERAGE_METHODS}")
    return name


def selected_ldf_from_candidates(candidates: pd.DataFrame, global_method: str, overrides: dict) -> pd.Series:
    return pd.Series({
        col: candidates.loc[canonical_method(overrides.get(col, global_method), strict=True), col]
        for col in candidates.columns
    })


def bounds_flags(factors: pd.DataFrame, ldf_selected: pd.Series, exclude: set, threshold: float = BOUNDS_THRESHOLD) -> set:
    """Celdas incluidas cuyo factor individual se aparta > threshold del LDF seleccionado."""
    flagged = set()
    for col in factors.columns:
        for ay, val in factors[col].dropna().items():
            if (ay, col) in exclude:
                continue
            if ldf_selected[col] and abs(val - ldf_selected[col]) / ldf_selected[col] > threshold:
                flagged.add((ay, col))
    return flagged


def fit_exponential_tail(ldf: pd.Series) -> tuple[float, str]:
    s = ldf[ldf > 1.0001]
    if len(s) < 3:
        return 1.0, "Datos insuficientes para el ajuste; se usa 1.000."
    x = np.array(s.index, dtype=float)
    y = np.log(s.values - 1.0)
    b, a = np.polyfit(x, y, 1)
    next_x = max(ldf.index) + 1
    implied = 1.0 + np.exp(a + b * next_x)
    return float(np.clip(implied, 1.0, 1.5)), f"Ajuste exponencial -> cola implícita {implied:.4f}."


def fit_tail_chainladder(triangle: pd.DataFrame, ldf: pd.Series, curve: str = "inverse_power") -> tuple[float, str]:
    """Ajuste de cola con el paquete `chainladder` (curva de Sherman/inverse_power por
    defecto -el estandar en la literatura actuarial para ajuste de colas-, o 'exponential').
    Importante: chainladder NO deriva su propio LDF aquí — se le inyecta, vía
    `chainladder.DevelopmentConstant`, el LDF que YA seleccionamos con nuestro propio sistema
    de 11 medias candidatas; chainladder solo ajusta la curva de extrapolación sobre ese mismo
    vector. Import perezoso: si `chainladder` no está instalado, el error solo aparece al usar
    este modo de cola, no al importar el resto de src/reserving.py."""
    import chainladder as cl

    rows = [
        {"origin": ay, "development": ay + dev - 1, "value": val}
        for ay in triangle.index for dev, val in triangle.loc[ay].dropna().items()
    ]
    long_df = pd.DataFrame(rows)
    long_df["origin"] = pd.to_datetime(long_df["origin"].astype(str) + "-01-01")
    long_df["development"] = pd.to_datetime(long_df["development"].astype(str) + "-01-01")
    cl_triangle = cl.Triangle(long_df, origin="origin", development="development", columns="value", cumulative=True)

    patterns = {int((period - 1) * 12): float(value) for period, value in ldf.items()}
    dev_constant = cl.DevelopmentConstant(patterns=patterns, style="ldf").fit_transform(cl_triangle)
    tail_fit = cl.TailCurve(curve=curve).fit(dev_constant)
    tail = float(np.clip(float(tail_fit.tail_.values.flatten()[0]), 1.0, 1.5))
    return tail, f"chainladder.TailCurve(curve='{curve}') sobre nuestro LDF -> cola {tail:.4f}."


def cdf_from_dev(triangle: pd.DataFrame, ldf: pd.Series, tail: float) -> dict:
    max_dev = sorted(triangle.columns)[-1]
    cdf = {max_dev: tail}
    cum = tail
    for c in sorted(ldf.index, reverse=True):
        cum *= ldf[c]
        cdf[c - 1] = cum
    return cdf


def latest_diagonal(triangle: pd.DataFrame) -> pd.Series:
    return pd.Series({ay: triangle.loc[ay].dropna().iloc[-1] for ay in triangle.index})


def latest_dev_period(triangle: pd.DataFrame) -> pd.Series:
    return pd.Series({ay: triangle.loc[ay].dropna().index.max() for ay in triangle.index})


def select_method_auto(pct_developed: float) -> str:
    if pct_developed >= MATURITY_THRESHOLD_CHAIN_LADDER:
        return "Chain-Ladder"
    if pct_developed >= MATURITY_THRESHOLD_BF:
        return "Bornhuetter-Ferguson"
    return "Expected Loss"


def project_full_curve(triangle: pd.DataFrame, ldf: pd.Series, tail: float) -> dict:
    """Por AY: curva observada + proyectada hasta el último periodo, y el ultimate (con cola)."""
    max_dev = sorted(triangle.columns)[-1]
    proj = {}
    for ay in triangle.index:
        row = triangle.loc[ay].dropna()
        latest_dev = row.index.max()
        series = {int(d): float(v) for d, v in row.items()}
        cur = row[latest_dev]
        for d in range(latest_dev + 1, max_dev + 1):
            cur = cur * ldf[d]
            series[d] = float(cur)
        proj[ay] = {"curve": series, "latest_dev": int(latest_dev), "ultimate": float(cur * tail)}
    return proj


def derive_elr_a_priori(
    cl_ultimate: pd.Series, premium: pd.Series, pct_developed: pd.Series,
    maturity_threshold: float = MATURITY_THRESHOLD_ELR_MATURE, min_mature_ays: int = 3,
) -> float:
    """ELR a priori = ultimate Chain-Ladder / prima, agregado sobre los AY maduros (>=90%
    desarrollados); si ninguno llega al umbral, usa los min_mature_ays más desarrollados."""
    mature_ays = pct_developed[pct_developed >= maturity_threshold].index
    if len(mature_ays) == 0:
        mature_ays = pct_developed.nlargest(min(min_mature_ays, len(pct_developed))).index
    return float(cl_ultimate[mature_ays].sum() / premium[mature_ays].sum())


# ---------------------------------------------------------------------------
# El motor único: dadas unas hipótesis YA decididas, calcula ultimate e IBNR
# ---------------------------------------------------------------------------

def apply_assumptions(
    incurred: pd.DataFrame, premium: pd.Series, company_ultimate: pd.Series,
    ldf: pd.Series, tail: float, elr: float, method_by_ay: dict,
) -> dict:
    """Único motor de cálculo: dadas las hipótesis ya decididas (LDF por periodo, cola, ELR y
    método por AY -vengan de RULE_BASED o de LLM_FULL-), calcula cdf, % desarrollado, ultimate
    e IBNR por AY y los totales. Es deliberadamente la única función del proyecto que hace esta
    aritmética; tanto `compute_line_results` (tras derivar las hipótesis con las reglas) como la
    verificación de LLM_FULL (tras parsear las hipótesis que reportó el LLM) llaman a esta misma
    función — así no hay dos implementaciones distintas del mismo cálculo."""
    cdf = cdf_from_dev(incurred, ldf, tail)
    latest_val = latest_diagonal(incurred)
    latest_d = latest_dev_period(incurred)
    pct_developed = latest_d.map(lambda d: 1 / cdf[d])

    cl_ultimate = latest_val * latest_d.map(lambda d: cdf[d])
    bf_ultimate = latest_val + elr * premium * (1 - pct_developed)
    el_ultimate = elr * premium
    ultimate_options = pd.DataFrame({
        "Chain-Ladder": cl_ultimate, "Bornhuetter-Ferguson": bf_ultimate, "Expected Loss": el_ultimate,
    })

    method_final = pd.Series(method_by_ay)
    selected_ultimate = pd.Series({ay: ultimate_options.loc[ay, method_final[ay]] for ay in incurred.index})
    ibnr_final = selected_ultimate - latest_val

    summary = pd.DataFrame({
        "pct_desarrollado": pct_developed, "metodo_final": method_final, "incurrido_actual": latest_val,
        "ultimate_final": selected_ultimate, "ibnr_final": ibnr_final, "ultimate_company": company_ultimate,
    })
    summary["diferencia_%_vs_company"] = (
        (summary["ultimate_final"] - summary["ultimate_company"]) / summary["ultimate_company"] * 100
    )

    return {
        "cdf": cdf, "summary": summary,
        "total_ultimate": float(selected_ultimate.sum()), "total_ibnr": float(ibnr_final.sum()),
    }


def make_default_line_state(
    incurred: pd.DataFrame, accident_years: list,
    n_years_ldf: int = DEFAULT_N_YEARS_LDF, default_global_method: str = DEFAULT_GLOBAL_METHOD,
) -> dict:
    default_excl = default_exclusion(incurred, n_years_ldf)
    return {
        "exclude": set(default_excl), "default_exclude": frozenset(default_excl),
        "global_method": default_global_method, "method_overrides_per_col": {},
        "tail_mode": "none", "tail_manual": 1.02,
        "method_by_ay": {ay: "Automático" for ay in accident_years},
        "rationale": "", "checkpoint_confirmed": False,
    }


def compute_line_results(seg_data: dict, cfg: dict) -> dict:
    """Pipeline RULE_BASED completo para una línea, dada su configuración (`cfg`, con la misma
    forma que `make_default_line_state`): deriva LDF (medias candidatas + selección), cola, ELR
    a priori y método por AY, y llama a `apply_assumptions` para el cálculo final. `seg_data` es
    el dict de una línea (`incurred`, `paid`, `premium`, `company_ultimate`, `factors`, ...) —
    se pasa explícito, no se busca en ningún diccionario global."""
    incurred = seg_data["incurred"]
    premium = seg_data["premium"]
    company_ultimate = seg_data["company_ultimate"]
    factors = seg_data["factors"]

    exclude = cfg["exclude"]
    candidates = candidate_averages(incurred, factors, exclude)
    ldf = selected_ldf_from_candidates(candidates, cfg["global_method"], cfg["method_overrides_per_col"])
    flagged = bounds_flags(factors, ldf, exclude)

    if cfg["tail_mode"] == "manual":
        tail, tail_note = float(cfg["tail_manual"]), f"Cola manual: {cfg['tail_manual']:.3f}."
    elif cfg["tail_mode"] == "exp":
        tail, tail_note = fit_exponential_tail(ldf)
    elif cfg["tail_mode"] == "chainladder":
        tail, tail_note = fit_tail_chainladder(incurred, ldf)
    else:
        tail, tail_note = 1.0, "Sin cola adicional."

    latest_d = latest_dev_period(incurred)
    cdf_preview = cdf_from_dev(incurred, ldf, tail)
    pct_developed_preview = latest_d.map(lambda d: 1 / cdf_preview[d])
    cl_ultimate_preview = latest_diagonal(incurred) * latest_d.map(lambda d: cdf_preview[d])
    elr_a_priori = derive_elr_a_priori(cl_ultimate_preview, premium, pct_developed_preview)

    method_auto = pct_developed_preview.map(select_method_auto)
    method_final, overrides_applied = {}, {}
    for ay in incurred.index:
        choice = cfg["method_by_ay"].get(ay, "Automático")
        if choice == "Automático":
            method_final[ay] = method_auto[ay]
        else:
            method_final[ay] = choice
            if choice != method_auto[ay]:
                overrides_applied[ay] = {"automatico": method_auto[ay], "forzado": choice}

    result = apply_assumptions(incurred, premium, company_ultimate, ldf, tail, elr_a_priori, method_final)

    result.update(dict(
        ldf=ldf, flagged=flagged, tail=tail, tail_note=tail_note, elr_a_priori=elr_a_priori,
        method_auto=method_auto, overrides_applied=overrides_applied,
        proj=project_full_curve(incurred, ldf, tail),
        case_reserve=latest_diagonal(incurred) - latest_diagonal(seg_data["paid"]),
        premium=premium, company_ultimate=company_ultimate,
        global_method=cfg["global_method"], method_overrides_per_col=dict(cfg["method_overrides_per_col"]),
    ))
    return result


# ---------------------------------------------------------------------------
# Reserve walk (Synthesis / Documentation Agent)
# ---------------------------------------------------------------------------

def compute_reserve_walk(prior_lines: list[dict], current_lines: list[dict]) -> dict | None:
    """Descompone el cambio en la reserva no pagada del portfolio entre `prior_lines` (una
    evaluación anterior) y `current_lines` (la actual) en sus componentes: nueva exposición,
    pagos, y cambio en el ultimate estimado de los AY ya conocidos. Cada línea de
    prior_lines/current_lines es un dict con, al menos, `reserva_total`, `pagado_actual` y
    `ultimate_por_ay` ({accident_year: ultimate}). Devuelve None si no hay evaluación anterior
    (`prior_lines` vacío) — quien llama decide cómo mostrarlo (una función pura no imprime nada).
    Misma función tanto si `prior_lines`/`current_lines` vienen de un recálculo en vivo como si
    vienen de paquetes de evaluación ya guardados en JSON."""
    if not prior_lines:
        return None

    prior_ays = {int(ay) for line in prior_lines for ay in line["ultimate_por_ay"].keys()}

    unpaid_prior = sum(line["reserva_total"] for line in prior_lines)
    pagado_prior = sum(line["pagado_actual"] for line in prior_lines)
    ultimate_prior_known = sum(
        v for line in prior_lines for ay, v in line["ultimate_por_ay"].items() if int(ay) in prior_ays
    )

    pagado_actual = sum(line["pagado_actual"] for line in current_lines)
    ultimate_actual_known, ultimate_nueva_exposicion = 0.0, 0.0
    for line in current_lines:
        for ay, v in line["ultimate_por_ay"].items():
            if int(ay) in prior_ays:
                ultimate_actual_known += v
            else:
                ultimate_nueva_exposicion += v

    pagos_entre_evaluaciones = pagado_actual - pagado_prior
    cambio_ultimate_conocido = ultimate_actual_known - ultimate_prior_known
    unpaid_actual = unpaid_prior + ultimate_nueva_exposicion - pagos_entre_evaluaciones + cambio_ultimate_conocido

    return {
        "unpaid_prior": unpaid_prior,
        "nueva_exposicion": ultimate_nueva_exposicion,
        "pagos_entre_evaluaciones": pagos_entre_evaluaciones,
        "cambio_ultimate_conocido": cambio_ultimate_conocido,
        "unpaid_actual": unpaid_actual,
    }


def backtest_ave_by_diagonal(triangle: pd.DataFrame, ldf: pd.Series) -> pd.DataFrame:
    """AvE retrospectivo: para cada transición de periodo ya observada en el triángulo, compara
    el desarrollo esperado (aplicando el LDF seleccionado a la diagonal anterior) contra el real,
    agregado por año de evaluación (diagonal). Usado por 03 (una línea) y 04 (una línea y,
    agregado sobre las 5, el portfolio)."""
    cols = sorted(triangle.columns)
    rows = []
    for ay in triangle.index:
        row = triangle.loc[ay].dropna()
        for c1, c2 in zip(cols[:-1], cols[1:]):
            if c1 in row.index and c2 in row.index:
                rows.append({"eval_year": ay + c2 - 1, "expected_dev": row[c1] * (ldf[c2] - 1), "actual_dev": row[c2] - row[c1]})
    df = pd.DataFrame(rows)
    agg = df.groupby("eval_year")[["expected_dev", "actual_dev"]].sum()
    agg["inesperado"] = agg["actual_dev"] - agg["expected_dev"]
    agg["inesperado_%"] = agg["inesperado"] / agg["expected_dev"] * 100
    return agg


def build_reserve_walk_table(walk: dict, prior_timestamp: str) -> pd.DataFrame:
    """Etiquetas en español (formato Figura 3 del paper de Milliman) para el dict que devuelve
    `compute_reserve_walk` — usado igual por 04 (recálculo en vivo) y 05 (paquetes ya guardados)."""
    return pd.DataFrame([
        {"concepto": f"Reserva no pagada al {prior_timestamp} (evaluación anterior)", "importe": walk["unpaid_prior"]},
        {"concepto": "Más: nueva exposición (AY nuevo desde la evaluación anterior)", "importe": walk["nueva_exposicion"]},
        {"concepto": "Menos: pagos entre evaluaciones", "importe": -walk["pagos_entre_evaluaciones"]},
        {"concepto": "Cambio en el ultimate estimado (AYs ya conocidos)", "importe": walk["cambio_ultimate_conocido"]},
        {"concepto": "Reserva no pagada hoy (evaluación actual)", "importe": walk["unpaid_actual"]},
    ])
