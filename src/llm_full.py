"""
Soporte para la vía de cálculo LLM_FULL (payload, prompt, caché y verificación aritmética),
usado por 06_llm_full_benchmark.ipynb.

La llamada al LLM en sí (el objeto `ChatOpenAI` y su `.invoke(...)`) se queda en el notebook —
aquí solo vive lo que es puro: construir el payload, la clave de caché, y verificar el
resultado. La verificación reutiliza `apply_assumptions` de `src.reserving`: es el MISMO motor
que usa `compute_line_results` para RULE_BASED, solo que aquí las hipótesis (LDF, cola, ELR,
método por AY) vienen de lo que reportó el LLM en vez de derivarse con las reglas.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from src.reserving import (
    REQUIRED_METHODS, apply_assumptions, latest_diagonal, latest_dev_period,
    load_json_or_default, save_json,
)

FORBIDDEN_PAYLOAD_KEYS = {
    "company_ultimate", "Ultimate Cost (Company)", "IBNR (Company)", "ultimate_company", "ibnr_company",
}

SYSTEM_PROMPT = '''Eres un actuario senior de reserving (P&C) haciendo un analisis de \
extremo a extremo para UNA sola linea de negocio, a partir de su triangulo de siniestros y los \
diagnosticos que se te dan. Debes: revisar los patrones de desarrollo, detectar posibles \
outliers, decidir que factores excluir, seleccionar los LDF por periodo, seleccionar el factor \
de cola, seleccionar el ELR (a priori) y su fuente, elegir el metodo (Chain-Ladder, \
Bornhuetter-Ferguson o Expected Loss) para CADA año de ocurrencia de la lista "accident_years", \
calcular el porcentaje desarrollado, el ultimate y el IBNR para CADA año de ocurrencia, y los \
totales del portfolio de esa linea. Indica tambien tu nivel de confianza global (0 a 1), si esta \
evaluacion requiere revision humana (true/false), codigos de razonamiento breves, y una \
justificacion corta (2-3 frases).

Responde EXCLUSIVAMENTE con un objeto JSON valido, sin texto adicional, sin markdown, sin \
comentarios, con EXACTAMENTE esta forma (incluye TODOS los accident_years en "method_by_ay" y en \
"calculation", y TODOS los development_periods menos el primero en "ldf_by_period"):

{
  "development": {"exclusions": [{"accident_year": 2016, "period": 3}], "ldf_by_period": {"2": 1.35, "3": 1.18}},
  "tail": {"value": 1.03},
  "elr": {"value": 0.64, "source": "historical_mature"},
  "method_by_ay": {"2016": "Chain-Ladder", "2017": "Bornhuetter-Ferguson"},
  "calculation": {"2016": {"pct_developed": 1.0, "ultimate": 2380000, "ibnr": 0}},
  "total_ultimate": 10000000,
  "total_ibnr": 2500000,
  "confidence": 0.76,
  "human_review_required": true,
  "reasoning_codes": ["immature_year", "volatile_development"],
  "rationale": "Breve explicacion."
}'''


# ---------------------------------------------------------------------------
# Payload compacto (sin anchoring) para el LLM
# ---------------------------------------------------------------------------

def _series_to_json(s: pd.Series, ndigits: int = 0) -> dict:
    return {str(k): (None if pd.isna(v) else round(float(v), ndigits)) for k, v in s.items()}


def _triangle_to_json(df: pd.DataFrame, ndigits: int = 0) -> dict:
    return {str(ay): {str(c): round(float(v), ndigits) for c, v in row.dropna().items()} for ay, row in df.iterrows()}


def detect_outliers(factors: pd.DataFrame, z_threshold: float = 1.5) -> list:
    """Diagnóstico de apoyo (no una decisión): factores cuyo z-score dentro de su columna
    supera el umbral. El LLM decide si de verdad los excluye o no."""
    flags = []
    for col in factors.columns:
        s = factors[col].dropna()
        if len(s) < 3:
            continue
        mu, sigma = s.mean(), s.std()
        if sigma == 0 or pd.isna(sigma):
            continue
        for ay, v in s.items():
            z = (v - mu) / sigma
            if abs(z) > z_threshold:
                flags.append({"accident_year": int(ay), "period": int(col), "factor": round(float(v), 4), "z_score": round(float(z), 2)})
    return flags


def build_llm_payload(seg_data: dict, lob: str, ghr: str, valuation_date: str) -> dict:
    """JSON compacto con triángulos, factores, medias de referencia, posibles outliers, prima,
    exposición y counts — deliberadamente SIN Ultimate/IBNR de compañía (ver `assert_no_anchoring`)."""
    incurred, factors = seg_data["incurred"], seg_data["factors"]
    cols = sorted(incurred.columns)

    volume_avg_by_period = {}
    for c1, c2 in zip(cols[:-1], cols[1:]):
        pair = incurred[[c1, c2]].dropna()
        volume_avg_by_period[str(c2)] = round(float(pair[c2].sum() / pair[c1].sum()), 4)

    return {
        "segment": {"lob": lob, "ghr": ghr},
        "valuation_date": valuation_date,
        "accident_years": [int(ay) for ay in incurred.index],
        "development_periods": [int(c) for c in cols],
        "triangle_incurred": _triangle_to_json(incurred),
        "triangle_paid": _triangle_to_json(seg_data["paid"]),
        "ata_factors_individual": _triangle_to_json(factors, ndigits=4),
        "ata_simple_average_by_period": {str(c): round(float(factors[c].dropna().mean()), 4) for c in factors.columns},
        "ata_volume_weighted_average_by_period": volume_avg_by_period,
        "possible_outliers": detect_outliers(factors),
        "latest_diagonal_incurred": _series_to_json(latest_diagonal(incurred)),
        "latest_diagonal_paid": _series_to_json(latest_diagonal(seg_data["paid"])),
        "latest_development_period_by_accident_year": {str(ay): int(v) for ay, v in latest_dev_period(incurred).items()},
        "premium": _series_to_json(seg_data["premium"]),
        "exposure": _series_to_json(seg_data["exposure"], ndigits=2),
        "reported_claim_counts_latest": _series_to_json(latest_diagonal(seg_data["reported_counts"])),
        "closed_claim_counts_latest": _series_to_json(latest_diagonal(seg_data["closed_counts"])),
    }


def assert_no_anchoring(payload: dict) -> None:
    blob = json.dumps(payload)
    for key in FORBIDDEN_PAYLOAD_KEYS:
        assert key not in blob, f"El payload del LLM contiene una clave prohibida (anchoring): {key}"


def build_user_prompt(payload: dict) -> str:
    return "Datos actuariales de la linea a analizar (JSON compacto):\n" + json.dumps(payload, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Caché — data_hash + segment + valuation_date + model + prompt_version
# ---------------------------------------------------------------------------

def compute_data_hash(seg_data: dict) -> str:
    parts = {
        "incurred": _triangle_to_json(seg_data["incurred"], ndigits=2),
        "paid": _triangle_to_json(seg_data["paid"], ndigits=2),
        "premium": _series_to_json(seg_data["premium"], ndigits=2),
        "exposure": _series_to_json(seg_data["exposure"], ndigits=4),
        "reported_counts": _triangle_to_json(seg_data["reported_counts"], ndigits=2),
        "closed_counts": _triangle_to_json(seg_data["closed_counts"], ndigits=2),
    }
    blob = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def make_cache_key(lob: str, ghr: str, valuation_date: str, data_hash: str, model: str, prompt_version: str) -> str:
    raw = f"{data_hash}|{lob}/{ghr}|{valuation_date}|{model}|{prompt_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def load_cache(path: str) -> dict:
    return load_json_or_default(path, {})


def save_cache(path: str, cache: dict) -> None:
    save_json(path, cache)


# ---------------------------------------------------------------------------
# Verificación aritmética — reutiliza apply_assumptions, no reimplementa nada
# ---------------------------------------------------------------------------

def python_verify_llm_result(seg_data: dict, llm_result: dict) -> dict:
    """Recalcula ultimate e IBNR con `apply_assumptions` (el mismo motor que RULE_BASED),
    aplicando exactamente las hipótesis que reportó el LLM. Si el LLM omite algún periodo en
    `ldf_by_period` se asume 1.0 (sin desarrollo adicional); si omite algún AY en
    `method_by_ay` se asume Chain-Ladder — ambos casos quedan registrados explícitamente, no se
    ocultan, porque son en sí mismos una señal de calidad de la respuesta."""
    incurred, premium, company_ultimate = seg_data["incurred"], seg_data["premium"], seg_data["company_ultimate"]
    ays = list(incurred.index)
    cols = sorted(incurred.columns)

    dev = llm_result.get("development") or {}
    ldf_raw = dev.get("ldf_by_period") or {}
    ldf = pd.Series({int(k): float(v) for k, v in ldf_raw.items()})
    missing_ldf_periods = [c for c in cols[1:] if c not in ldf.index]
    for c in missing_ldf_periods:
        ldf[c] = 1.0
    ldf = ldf.sort_index()

    tail = float((llm_result.get("tail") or {}).get("value", 1.0))
    elr = float((llm_result.get("elr") or {}).get("value", 0.0))

    method_by_ay_raw = llm_result.get("method_by_ay") or {}
    missing_method_ays = [ay for ay in ays if str(ay) not in method_by_ay_raw]
    method_by_ay = {
        ay: (method_by_ay_raw.get(str(ay)) if method_by_ay_raw.get(str(ay)) in REQUIRED_METHODS else "Chain-Ladder")
        for ay in ays
    }

    result = apply_assumptions(incurred, premium, company_ultimate, ldf, tail, elr, method_by_ay)
    result.update({
        "ldf_used": {str(k): float(v) for k, v in ldf.items()}, "tail_used": tail, "elr_used": elr,
        "missing_ldf_periods_defaulted_to_1": missing_ldf_periods,
        "missing_method_ays_defaulted_to_chain_ladder": missing_method_ays,
    })
    return result


def compute_arithmetic_diagnostics(llm_result: dict, python_verified: dict, tolerance_pct: float = 1.0) -> dict:
    """Compara el total_ultimate que el propio LLM reportó contra el que Python recalculó con
    las MISMAS hipótesis. Un desajuste aquí es error aritmético del LLM, no mal juicio actuarial
    (el juicio se evalúa comparando python_verified contra RULE_BASED/compañía, no aquí)."""
    py_total = python_verified["total_ultimate"]
    llm_total = llm_result.get("total_ultimate") if llm_result else None
    if llm_total is None or py_total == 0:
        return {"arithmetic_absolute_error": None, "arithmetic_percentage_error": None, "arithmetic_pass": False}
    abs_err = float(llm_total) - py_total
    pct_err = abs_err / py_total * 100
    return {
        "arithmetic_absolute_error": abs_err, "arithmetic_percentage_error": pct_err,
        "arithmetic_pass": abs(pct_err) <= tolerance_pct,
    }
