"""Shared notebook presentation. No model calls or reserving assumptions live here."""
from html import escape
import math
import numpy as np
import pandas as pd
import ipywidgets as widgets
from IPython.display import HTML, display
import plotly.graph_objects as go
import plotly.io as pio

COLORS = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#e11d48", "#64748b"]
CSS = """
<style>
.rv-shell {font-family:Inter,system-ui,sans-serif;color:#172b4d;width:100%;box-sizing:border-box}
.rv-hero {background:linear-gradient(115deg,#101e38,#193c60);color:#fff;
 padding:28px 32px;border-radius:18px;margin:12px 0 20px}
.rv-eyebrow {font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#8de2d4}
.rv-hero h1 {font-size:30px;font-weight:650;letter-spacing:-1px;margin:8px 0;color:#fff}
.rv-hero p {color:#d0dfed;max-width:850px;line-height:1.6;margin:8px 0}
.rv-cards {display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:12px 0}
.rv-card {background:#fff;border:1px solid #dce5ef;border-radius:12px;padding:18px}
.rv-label {color:#52657b;font-size:12px;font-weight:600}
.rv-value {font-size:25px;font-weight:650;letter-spacing:-.7px;color:#142b49;margin:7px 0}
.rv-note {color:#60728a;font-size:12px;line-height:1.5}
.rv-banner {border-left:4px solid #0d9488;padding:14px 18px;background:#f0fdfa;
 color:#154e47;border-radius:0 10px 10px 0;margin:12px 0}
.rv-panel {padding:16px;border:1px solid #dce5ef;border-radius:14px;background:#fff;box-sizing:border-box}
.rv-panel .widget-hbox {flex-wrap:wrap;gap:8px}
.rv-panel .widget-button {border-radius:8px;font-weight:600;min-height:36px;
 height:auto;white-space:normal;line-height:1.35}
.rv-panel .widget-button:focus-visible {outline:3px solid #2563eb;outline-offset:2px}
.rv-panel .widget-label {color:#405571}
.rv-panel .widget-tab > .p-TabBar .p-TabBar-tab {padding:10px 14px}
.rv-panel .widget-tab-contents {padding:16px 8px}
.rv-panel table {font-size:12px;border-collapse:collapse}
.rv-panel th {background:#edf3f9;color:#233e60;padding:9px;text-align:right}
.rv-panel td {padding:8px;border-bottom:1px solid #e5edf5}
.rv-panel .widget-output {max-width:100%;overflow-x:auto}
@media(max-width:700px) {.rv-hero {padding:20px}.rv-hero h1 {font-size:24px}}
</style>
"""

# Colab outputs may live in separate documents. Each HTML fragment must carry
# its own presentation instead of depending on install_theme in another cell.
def styled_html(markup):
    import re
    rules = {}
    for selector, body in re.findall(r"([.][a-z-]+)\s*\{([^{}]+)\}", CSS):
        rules.setdefault(selector[1:], body)
    def inline(match):
        classes = match.group(1)
        style = ";".join(rules.get(c, "") for c in classes.split())
        return 'class="' + classes + '" style="' + style + '"'
    # Existing per-element styles take precedence, e.g. the active phase border.
    markup = re.sub(r'class="([^"]+)"(?: style="([^"]*)")?',
                    lambda m: inline(m)[:-1] + ';' + (m.group(2) or '') + '"', markup)
    return markup


def install_theme():
    """Explicit template registration; never monkey-patch Plotly or widget classes."""
    pio.templates["reserving"] = go.layout.Template(
        layout=dict(
            font=dict(family="Inter, Arial, sans-serif", size=12, color="#334155"),
            paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc", colorway=COLORS,
            title=dict(font=dict(size=19, color="#142b49"), x=0.02),
            margin=dict(l=65, r=35, t=80, b=90),
            hoverlabel=dict(bgcolor="#142b49", font_color="white"),
            xaxis=dict(showgrid=False, zeroline=False, automargin=True),
            yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#94a3b8", automargin=True),
            legend=dict(orientation="h", y=-0.18, x=0),
        )
    )
    pio.templates.default = "plotly_white+reserving"
    display(HTML(CSS))
    try:
        from google.colab import output
    except ImportError:
        pass
    else:
        output.enable_custom_widget_manager()

def hero(title, subtitle, stage="RESERVING / ACTUARIAL WORKSPACE"):
    display(HTML(styled_html('<div class="rv-shell rv-hero"><div class="rv-eyebrow">'
                 + escape(stage) + '</div><h1 style="color:white;font-size:30px;margin:8px 0">' + escape(title)
                 + '</h1><p style="color:#d0dfed;line-height:1.6">' + escape(subtitle) + '</p></div>')))

def number(value, percent=False):
    if value is None:
        return "—"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return "—"
    if percent:
        return f"{value:.1%}"
    return f"{value:,.0f}"

def cards(items):
    """Items are (label, already formatted value, explanatory note). Escape all data."""
    return widgets.HTML(styled_html('<div class="rv-shell rv-cards">' + "".join(
        '<div class="rv-card"><div class="rv-label">' + escape(str(label))
        + '</div><div class="rv-value">' + escape(str(value))
        + '</div><div class="rv-note">' + escape(str(note)) + '</div></div>'
        for label, value, note in items) + '</div>'), layout=widgets.Layout(width='100%'))

def notice(message):
    return widgets.HTML(styled_html('<div class="rv-shell rv-banner">' + escape(str(message)) + '</div>'), layout=widgets.Layout(width='100%'))

def workflow_strip(active):
    """Orientation only: highlight a phase without implying checkpoint approval."""
    stages = [
        ("data", "Data", "Checkpoint 1 · Datos"),
        ("development", "Development → Control de factores → Methods", "Checkpoint 2 · Línea"),
        ("synthesis", "Synthesis → Razonabilidad", "Checkpoint 3 · Portfolio"),
        ("documentation", "Documentation", "Checkpoint 4 · Firma final"),
    ]
    content = '<div class="rv-shell rv-cards">'
    for key, label, checkpoint in stages:
        border = "border-top:4px solid #0d9488;" if key == active else ""
        content += ('<div class="rv-card" style="' + border + '"><div class="rv-label">'
                    + escape(label) + '</div><div class="rv-note">' + escape(checkpoint) + '</div></div>')
    content += '</div>'
    if active == "benchmark":
        content += '<p>Benchmark auxiliar · no añade fases ni sustituye checkpoints.</p>'
    return widgets.HTML(styled_html(content), layout=widgets.Layout(width="100%"))

def bounds_review(result):
    """Expose the engine's flags between Development and Methods without recomputing them."""
    flagged = sorted(result.get("flagged", []))
    details = "; ".join(f"AY {ay}, desarrollo {dev}" for ay, dev in flagged)
    return panel(
        cards([("Factores señalados", str(len(flagged)), "Resultado del control automático vigente")]),
        notice(details if flagged else "Sin factores señalados por el control automático vigente."),
        notice("Revisa las señales antes de seleccionar métodos. Una señal no excluye automáticamente el factor ni confirma la línea."),
    )

def panel(*children):
    box = widgets.VBox(list(children), layout=widgets.Layout(width="100%", grid_gap="12px", padding="16px", border="1px solid #dce5ef"))
    box.add_class("rv-panel")
    return box

def tabs(sections):
    widget = widgets.Tab(children=[panel(*children) for _, children in sections])
    for i, (title, _) in enumerate(sections):
        widget.set_title(i, title)
    widget.layout.width = "100%"
    return widget

def polish(fig):
    fig.update_layout(template="plotly_white+reserving", width=None, autosize=True)
    return fig

def show_chart(fig):
    polish(fig).show(config={"responsive": True, "displaylogo": False,
                            "toImageButtonOptions": {"format": "svg", "filename": "reserving-chart"}})

def result_cards(result):
    return cards([
        ("Ultimate", number(result.get("total_ultimate")), "Estimación seleccionada · €"),
        ("IBNR", number(result.get("total_ibnr")), "Ultimate menos incurrido · €"),
        ("Factor de cola", number(result.get("tail")) if result.get("tail") is None
         else f'{result["tail"]:.4f}', "Hipótesis vigente"),
        ("Factores señalados", str(len(result.get("flagged", []))), "Requieren revisión; no exclusión automática"),
    ])

def latest(triangle):
    return triangle.apply(lambda row: row.dropna().iloc[-1] if row.notna().any() else np.nan, axis=1)

def safe_ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.ne(0))).replace([np.inf, -np.inf], np.nan)

def triangle_figure(triangle, title, factors=False):
    data = triangle.replace([np.inf, -np.inf], np.nan)
    fig = go.Figure(go.Heatmap(
        z=data.to_numpy(dtype=float), x=[str(c) for c in data.columns],
        y=[str(i) for i in data.index], colorscale="Teal" if not factors else "Blues",
        hoverongaps=False, colorbar=dict(title="Factor" if factors else "Valor"),
        hovertemplate="AY %{y}<br>Desarrollo %{x}<br>Valor: %{z:,.4f}<extra></extra>",
    ))
    fig.update_layout(title=title, height=max(390, 25 * len(data) + 160),
                      xaxis_title="Periodo de desarrollo", yaxis_title="Año de ocurrencia")
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category")
    return polish(fig)

def comparison_figure(frame, columns, title, ylabel="€"):
    fig = go.Figure()
    for i, (column, label) in enumerate(columns):
        fig.add_bar(x=[str(v) for v in frame.index], y=frame[column], name=label,
                    marker_color=COLORS[i % len(COLORS)],
                    hovertemplate="%{x}<br>%{fullData.name}: %{y:,.0f}<extra></extra>")
    fig.update_layout(title=title, yaxis_title=ylabel, barmode="group", height=430)
    return polish(fig)

def triangle_explorer(raw):
    """Read-only exploration; changing any control never invokes an LLM."""
    segment_values = sorted(set(zip(raw["LOB"], raw["GHR"])))
    segment = widgets.Dropdown(options=[(f"{a} / {b}", (a, b)) for a, b in segment_values],
                               description="Segmento:", layout=widgets.Layout(width="330px"))
    metric = widgets.Dropdown(options=["Incurred Claims", "Paid Claims", "Reported Claim Counts",
                                      "Closed Claim Counts"], description="Medida:")
    mode = widgets.ToggleButtons(options=["Acumulado", "Incremental", "Factores"], description="Vista:")
    years = sorted(raw["accident_year"].dropna().unique())
    year = widgets.SelectionRangeSlider(options=[int(y) for y in years],
                                        index=(0, len(years)-1), description="AY:",
                                        continuous_update=False, layout=widgets.Layout(width="400px"))
    outputs = [widgets.Output() for _ in range(5)]
    summary = widgets.VBox()
    views = tabs([("Triángulo", [outputs[0]]), ("Curvas", [outputs[1]]), ("Datos", [outputs[2]]),
                  ("Frecuencia y severidad", [outputs[3]]), ("Compañía", [outputs[4]])])

    def render(_=None):
        from IPython.display import clear_output
        lob, ghr = segment.value
        sub = raw[(raw["LOB"] == lob) & (raw["GHR"] == ghr)]
        def get(kind):
            return sub[sub["Dataset_type"] == kind].pivot(
                index="accident_year", columns="development_period", values="Value"
            ).sort_index().sort_index(axis=1).loc[year.value[0]:year.value[1]]
        tri = get(metric.value)
        view = tri.copy()
        if mode.value == "Incremental":
            view = tri.diff(axis=1)
            if len(tri.columns):
                view.iloc[:, 0] = tri.iloc[:, 0]
        elif mode.value == "Factores":
            view = tri.div(tri.shift(axis=1).replace(0, np.nan)).iloc[:, 1:]
        view = view.replace([np.inf, -np.inf], np.nan)
        diag = latest(tri)
        summary.children = (cards([
            ("Segmento", f"{lob} / {ghr}", "Agregado: no sumar con sus componentes" if (lob, ghr) == ("Hogar", "Total") else "Línea seleccionada"),
            ("Última diagonal", number(diag.sum(min_count=1)), metric.value + " · AY seleccionados"),
            ("Años visibles", str(len(tri)), f"{year.value[0]} – {year.value[1]}"),
            ("Celdas observadas", str(int(tri.notna().sum().sum())), "Los huecos no se convierten en ceros"),
        ]),)
        for output in outputs:
            output.clear_output(wait=True)
        with outputs[0]:
            if view.empty or not view.notna().any().any():
                display(notice("No hay observaciones para esta selección."))
            else:
                show_chart(triangle_figure(view, f"{metric.value} · {mode.value}", mode.value == "Factores"))
        with outputs[1]:
            fig = go.Figure()
            for ay, row in view.iterrows():
                fig.add_scatter(x=[str(c) for c in view.columns], y=row, mode="lines+markers",
                                name=str(ay), connectgaps=False,
                                hovertemplate="Desarrollo %{x}<br>%{y:,.3f}<extra>AY %{fullData.name}</extra>")
            fig.update_layout(title=f"Curvas · {mode.value}", xaxis_title="Periodo de desarrollo",
                              yaxis_title="Factor" if mode.value == "Factores" else "Valor", height=460)
            show_chart(fig)
        with outputs[2]:
            display(view.style.format("{:,.3f}" if mode.value == "Factores" else "{:,.0f}", na_rep="—"))
        def annual(kind):
            return sub[sub["Dataset_type"] == kind].set_index("accident_year")["Value"].reindex(tri.index)
        incurred = latest(get("Incurred Claims"))
        reported = latest(get("Reported Claim Counts"))
        paid = latest(get("Paid Claims"))
        diagnostics = pd.DataFrame({
            "Frecuencia / 1.000": safe_ratio(reported, annual("Exposure Measure")) * 1000,
            "Severidad (€)": safe_ratio(incurred, reported),
            "Tasa de cierre": safe_ratio(latest(get("Closed Claim Counts")), reported),
        })
        with outputs[3]:
            display(notice("Cada AY tiene distinta madurez: las diferencias no implican por sí solas cambios de riesgo."))
            for column in ["Frecuencia / 1.000", "Severidad (€)"]:
                show_chart(comparison_figure(diagnostics, [(column, column)], column, column))
            display(diagnostics.style.format({"Frecuencia / 1.000": "{:.2f}", "Severidad (€)": "{:,.0f}",
                                              "Tasa de cierre": "{:.1%}"}, na_rep="—"))
        with outputs[4]:
            booked = pd.DataFrame({"Pagado": paid, "Incurrido": incurred,
                                   "Ultimate registrado": annual("Ultimate Cost (Company)")})
            show_chart(comparison_figure(booked, [(v, v) for v in booked.columns],
                                          "Última diagonal y ultimate registrado"))
            display(notice("El ultimate registrado es una referencia de compañía; no es una nueva estimación ni un AvE."))
            display(booked.style.format("{:,.0f}", na_rep="—"))
    for control in (segment, metric, mode, year):
        control.observe(render, names="value")
    render()
    return panel(widgets.HBox([segment, metric], layout=widgets.Layout(flex_flow="row wrap", grid_gap="12px", width="100%")), mode, year, summary, views)
