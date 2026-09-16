"""Presentation regression tests; no credentials, network or model calls required."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src import notebook_ui as ui

class PresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(ui, "display"):
            ui.install_theme()

    def test_notebook_python_syntax_and_clean_outputs(self):
        for path in Path("notebooks").glob("*.ipynb"):
            notebook = json.loads(path.read_text())
            ids = [cell["id"] for cell in notebook["cells"]]
            self.assertEqual(len(ids), len(set(ids)))
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = cell["source"]
                source = "".join(source) if isinstance(source, list) else source
                source = "\n".join(line for line in source.splitlines()
                                   if not line.startswith(("!", "%")))
                ast.parse(source, filename=str(path))
                self.assertEqual(cell["outputs"], [])

    def test_gaps_and_zero_denominators_are_not_fabricated(self):
        frame = pd.DataFrame([[0, 2], [3, np.nan], [np.nan, np.nan]])
        self.assertEqual(ui.latest(frame).iloc[0], 2)
        self.assertTrue(np.isnan(ui.latest(frame).iloc[2]))
        ratio = ui.safe_ratio(pd.Series([1., 3.]), pd.Series([0., 2.]))
        self.assertTrue(np.isnan(ratio.iloc[0]))
        self.assertEqual(ratio.iloc[1], 1.5)
        fig = ui.triangle_figure(frame, "Triangle")
        self.assertTrue(np.isnan(fig.data[0].z[1][1]))
        self.assertFalse(fig.data[0].hoverongaps)
        self.assertIsNone(fig.layout.width)

    def test_dynamic_html_escaped_and_missing_metrics_visible(self):
        html = ui.cards([("<script>", "<img>", "&")]).value
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;img&gt;", html)
        for value in [None, np.nan, np.inf]:
            self.assertEqual(ui.number(value), "—")

    def test_cards_keep_layout_without_global_stylesheet(self):
        from html.parser import HTMLParser
        class Elements(HTMLParser):
            def __init__(self): super().__init__(); self.elements=[]
            def handle_starttag(self,tag,attrs): self.elements.append(dict(attrs))
        parser=Elements();parser.feed(ui.cards([('Indicador','12','Detalle')]).value)
        by_class={e.get('class'):e.get('style','') for e in parser.elements}
        self.assertIn('display:grid',by_class['rv-shell rv-cards'])
        self.assertIn('padding:18px',by_class['rv-card'])
        self.assertIn('font-size:25px',by_class['rv-value'])
        self.assertIn('border-left',ui.notice('Información').value)

    def test_explorer_renders_and_all_controls_refresh(self):
        raw = pd.read_csv("data/synthetic_reserving_data.csv", parse_dates=["Origin_Date", "Development_Date"])
        raw["accident_year"] = raw["Origin_Date"].dt.year
        raw["development_period"] = raw["Development_Date"].dt.year - raw["accident_year"] + 1
        with patch.object(ui, "show_chart") as chart, patch.object(ui, "display"):
            explorer = ui.triangle_explorer(raw)
            segment, metric = explorer.children[0].children
            mode, years = explorer.children[1:3]
            first = chart.call_count
            segment.value = segment.options[-1][1]
            metric.value = "Paid Claims"
            mode.value = "Incremental"
            mode.value = "Factores"
            years.value = (years.options[-1], years.options[-1])
            self.assertGreater(chart.call_count, first)
            self.assertEqual(len(explorer.children[-1].children), 5)

if __name__ == "__main__":
    unittest.main()

