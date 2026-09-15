"""Workflow structure and interactive state checks without model requests."""
import ast
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
def notebook(name):
    return json.loads((ROOT / 'notebooks' / name).read_text())
def source(cell):
    value = cell['source']
    return ''.join(value) if isinstance(value, list) else value

class WorkflowTests(unittest.TestCase):
    def test_data_visuals_precede_first_checkpoint(self):
        cells = notebook('01_data_agent.ipynb')['cells']
        visual = next(i for i,c in enumerate(cells) if 'display(panel(notice("Data Agent' in source(c))
        approval = next(i for i,c in enumerate(cells) if 'checkpoint_1_confirmed = False' in source(c))
        self.assertLess(visual, approval)

    def test_development_bounds_methods_review_order(self):
        for filename, assignment in [('03_development_methods_agent.ipynb','workbench'),
                                     ('04_multilinea_synthesis_agent.ipynb','main_tab')]:
            cell = next(c for c in notebook(filename)['cells'] if source(c).startswith(assignment + ' = tabs('))
            sections = ast.parse(source(cell)).body[0].value.args[0].elts
            self.assertEqual([s.elts[0].value for s in sections],
                             ['Development', 'Control de factores', 'Methods', 'Checkpoint 2'])
            controls = [n.id for n in ast.walk(sections[0]) if isinstance(n, ast.Name)]
            self.assertIn('tail_mode', controls)
            self.assertNotIn('method_grid', controls)

    def test_single_line_panel_constructs_without_model_requests(self):
        import IPython.display
        from langchain_openai import ChatOpenAI
        from src import notebook_ui as ui
        scope = {"__name__": "__main__"}
        cwd = Path.cwd()
        os.chdir(ROOT / "notebooks")
        try:
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-not-a-real-key"}), patch.object(ChatOpenAI, "invoke", side_effect=AssertionError("Unexpected model request")), patch.object(IPython.display, "display"), patch.object(ui, "display"), patch.object(ui, "show_chart"), patch("src.data_review_ui.show_chart"), patch("src.data_review_ui.display"):
                for cell in notebook("03_development_methods_agent.ipynb")["cells"]:
                    text = source(cell)
                    if cell["cell_type"] == "code" and not text.startswith(("# Colab:", "!pip")):
                        exec(text, scope)
                self.assertEqual(scope["workbench"].get_title(0), "Development")
                self.assertFalse(scope["checkpoint_2_confirmed"])
        finally:
            os.chdir(cwd)

    def test_data_agent_opens_without_api_key_or_model_calls(self):
        import IPython.display
        from src import data_review_ui as review_ui
        from src import notebook_ui as ui
        scope = {"__name__": "__main__"}
        cwd = Path.cwd()
        os.chdir(ROOT / "notebooks")
        try:
            with patch.object(review_ui.DataReviewPanel, "_default_client", side_effect=AssertionError("Unexpected client")), patch.object(IPython.display, "display"), patch.object(ui, "display"), patch.object(ui, "show_chart"), patch.object(review_ui, "show_chart"), patch.object(review_ui, "display"):
                for cell in notebook("01_data_agent.ipynb")["cells"]:
                    text = source(cell)
                    if cell["cell_type"] == "code" and not text.startswith(("# Colab:", "!pip")):
                        exec(text, scope)
                self.assertFalse(scope["checkpoint_1_confirmed"])
                self.assertEqual(scope["data_review_panel"].states[scope["data_review_panel"].active]["entry"]["origin"], "plantilla Python")
        finally:
            os.chdir(cwd)

    def test_multiline_widgets_and_review_boundaries(self):
        import IPython.display
        from langchain_openai import ChatOpenAI
        from src import notebook_ui as ui
        scope = {'__name__': '__main__'}
        cwd = Path.cwd()
        os.chdir(ROOT / 'notebooks')
        try:
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-not-a-real-key'}), \
                 patch.object(ChatOpenAI, 'invoke', side_effect=AssertionError('Unexpected model request')), \
                 patch.object(IPython.display, 'display'), patch.object(ui, 'display'), \
                 patch.object(ui, 'show_chart'), patch('src.data_review_ui.show_chart'), patch('src.data_review_ui.display'):
                for cell in notebook('04_multilinea_synthesis_agent.ipynb')['cells']:
                    text = source(cell)
                    if cell['cell_type'] != 'code' or text.startswith(('# Colab:', '!pip')):
                        continue
                    if text.startswith('if not checkpoint_1_confirmed:'):
                        with self.assertRaisesRegex(RuntimeError, 'Checkpoint 1'):
                            exec(text, scope)
                        scope['confirm_data_check'].value = True
                        scope['confirm_data_button'].click()
                        self.assertTrue(scope['checkpoint_1_confirmed'])
                    if 'def synthesize_portfolio():' in text:
                        with self.assertRaisesRegex(RuntimeError, 'Checkpoint 2'):
                            exec(text, scope)
                        break
                    exec(text, scope)
                self.assertEqual([scope['main_tab'].get_title(i) for i in range(4)],
                                 ['Development', 'Control de factores', 'Methods', 'Checkpoint 2'])
                for segment in scope['SEGMENTS']:
                    scope['segment_selector'].value = segment
                    scope['confirm_current_line']()
                    self.assertTrue(scope['line_state'][segment]['checkpoint_confirmed'])
                portfolio, _, _ = scope['synthesize_portfolio']()
                self.assertEqual(len(portfolio), len(scope['SEGMENTS']) + 1)
                scope['segment_selector'].value = scope['SEGMENTS'][0]
                self.assertTrue(all(s['checkpoint_confirmed'] for s in scope['line_state'].values()))
                scope['tail_mode'].value = 'manual'
                self.assertFalse(scope['cur']()['checkpoint_confirmed'])
                with self.assertRaisesRegex(RuntimeError, 'Checkpoint 2'):
                    scope['synthesize_portfolio']()
        finally:
            os.chdir(cwd)

if __name__ == '__main__':
    unittest.main()
