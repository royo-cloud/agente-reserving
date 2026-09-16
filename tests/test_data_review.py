import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from src.data_review import (alignment_score, log_gradients, premium_growth, build_review,
                             llm_payload, validate_letter, fallback_letter, generate_letter)
from src.reserving import load_raw
ROOT=Path(__file__).resolve().parents[1]

class MetricTests(unittest.TestCase):
    def test_alignment_formula(self):
        t=pd.DataFrame([[1,1,8,9],[2,3,9,np.nan],[3,5,np.nan,np.nan],[4,np.nan,np.nan,np.nan]],
                       index=[2001,2002,2003,2004],columns=[1,2,3,4])
        r=alignment_score(t)
        self.assertAlmostEqual(r['score'],(6+2*3/math.sqrt(2))/2)
        self.assertEqual(r['eligible_cohorts'],2)
        self.assertAlmostEqual(sum(x['contribution'] or 0 for x in r['detail']),r['uncapped_score'])
        self.assertEqual(r['detail'][-1]['peer_count'],3)
        self.assertEqual(r['detail'][-1]['peer_std'],1)
    def test_caps_and_undefined(self):
        t=pd.DataFrame([[1,1,8,9],[2,3,9,np.nan],[3,100,np.nan,np.nan],[100,np.nan,np.nan,np.nan]],columns=[1,2,3,4])
        self.assertEqual(alignment_score(t)['score'],10)
        self.assertEqual(alignment_score(t)['uncapped_score'],12.5)
        self.assertEqual(alignment_score(-t)['score'],-10)
        self.assertIsNone(alignment_score(pd.DataFrame([[1],[1],[1]]))['score'])
        self.assertIsNone(alignment_score(pd.DataFrame())['score'])
    def test_gradients_invalid_endpoints(self):
        t=pd.DataFrame([[2.,4.,2.],[1.,2.,0.]],index=[2001,2002],columns=[1,2,3])
        g=log_gradients(t)
        self.assertAlmostEqual(g.loc[2001,2],-g.loc[2001,3])
        self.assertTrue(pd.isna(g.loc[2002,3]))
        r=alignment_score(g,{2001:3,2002:3})
        self.assertIsNone(r['detail'][1]['latest'])
        self.assertEqual(r['detail'][1]['development'],3)
        self.assertTrue(log_gradients(pd.DataFrame([[2.,4.]],columns=[1,3])).isna().all().all())
    def test_growth_exact_calendar(self):
        p=pd.Series({2019:100.,2020:120.,2025:180.})
        self.assertEqual(premium_growth(p,2025)['ratio'],1.5)
        self.assertEqual(premium_growth(p,2025)['growth'],.5)
        self.assertIsNone(premium_growth(p.drop(2020),2025)['ratio'])
        p[2020]=0
        self.assertIsNone(premium_growth(p,2025)['ratio'])

class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load_raw(ROOT/'data/synthetic_reserving_data.csv')
        cls.review=build_review(cls.raw,'Autos','RC Personales',2025)
    def test_snapshot_and_future_cutoff(self):
        changed=self.raw.copy()
        sel=(changed.LOB=='Autos')&(changed.GHR=='RC Personales')&(changed.Dataset_type=='Ultimate Cost (Company)')
        changed.loc[sel,'Value']*=2
        alt=build_review(changed,'Autos','RC Personales',2025)
        self.assertAlmostEqual(alt['metrics']['incurred_alignment']['score'],self.review['metrics']['incurred_alignment']['score'])
        self.assertAlmostEqual(alt['metrics']['incurred_gradient']['score'],self.review['metrics']['incurred_gradient']['score'])
        self.assertNotEqual(alt['data_hash'],self.review['data_hash'])
        future=self.raw[(self.raw.LOB=='Autos')&(self.raw.GHR=='RC Personales')].iloc[:1].copy()
        future['Development_Date']=pd.Timestamp('2027-01-01');future['Value']=1e20
        res=build_review(pd.concat([self.raw,future],ignore_index=True),'Autos','RC Personales',2025)
        self.assertEqual(res['metrics'],self.review['metrics'])
        self.assertNotIn('matrix',json.dumps(llm_payload(res)))
        json.dumps(res,allow_nan=False)
    def test_missing_and_duplicate_evidence(self):
        subset=self.raw[(self.raw.LOB=='Autos')&(self.raw.GHR=='RC Personales')]
        duplicate=pd.concat([subset,subset[subset.Dataset_type=='Incurred Claims'].iloc[:1]])
        r=build_review(duplicate,'Autos','RC Personales',2025)
        self.assertIsNone(r['metrics']['incurred_alignment']['score'])
        self.assertTrue(any('Duplicados' in i for i in r['evidence']['data_quality']['issues']))
        r=build_review(subset[subset.Dataset_type!='Ultimate Cost (Company)'],'Autos','RC Personales',2025)
        self.assertIsNone(r['metrics']['paid_alignment']['score'])
        self.assertIsNotNone(r['metrics']['paid_gradient']['score'])
    def test_schema(self):
        letter=fallback_letter(self.review);validate_letter(letter,self.review)
        for field,value in [('evidence_id','invented'),('question','¿Riesgo 88%?')]:
            bad=copy.deepcopy(letter);bad['questions'][0][field]=value
            with self.assertRaises(ValueError):validate_letter(bad,self.review)
        bad=copy.deepcopy(letter);bad['questions'][1]['evidence_id']=bad['questions'][0]['evidence_id']
        with self.assertRaises(ValueError):validate_letter(bad,self.review)
    def test_cache_and_failed_response(self):
        client=Mock();client.invoke.return_value=SimpleNamespace(content=json.dumps(fallback_letter(self.review)),usage_metadata={'input_tokens':123})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cache.json'
            self.assertFalse(generate_letter(self.review,client,path)['from_cache'])
            self.assertTrue(generate_letter(self.review,client,path)['from_cache'])
            self.assertEqual(client.invoke.call_count,1)
            generate_letter(self.review,client,path,model='other-model')
            changed=copy.deepcopy(self.review);changed['data_hash']='other-snapshot'
            generate_letter(changed,client,path)
            self.assertEqual(client.invoke.call_count,3)
            client.invoke.return_value=SimpleNamespace(content='invalid')
            with self.assertRaises(ValueError):generate_letter(self.review,client,Path(directory)/'bad.json')
            self.assertFalse((Path(directory)/'bad.json').exists())
    def test_missing_key_does_not_read_stdin_and_preserves_draft(self):
        import os
        from unittest.mock import patch
        from src import data_review_ui as ui
        from src.notebook_ui import install_theme
        with patch('src.notebook_ui.display'):install_theme()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), \
             patch('getpass.getpass', side_effect=AssertionError('stdin unavailable')), \
             patch.object(ui, 'display'), patch.object(ui, 'show_chart'):
            panel=ui.DataReviewPanel(self.raw,[('Autos','RC Personales')],2025,cache_path=Path(directory)/'cache.json')
            previous=panel.states[panel.active]['entry']
            panel._generate()
            self.assertIn('Introduce la clave OpenAI',panel.status.value)
            self.assertIs(previous,panel.states[panel.active]['entry'])
            self.assertFalse(panel.generate_button.disabled)
            with patch('langchain_openai.ChatOpenAI') as factory:
                panel.api_key.value='test-placeholder'
                panel._default_client()
                self.assertEqual(factory.call_args.kwargs['api_key'],'test-placeholder')
                self.assertNotIn('OPENAI_API_KEY',os.environ)

    def test_panel_generation_selection_answers_export(self):
        from src import data_review_ui as ui
        from src.notebook_ui import install_theme
        with patch('src.notebook_ui.display'):install_theme()
        factory=Mock()
        with tempfile.TemporaryDirectory() as directory,patch.object(ui,'show_chart'),patch.object(ui,'display'):
            panel=ui.DataReviewPanel(self.raw,[('Autos','RC Personales'),('Hogar','Resto')],2025,client_factory=factory,cache_path=Path(directory)/'cache.json',output_dir=directory)
            self.assertFalse(factory.called)
            key=next(iter(panel.answer_widgets));panel.answer_widgets[key]['response'].value='<script>dato</script>'
            panel.selector.value=('Hogar','Resto');panel.selector.value=('Autos','RC Personales')
            self.assertEqual(panel.answer_widgets[key]['response'].value,'<script>dato</script>')
            self.assertFalse(factory.called)
            panel._save()
            self.assertIn('&lt;script&gt;dato&lt;/script&gt;',next(Path(directory).glob('*.html')).read_text())
            saved=json.loads(next(Path(directory).glob('*.json')).read_text())
            self.assertFalse(saved['checkpoint_1_confirmed'])
            factory.return_value.invoke.return_value=SimpleNamespace(content=json.dumps(fallback_letter(self.review)),usage_metadata={})
            panel._generate();panel._generate()
            self.assertEqual(factory.call_count,1)
            self.assertTrue(panel.states[panel.active]['entry']['from_cache'])
if __name__=='__main__':unittest.main()
