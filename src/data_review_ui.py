"""Interactive review letters and evidence exhibits before Data Review checkpoint."""
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import ipywidgets as widgets
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from IPython.display import HTML, clear_output, display

from .data_review import (MODEL, METRICS, atomic_json, build_review, fallback_letter,
                          generate_letter, serializable)
from .notebook_ui import CSS, cards, notice, panel, polish, show_chart


def frame(item):
    m=item['matrix']
    return pd.DataFrame(m['values'],index=m['ay'],columns=m['development'],dtype=float)


def evidence_table(item):
    if item['kind']=='alignment':
        return pd.DataFrame(item['detail']).rename(columns={
            'ay':'AY','development':'Desarrollo','latest':'Último valor','peer_count':'Pares',
            'peer_mean':'Media pares','peer_std':'Desv. muestral','clipped_z':'z limitado',
            'contribution':'Contribución antes del límite global','reason':'Motivo de exclusión'})
    if item['kind']=='premium':
        return pd.DataFrame([dict(año=k,prima=v) for k,v in item['annual'].items()])
    if item['kind']=='quality':return pd.DataFrame({'Incidencia':item['issues'] or ['Sin incidencias en los controles ejecutados']})
    return pd.DataFrame(item['detail'])


def evidence_fact(item):
    if item['kind']=='alignment':
        score='No calculable' if item['score'] is None else f"{item['score']:+.3f}"
        return f"Score {score}; cohortes elegibles {item['eligible_cohorts']}/{item['total_cohorts']}."
    if item['kind']=='premium':
        if item['ratio'] is None:return item['reason']
        return (f"Prima {item['start_year']}: {item['start']:,.0f}; prima {item['end_year']}: {item['end']:,.0f}; "
                f"factor {item['ratio']:.4f}; variación acumulada {item['growth']:+.1%}.")
    if item['kind']=='quality':return f"Incidencias en los controles ejecutados: {item['issue_count']}."
    return 'Última diagonal de cada AY: distintas madureces; no es una comparación ajustada por madurez.'


def evidence_figure(item):
    fig=go.Figure()
    if item['kind']=='alignment':
        data=frame(item)
        for ay,row in data.iterrows():
            fig.add_scatter(x=data.columns.tolist(),y=row.tolist(),name=str(ay),mode='lines',
                            line=dict(color='#94a3b8',width=1),opacity=.65,showlegend=False,
                            connectgaps=False,hovertemplate=f'AY {ay}<br>Dev %{{x}}<br>%{{y:.4f}}<extra></extra>')
        points=[r for r in item['detail'] if r['latest'] is not None]
        fig.add_scatter(x=[r['development'] for r in points],y=[r['latest'] for r in points],
                        customdata=[[r['ay'],r['peer_count']] for r in points],
                        name='Último dato de cada AY',mode='markers',marker=dict(color='#db2777',size=10,symbol='diamond'),
                        hovertemplate='AY %{customdata[0]}<br>Dev %{x}<br>%{y:.4f}<br>Pares %{customdata[1]}<extra></extra>')
        fig.update_yaxes(title_text=item['unit'],tickformat='.0%' if item['unit']=='ratio' else '.3f')
        fig.update_xaxes(title_text='Periodo de desarrollo',dtick=1)
    elif item['kind']=='premium':
        fig.add_bar(x=list(item['annual']),y=list(item['annual'].values()),name='Prima registrada',marker_color='#0d9488')
        fig.update_yaxes(title_text='Prima · unidades monetarias de la fuente')
    elif item['kind']=='quality':
        data=frame(item)
        fig.add_heatmap(x=data.columns.tolist(),y=data.index.tolist(),z=data.notna().astype(int).values,
                        zmin=0,zmax=1,colorscale=[[0,'#fce7f3'],[1,'#0d9488']],showscale=False,
                        hovertemplate='AY %{y}<br>Dev %{x}<br>Observado: %{z}<extra></extra>')
        fig.update_yaxes(autorange='reversed',title_text='AY')
        fig.update_xaxes(title_text='Desarrollo · futuros y huecos figuran como no observados')
    else:
        data=pd.DataFrame(item['detail'])
        if not data.empty:fig.add_bar(x=data['ay'],y=data['frequency'],name='Frecuencia / 1.000',marker_color='#0d9488')
        fig.update_yaxes(title_text='Frecuencia / 1.000 exposiciones; otros KPI en tabla')
    fig.update_layout(title=item['label'],height=350)
    return polish(fig)


def dashboard_figure(review):
    keys=[k for k in METRICS if k!='premium_growth']
    fig=go.Figure(go.Bar(x=[review['metrics'][k]['score'] for k in keys],
                        y=[METRICS[k] for k in keys],orientation='h',
                        marker_color=['#db2777' if (review['metrics'][k]['score'] or 0)>=2 else '#0d9488' for k in keys],
                        hovertemplate='%{y}<br>Score %{x:.3f}<extra></extra>'))
    fig.update_layout(title='Diagnósticos de alineamiento',height=330)
    fig.update_xaxes(range=[-10,10],title_text='Score LCP [-10, +10]')
    return polish(fig)


def review_html(review, entry, answers):
    """Self-contained exhibit with authoritative numeric evidence beside each question."""
    letter=entry['letter']
    body=[CSS,'<main class="rv-shell">',f'<h1>Carta de revisión · {escape(review["segment"])}</h1>',
          f'<p>Valoración: {review["valuation_year"]} · Borrador para revisión humana · Origen: {escape(entry["origin"])}</p>',
          '<p>'+escape(review['ultimate_basis'])+'</p>',
          '<p>Diagnósticos LCP, secciones 4.2–4.7; estructura inspirada en figura 19 (pág. 36). No es una validación predictiva.</p>',
          '<p>'+escape(letter['summary'])+'</p>',dashboard_figure(review).to_html(full_html=False,include_plotlyjs=True)]
    growth=review['evidence']['premium_growth']
    body.append('<p>'+escape(evidence_fact(growth))+'</p>')
    if entry.get('previous_questions'):
        body.append('<details><summary>Formulación anterior de las preguntas; revisar respuestas conservadas</summary>'
                    + ''.join('<p>'+escape(q['question'])+'</p>' for q in entry['previous_questions'])+'</details>')
    for index,q in enumerate(letter['questions'],1):
        item=review['evidence'][q['evidence_id']];answer=answers.get(q['evidence_id'],{})
        body.extend([f'<section><h2>{index}. {escape(q["question"])}</h2>',
                     '<p><b>Evidencia '+escape(item['id'])+':</b> '+escape(evidence_fact(item))+'</p>',
                     evidence_figure(item).to_html(full_html=False,include_plotlyjs=False),
                     evidence_table(item).to_html(index=False,escape=True,na_rep='—'),
                     '<p><b>Hipótesis a contrastar:</b> '+escape(' '.join(q['hypotheses']))+'</p>',
                     '<p><b>Próxima comprobación:</b> '+escape(q['next_step'])+'</p>',
                     '<p><b>Estado:</b> '+escape(answer.get('status','Pendiente'))+'</p>',
                     '<p><b>Responsable:</b> '+escape(answer.get('owner',''))+'</p>',
                     '<p><b>Respuesta / evidencia adicional:</b> '+escape(answer.get('response',''))+'</p></section>'])
    body.extend(['<p>Estas respuestas no confirman el Checkpoint 1 ni modifican reservas.</p>',
                 '<p>Snapshot: '+escape(review['data_hash'])+'</p></main>'])
    return '<!doctype html><html lang="es"><meta charset="utf-8"><title>Carta de revisión</title><body>'+''.join(body)+'</body></html>'


def save_review_bundle(directory, review, entry, answers):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    base=directory/f'revision_{review["valuation_year"]}_{review["data_hash"][:12]}_{stamp}'
    snapshot=dict(review=review,generation=entry,answers=answers,status='borrador',
                  saved_at=datetime.now(timezone.utc).isoformat(),checkpoint_1_confirmed=False)
    atomic_json(base.with_suffix('.json'),snapshot)
    base.with_suffix('.html').write_text(review_html(review,entry,answers),encoding='utf-8')
    return base.with_suffix('.html'),base.with_suffix('.json')


class MissingReviewKey(ValueError):
    """An explicit credential field is empty; never prompt on kernel stdin."""


class DataReviewPanel(widgets.VBox):
    """Generate only on click; each segment/snapshot keeps independent draft and answers."""
    def __init__(self, raw, segments, valuation_year, *, client_factory=None,
                 cache_path='../data/data_review_cache.json', output_dir='../data/data_reviews'):
        self.raw=raw.copy(deep=True)
        self.valuation_year=valuation_year
        self.client_factory=client_factory or self._default_client
        self.cache_path=cache_path;self.output_dir=output_dir
        self.states={};self.answer_widgets={};self.active=None
        self.selector=widgets.Dropdown(options=[(f'{a} / {b}',(a,b)) for a,b in segments],description='Línea:',layout=widgets.Layout(width='330px',max_width='100%'))
        self.generate_button=widgets.Button(description='Generar carta con LLM',button_style='primary',layout=widgets.Layout(width='210px',height='40px',flex='0 0 auto'))
        self.save_button=widgets.Button(description='Guardar carta y respuestas',button_style='success',layout=widgets.Layout(width='245px',height='40px',flex='0 0 auto'))
        self.api_key=widgets.Password(description='Clave OpenAI:',placeholder='Solo si no está configurada en el entorno',
                                      style={'description_width':'100px'},layout=widgets.Layout(width='460px',max_width='100%'))
        self.status=widgets.HTML(layout=widgets.Layout(width='100%'))
        self.body=widgets.VBox()
        super().__init__([notice('Revisión del dato · Checkpoint 1. Explora las evidencias y registra tus respuestas. Genera la carta cuando quieras incorporar la revisión del LLM.'),
                          widgets.HBox([self.selector,self.generate_button,self.save_button],layout=widgets.Layout(flex_flow='row wrap',grid_gap='10px',width='100%')),self.api_key,self.status,self.body],layout=widgets.Layout(width='100%',padding='16px',border='1px solid #dce5ef',grid_gap='12px'))
        self.add_class('rv-panel')
        self.selector.observe(self._select,names='value')
        self.generate_button.on_click(self._generate)
        self.save_button.on_click(self._save)
        self._select()

    def _default_client(self):
        import os
        from langchain_openai import ChatOpenAI
        key=self.api_key.value.strip() or os.environ.get('OPENAI_API_KEY','').strip()
        if not key:
            raise MissingReviewKey()
        return ChatOpenAI(api_key=key,model=MODEL,temperature=0,max_tokens=1600,max_retries=0,timeout=60,
                          model_kwargs={'response_format':{'type':'json_object'}})

    def _capture(self):
        if self.active is not None:
            self.states[self.active]['answers'].update({k:{field:widget.value for field,widget in fields.items()}
                                                 for k,fields in self.answer_widgets.items()})

    def _select(self,_=None):
        self._capture()
        seg=self.selector.value
        if seg not in self.states:
            review=build_review(self.raw,*seg,self.valuation_year)
            self.states[seg]=dict(review=review,entry=dict(letter=fallback_letter(review),origin='plantilla Python',
                                                         model=None,data_hash=review['data_hash'],from_cache=False),answers={})
        self.active=seg
        self._render()

    def _render(self):
        state=self.states[self.active];review=state['review'];entry=state['entry']
        scores=[(METRICS[k],'—' if review['metrics'][k]['score'] is None else f"{review['metrics'][k]['score']:+.2f}",
                 f"{review['metrics'][k]['eligible_cohorts']} cohortes elegibles") for k in METRICS if k!='premium_growth']
        summary=widgets.Output()
        with summary:
            show_chart(dashboard_figure(review))
        ranking=sorted((k for k in METRICS if k!='premium_growth'),
                       key=lambda k:abs(review['metrics'][k]['score'] or 0),reverse=True)[:3]
        top=[]
        for key in ranking:
            output=widgets.Output()
            with output:show_chart(evidence_figure(review['evidence'][key]))
            top.append(output)
        exhibits=widgets.Tab(children=top)
        tab_labels={'incurred_alignment':'Incurridos','paid_alignment':'Pagados','incurred_gradient':'Gradiente incurrido','paid_gradient':'Gradiente pagado'}
        for i,key in enumerate(ranking):exhibits.set_title(i,tab_labels[key])
        questions=[];self.answer_widgets={}
        for q in entry['letter']['questions']:
            item=review['evidence'][q['evidence_id']]
            existing=state['answers'].get(q['evidence_id'],{})
            fields=dict(status=widgets.Dropdown(options=['Pendiente','En análisis','Resuelta'],value=existing.get('status','Pendiente'),description='Estado:'),
                        owner=widgets.Text(value=existing.get('owner',''),description='Responsable:'),
                        response=widgets.Textarea(value=existing.get('response',''),description='Respuesta:',layout=widgets.Layout(width='100%',height='90px')))
            self.answer_widgets[q['evidence_id']]=fields
            proof=widgets.Output()
            with proof:
                show_chart(evidence_figure(item))
                display(evidence_table(item).style.format(na_rep='—'))
            question=panel(widgets.HTML('<h3>'+escape(q['question'])+'</h3>'),notice(evidence_fact(item)),proof,
                           widgets.HTML('<b>Hipótesis a contrastar:</b> '+escape(' '.join(q['hypotheses']))),
                           widgets.HTML('<b>Próxima comprobación:</b> '+escape(q['next_step'])),*fields.values())
            questions.append(question)
        accordion=widgets.Accordion(children=questions,selected_index=0)
        for i,q in enumerate(entry['letter']['questions']):accordion.set_title(i,f"{i+1}. {review['evidence'][q['evidence_id']]['label']}")
        self.status.value=escape('Borrador · '+entry['origin']+(' · caché' if entry.get('from_cache') else ''))
        revision_note=notice('Las preguntas han cambiado. Revisa las respuestas conservadas antes de marcarlas como resueltas.') if entry.get('previous_questions') else None
        self.body.children=tuple(x for x in (revision_note,cards(scores),notice(evidence_fact(review['evidence']['premium_growth'])),summary,
                            notice('Tres diagnósticos destacados por magnitud del score, sin atribución causal.'),exhibits,
                            widgets.HTML('<h3>Discusión</h3><p>'+escape(entry['letter']['summary'])+'</p>'),accordion) if x is not None)

    def _generate(self,_=None):
        self._capture()
        self.generate_button.disabled=self.selector.disabled=self.save_button.disabled=True
        self.status.value='Generando borrador…'
        try:
            state=self.states[self.active]
            # Construct the client lazily too, so cached reuse never asks for a key.
            owner=self
            class LazyClient:
                def invoke(self,messages):return owner.client_factory().invoke(messages)
            new_entry=generate_letter(state['review'],LazyClient(),self.cache_path)
            previous=state['entry']['letter']['questions']
            if previous != new_entry['letter']['questions']:
                new_entry['previous_questions']=previous
                for answer in state['answers'].values():
                    answer['status']='Pendiente'
            elif 'previous_questions' in state['entry']:
                new_entry['previous_questions']=state['entry']['previous_questions']
            state['entry']=new_entry
            self._render()
        except MissingReviewKey:
            self.status.value=notice('Introduce la clave OpenAI en el campo superior y vuelve a pulsar Generar carta con LLM. El borrador sigue disponible.').value
        except Exception as exc:
            messages={'AuthenticationError':'La clave no ha sido aceptada. Revisa tu clave OpenAI.',
                      'RateLimitError':'OpenAI ha indicado un límite de cuota o de solicitudes. Revisa tu cuenta antes de volver a intentar.',
                      'APITimeoutError':'OpenAI no ha respondido dentro del tiempo de espera.',
                      'APIConnectionError':'No se ha podido conectar con OpenAI.',
                      'ValueError':'La respuesta recibida no cumple el formato de la carta.',
                      'JSONDecodeError':'La respuesta recibida no cumple el formato de la carta.'}
            message=messages.get(type(exc).__name__,'No se ha podido completar la carta ('+type(exc).__name__+').')
            self.status.value=notice(message+' Se conservan el borrador y las respuestas.').value
        finally:
            self.api_key.value=''
            self.generate_button.disabled=self.selector.disabled=self.save_button.disabled=False

    def _save(self,_=None):
        self._capture()
        state=self.states[self.active]
        try:
            paths=save_review_bundle(self.output_dir,state['review'],state['entry'],state['answers'])
            self.status.value=escape('Revisión guardada: '+', '.join(str(p) for p in paths))
        except Exception as exc:
            self.status.value=escape('No se pudo guardar la revisión ('+type(exc).__name__+'). Las respuestas siguen en esta sesión.')
