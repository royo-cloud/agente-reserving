# Agente de Reserving — construcción incremental

Implementación propia, paso a paso, del **Reserve Development Agent** ilustrado por el CAS en
*The CAS AI Primer: Practical Guidance for Actuaries* (2nd ed., junio 2026), Apéndice 5
("Illustrative Reserving Agent Workflow"): un workflow multilínea con agentes especializados
(Data, Development, Methods, Synthesis, Documentation) y cuatro checkpoints de revisión humana.

## Referencias

- **Fuente de la arquitectura objetivo**: CAS AI Primer, sección "Agentic AI" (pág. 8–12) y
  Apéndice 5 (pág. 25). Principio rector (ver cita completa en `01_data_agent.ipynb`): toda
  la aritmética corre en código Python/R, nunca directamente en el LLM. Esta es la ruta
  que gobierna el roadmap del proyecto.
- **Referencia de implementación**: [IAA-AITF/Actuarial-AI-Case-Studies](https://github.com/IAA-AITF/Actuarial-AI-Case-Studies),
  en particular `case-studies/2025/data_analysis_multi-agent_system` (LangGraph + OpenAI,
  patrón supervisor/agentes especializados). Este proyecto sigue el mismo stack
  (LangGraph + OpenAI) y el formato de carpeta (`README.md` + notebook + `requirements.txt`)
  usado por ese repositorio, aunque no es una contribución al mismo.
- **Referencia complementaria (secundaria)**: Milliman, *"How to monitor loss development: 3
  diagnostics beyond the loss triangle"* (2026) — introduce tres diagnósticos de gestión:
  actual-vs-esperado, reserve walk y frecuencia/severidad normalizada por exposición. Los tres
  están incorporados como indicadores del Synthesis/Documentation Agent (AvE: secciones 6 y 12
  de `04_...ipynb`; reserve walk: sección 11.5 de `04_...ipynb` y sección 4 de
  `05_documentation_agent.ipynb`; frecuencia/severidad: pestaña homónima de `04_...ipynb`),
  **sin desviar el roadmap principal, que sigue siendo la ruta del CAS**.
- Entorno de desarrollo: **Google Colab**, usando la API de OpenAI (la API key se introduce
  de forma interactiva en cada sesión, nunca se guarda en el notebook ni en el repo).

## Enfoque: "poco a poco"

Siguiendo la recomendación del propio primer ("Nivel 2: empezar acotado — una línea de
negocio, una tarea bien definida, criterios de éxito medibles — y expandir el alcance solo
tras demostrar fiabilidad"), el desarrollo avanza en incrementos pequeños y revisables, cada
uno como su propio notebook:

| # | Notebook | Alcance | Estado |
|---|---|---|---|
| 1 | [`notebooks/01_data_agent.ipynb`](notebooks/01_data_agent.ipynb) | Data Agent: carga los 6 segmentos, valida un triángulo (línea inicial: Autos/RC Personales) — completitud, vigencia de diagonal, pagado ≤ incurrido — y redacta resumen. Checkpoint 1. | ✅ Hecho |
| — | [`notebooks/02_visualizacion_triangulos.ipynb`](notebooks/02_visualizacion_triangulos.ipynb) | Notebook de apoyo (no es un agente): triángulos interactivos, curvas de desarrollo, LDFs, frecuencia/severidad, comparación preliminar vs. benchmark de la compañía. | ✅ Hecho |
| 2 | [`notebooks/03_development_methods_agent.ipynb`](notebooks/03_development_methods_agent.ipynb) | Development Agent + Methods Agent **interactivos** (widgets) para la línea inicial. Checkpoint 2 con overrides justificados y log de auditoría. | ✅ Hecho |
| 3 | [`notebooks/04_multilinea_synthesis_agent.ipynb`](notebooks/04_multilinea_synthesis_agent.ipynb) | Un **selector de línea** da acceso, para cualquiera de las 5 líneas, a un **panel unificado con pestañas** (medias candidatas + ATA clicable, cola y métodos, desarrollo, **Agente vs. Actuario**, **frecuencia y severidad**, AvE, resumen+LLM, checkpoint) con **estado independiente por línea**. Checkpoint 2 por línea + Synthesis Agent (IBNR de portfolio, loss ratio, reserve-to-premium, **reserve walk** contra la evaluación anterior, AvE agregado, reasonableness check, detalle de la línea seleccionada). Checkpoint 3, que guarda un **paquete de evaluación** (`data/audit_log_checkpoint3_portfolio.json` + histórico en `data/audit_log_history.json`) para el Incremento 4. | ✅ Hecho |
| 4 | [`notebooks/05_documentation_agent.ipynb`](notebooks/05_documentation_agent.ipynb) | Documentation Agent: lee el paquete del Checkpoint 3 (no recalcula nada) y genera el documento — resumen ejecutivo con narración LLM y comparación vs. la evaluación anterior, validación (AvE), reserve walk, y tabla de metodologías aplicadas con gráfico interactivo. Checkpoint 4 (sign-off). | ✅ Hecho |

**Nota**: la base tiene 6 combinaciones LOB×GHR, pero `Hogar/Total` es un *rollup* derivado
(= `Atmosféricos` + `Resto`), no una línea de exposición independiente — el Incremento 3 lo
excluye del portfolio (con una comprobación de reconciliación automática) para no contar esa
prima/pérdida dos veces.

### Interactividad del Incremento 2 (`03_development_methods_agent.ipynb`)

El mismo bloque interactivo descrito aquí está también disponible **para las 5 líneas, con un
selector**, dentro de `04_multilinea_synthesis_agent.ipynb` — organizado en un **panel único
con pestañas** (estilo software de reserving) que además añade dos pestañas nuevas: **"Agente
vs. Actuario"** (compara el ultimate 100% automático contra el resultado de tu configuración
actual — el porqué de toda esta interactividad) y **"Frecuencia y severidad"** (coste medio,
frecuencia, nº de siniestros e incurrido por AY). Usa el 03 si solo quieres trabajar una línea
sin el resto del portfolio; usa el 04 si quieres ir y venir entre líneas y ver la síntesis de
portfolio a la vez.

Pensado para que el actuario decida con apoyo visual, no editando código:

- **Tabla de factores individuales + 11 medias candidatas** (al estilo de software de
  reserving profesional): `Volume-1..5`, `Volume-all`, `Vol+0.9-all` (ponderada con
  decaimiento geométrico), `Simple-all`, `Lowest-all`, `Highest-all` y `Volume-10 Ex hi/lo`
  (excluye el más alto y el más bajo). Los años excluidos se muestran en gris cursiva; la
  media actualmente seleccionada por columna se resalta en verde. Un **método global**
  (desplegable) se aplica a todos los periodos, con posibilidad de **override por periodo**.
- **Gráfico de apoyo por transición de periodo** (selector + ◀ ▶, eje X cronológico
  ascendente): factores ATA individuales, barras de volumen (incurrido previo) en eje
  secundario, la media **seleccionada** en rojo grueso, y las otras 10 medias candidatas como
  líneas finas ocultas — se activan haciendo clic en su nombre en la leyenda para comparar.
  **Clic en un punto** para excluirlo/incluirlo (✕ roja = excluido; naranja = incluido pero
  fuera del bounds check, >20% de desviación).
- **Factor de cola**: sin cola (1.000), manual (deslizador), o un ajuste exponencial
  simplificado sobre los propios LDFs (posible mejora futura: curva de Sherman).
- **Método por año de ocurrencia**: automático (regla de madurez) o forzado por año
  (Chain-Ladder / BF / Expected Loss).
- **Vista de portfolio**: desarrollo real (sólido) vs. proyectado (discontinuo) de las 10
  líneas de ocurrencia a la vez, coloreadas por AY.
- **Vista detallada, un año de ocurrencia a la vez**: selector + ◀ ▶ para navegar sin saturar
  la vista. Curva observada/proyectada, líneas de referencia con nombre propio en la leyenda
  para el ultimate seleccionado (con el método usado) y el `Ultimate Cost (Company)`, y el
  **% del ultimate registrado alcanzado** en eje secundario — con una línea de resumen debajo.
- **Tabla de resumen con formato condicional** (color por desviación vs. la compañía, barras
  de magnitud de IBNR).
- **AvE / Backtesting**: dos vistas retrospectivas con el LDF y la cola actualmente
  seleccionados — (1) desarrollo esperado vs. real agregado por año de evaluación (portfolio
  completo de la línea, como un AvE tradicional pero con tu propia metodología), y (2) la
  evolución del ultimate implícito de un AY a través de sus valoraciones sucesivas, para ver
  si la estimación se ha ido estabilizando o sigue siendo volátil. Botón propio
  (**📊 Actualizar AvE/Backtesting**) para no recalcularlo en cada clic.
- **Checkpoint 2** con justificación obligatoria si hay exclusiones, medias/métodos no
  estándar (globales o por periodo), cola manual, u overrides de método por año, y log de
  auditoría en JSON (`data/audit_log_checkpoint2_<LOB>_<GHR>.json`).

Los widgets (`ipywidgets`) funcionan de forma nativa en Colab. El gráfico clicable usa
`plotly.graph_objects.FigureWidget`, que en Plotly 6.x requiere el paquete `anywidget`
(incluido en `requirements.txt` y en la celda de instalación) — funciona igual en Jupyter y en
Colab; si el primer clic de la sesión no responde, vuelve a ejecutar esa celda una vez (el
canal del widget a veces tarda un instante en establecerse tras un reinicio).

Los clics en el gráfico de LDFs recalculan al instante. Tras cambiar el factor de cola o el
método de algún año, pulsa **🔄 Recalcular** para propagar el cambio a la tabla y al gráfico de
desarrollo; el resumen del LLM y el checkpoint usan siempre el último resultado recalculado.

### Del checkpoint al documento: por qué hay que subir los JSON de `data/`

El Checkpoint 3 de `04_multilinea_synthesis_agent.ipynb` guarda dos ficheros en `data/`:
`audit_log_checkpoint3_portfolio.json` (la evaluación actual) y `audit_log_history.json` (lista
de todas las evaluaciones confirmadas hasta ahora). `05_documentation_agent.ipynb` **los lee, no
recalcula nada** — por eso, a diferencia de otros artefactos de prueba, estos dos ficheros **sí
hay que subirlos a GitHub** después de confirmar el Checkpoint 3: como cada sesión de Colab
parte de un `git clone` limpio, sin ese commit el Documentation Agent no tendría con qué
trabajar en la siguiente sesión, y el **reserve walk** (sección 11.5 del notebook 04 y sección 4
del 05) tampoco tendría una "evaluación anterior" con la que comparar la próxima vez.

Antes, el Synthesis Agent mostraba una columna `movimiento_ultima_eval` (la diferencia entre las
dos últimas diagonales del triángulo de incurrido) que no se correspondía con ningún diagnóstico
real y confundía más de lo que aclaraba. Se ha sustituido por un **reserve walk** propiamente
dicho (segundo diagnóstico del paper de Milliman): descompone el movimiento de la reserva no
pagada del portfolio entre la evaluación anterior (el último Checkpoint 3 del histórico) y la
actual en nueva exposición, pagos y cambio en el ultimate estimado — con gráfico de cascada. La
primera vez que se confirma un Checkpoint 3 no hay evaluación anterior con la que comparar (el
notebook lo indica explícitamente); a partir de la segunda vez que se confirme, se rellena con
un movimiento real.

## Datos

`data/synthetic_reserving_data.csv` (y su equivalente `.xlsx`) es una base **sintética**
generada a partir de la plantilla real de la base de datos modelo del usuario (misma
estructura de columnas, mismos segmentos y mismo periodo, pero con valores inventados —
la plantilla original venía a cero). Esto permite desarrollar y probar el agente de punta a
punta sin usar datos reales, y sustituir el CSV por datos reales el día que estén disponibles
sin tocar el código (mismo esquema exacto).

Esquema (formato "tidy"/long, una fila por celda):

| columna | descripción |
|---|---|
| `LOB` | línea de negocio (`Autos`, `Hogar`) |
| `GHR` | garantía/segmento dentro de la línea |
| `Business` | canal (`Direct`) |
| `Type_of_claim` | tipo de siniestro (`Only Attritional`) |
| `Origin_Date` | año de ocurrencia (1 de enero de ese año) |
| `Development_Date` | fecha de evaluación (1 de enero del año de evaluación) |
| `Dataset_type` | qué mide la fila (ver abajo) |
| `Value` | valor numérico |

**6 segmentos** (LOB × GHR) — cada uno equivale a una "línea" del diagrama del CAS:

| LOB | GHR | Tipo de cola (aprox.) |
|---|---|---|
| Autos | RC Personales | Larga (daño corporal) |
| Autos | RC Materiales | Media |
| Autos | Daños Propios | Corta |
| Hogar | Atmosféricos | Corta (volátil) |
| Hogar | Resto | Media |
| Hogar | Total | (= Atmosféricos + Resto) |

**13 `Dataset_type`**: 8 en formato triángulo (`Paid Claims`, `Incurred Claims`,
`Outstanding Claims`, `Recoveries`, `Paid ALAE`, `Reported/Open/Closed Claim Counts`) y 5
anuales, uno por año de ocurrencia (`Exposure Measure`, `Ultimate Premiums`,
`IBNR (Company)`, `Ultimate Cost (Company)`, `Gross to Net Ratio (Company)` — estos últimos
son el **indicador booked de la compañía**, útil para comparar contra el IBNR/ultimate que
calcule nuestro propio agente, en el espíritu de un análisis actual-vs-esperado).

Cuando se disponga de datos reales: sustituir `data/synthetic_reserving_data.csv`
manteniendo exactamente este esquema de columnas, o ajustar `DATA_PATH` en los notebooks.

## Cómo ejecutar

### Opción A — GitHub + Colab (recomendado para ir guardando el avance)

1. **Crear el repositorio en GitHub** (una sola vez):
   ```bash
   cd "Agente-Reserving-CAS"
   git init
   git add .
   git commit -m "Incremento 1: Data Agent + visualizacion de triangulos"
   ```
   Luego crea un repo vacío en GitHub (botón "New repository", sin README/licencia) y
   conéctalo:
   ```bash
   git remote add origin https://github.com/<tu-usuario>/agente-reserving-cas.git
   git branch -M main
   git push -u origin main
   ```
2. **Abrir un notebook en Colab directamente desde GitHub**: en [colab.research.google.com](https://colab.research.google.com),
   pestaña "GitHub", pega la URL de tu repo y selecciona el notebook (p. ej.
   `notebooks/01_data_agent.ipynb`). Colab lo abre en modo lectura desde GitHub.
3. **Guardar cambios de vuelta a GitHub**: en Colab, `Archivo → Guardar una copia en GitHub`,
   eligiendo la misma ruta/rama. Así cada sesión de trabajo queda versionada. **Importante**:
   esto solo sube el notebook que tienes abierto — no sube los ficheros que ese notebook haya
   escrito en `data/`. Tras confirmar el **Checkpoint 3** de `04_multilinea_synthesis_agent.ipynb`
   (que guarda `data/audit_log_checkpoint3_portfolio.json` y `data/audit_log_history.json`, el
   insumo de `05_documentation_agent.ipynb`), súbelos también con una celda de shell dentro del
   propio Colab, p. ej.:
   ```bash
   %cd /content/agente-reserving
   !git add data/audit_log_checkpoint3_portfolio.json data/audit_log_history.json
   !git commit -m "Checkpoint 3: nueva evaluacion de portfolio"
   !git push
   ```
4. El notebook necesita `data/synthetic_reserving_data.csv` en `../data/` relativo a
   `notebooks/`: si clonaste el repo completo en el entorno de Colab (`!git clone ...` en la
   primera celda) la ruta relativa ya funciona tal cual.

### Opción B — Subida manual a Colab (para probar rápido, sin Git)

1. Ve a [colab.research.google.com](https://colab.research.google.com) → "Subir" → selecciona
   `01_data_agent.ipynb` (o el que quieras ejecutar).
2. En el panel lateral izquierdo (icono de carpeta), sube también
   `synthetic_reserving_data.csv` a la carpeta `/content/`.
3. Cambia `DATA_PATH = "../data/synthetic_reserving_data.csv"` por
   `DATA_PATH = "synthetic_reserving_data.csv"` (ruta plana, ya que no hay estructura de
   carpetas al subir archivos sueltos).
4. Ejecuta las celdas en orden. Cuando se solicite, pega tu API key de OpenAI (con tu cuenta
   ya creada, la key se genera en [platform.openai.com/api-keys](https://platform.openai.com/api-keys)).

En ambos casos:
5. Revisa el resumen del agente correspondiente (y, en el notebook 2, los flags de bounds y la
   tabla de IBNR).
6. **Confirma el checkpoint humano** (`checkpoint_1_confirmed` / `checkpoint_2_confirmed = True`)
   antes de considerar el incremento cerrado.

## Principios de gobernanza (del propio primer, aplicados aquí)

- Human-in-the-loop en cada checkpoint: ningún agente avanza de etapa sin confirmación
  explícita del actuario.
- Toda la aritmética (factores de desarrollo, IBNR, ratios) se calcula en Python puro; el
  LLM solo interpreta, redacta o decide entre alternativas ya calculadas.
- Versión de modelo fijada explícitamente (`gpt-4o-mini` en el notebook 1) para reproducibilidad.
- El resumen de cada agente se limita a los datos que se le pasan explícitamente — no se le
  pide al LLM que "invente" ni recalcule cifras.
