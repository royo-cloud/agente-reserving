# Interfaz y orden del workflow

La interfaz sigue el **Apéndice 5, página 25**, de *The CAS AI Primer: Practical Guidance for Actuaries* (2.ª edición, junio de 2026). Las visualizaciones se integran dentro de sus fases.

| Orden | Fase | Contenido | Revisión humana |
| --- | --- | --- | --- |
| 1 | Data Agent | Triángulos, primas, conteos, completitud, vigencia y comprobación visual | Checkpoint 1: datos |
| 2 | Development Agent | Factores edad-edad, selección de LDF y cola | — |
| 3 | Control automático de factores | Señales calculadas por el motor para revisar | — |
| 4 | Methods Agent | Chain-Ladder, BF / Expected Loss e IBNR por AY | Checkpoint 2: cada línea |
| 5 | Synthesis Agent | Agregación y comprobación de razonabilidad | Checkpoint 3: portfolio |
| 6 | Documentation Agent | Comentario, exhibits y auditoría de la evaluación aceptada | Checkpoint 4: firma final |

## Recorrido por los cuadernos

Empieza en **01**, con el Data Agent de la línea inicial. Su explorador está antes del Checkpoint 1; consultar otros segmentos no amplía por sí solo el alcance de esa aprobación.

Continúa en **03** para Development, control de factores, Methods y Checkpoint 2 de la línea inicial.

**04** amplía el recorrido a las cinco líneas independientes: primero revisión de datos y Checkpoint 1; después el mismo orden por línea, Checkpoint 2 de todas las líneas y, finalmente, Synthesis / razonabilidad / Checkpoint 3. Cambiar las hipótesis de una línea invalida su confirmación previa. Cambiar únicamente de línea en el selector conserva las confirmaciones.

**05** consume el paquete aceptado del Checkpoint 3, lo documenta y termina con el Checkpoint 4.

**02** es el explorador auxiliar de la fase de datos. **06** es un benchmark auxiliar para comparar reglas e hipótesis LLM durante el análisis y la revisión por línea. No son fases nuevas.

## Uso

Instala `requirements.txt`, abre Jupyter desde el repositorio y ejecuta las celdas en orden. En 03 el panel aparece al final de su configuración. En 04 se monta después de definir la revisión por línea. Las celdas se detienen si se intenta pasar a Development sin Checkpoint 1 o a Synthesis sin los Checkpoints 2; confirma y continúa desde la celda detenida.

Colab utiliza `main`, conserva los checkouts existentes y obtiene `GH_TOKEN` de sus secretos para clonar el repositorio privado. El token no se incrusta en la URL. No se borran datos, auditorías ni caché.

## Gráficos y controles

- Presentación común, indicadores con unidades y tablas con datos ausentes explícitos.
- Gráficos adaptables y exportables a SVG desde la cámara de Plotly.
- Observado/proyectado conserva trazos sólidos/discontinuos.
- Frecuencia y severidad usan escalas separadas. Las diferencias entre AY también reflejan distinta madurez.
- Hogar/Total es un rollup; se explora pero no se suma de nuevo al portfolio.
- Cambiar filtros no llama al LLM. Sus botones indican ejecución, progreso y caché/nueva llamada.
- Las tres cifras del benchmark son reglas, LLM reportado y LLM verificado. La verificación aritmética no valida las hipótesis actuariales.
- La barra de fases indica posición, no aprobación.

La presentación compartida vive en `src/notebook_ui.py`; los motores actuariales permanecen en `src/reserving.py` y `src/llm_full.py`.

Pruebas de presentación y orden: `python -m unittest discover -s tests -p 'test_notebook*.py'`.
Pruebas del motor: `python tests/test_reserving.py` y `python tests/test_llm_full.py`.
