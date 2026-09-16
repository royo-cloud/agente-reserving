# Data Agent: carta de revisión y diagnósticos LCP

Referencia: Oli Grossman, Ed Harrison y Charlie Stone, **Faster close reserving: Using numerical diagnostics to make faster and smarter decisions on roll-forward**, agosto de 2026. Fórmulas: secciones 4.2–4.7, páginas 7–13; estructura de la carta: figura 19, página 36.

## Lugar en el workflow

Disponible en **01** para Autos / RC Personales y en **04** para las cinco líneas independientes, siempre en **Data Agent, antes del Checkpoint 1**. Development, Methods, Synthesis y Documentation mantienen su orden. Los diagnósticos de razonabilidad complementan los controles de calidad: una diferencia de experiencia no demuestra un error del dato.

Se utiliza el **ultimate registrado por la compañía disponible en el snapshot**, no un ultimate nuevo calculado por Development. Debe confirmarse la vigencia de ese snapshot, especialmente si se cambia la fecha de valoración: la base actual no proporciona un historial de vintages del ultimate. Se filtran observaciones posteriores a la valoración, pero ese filtro no reconstruye retrospectivamente ultimates anteriores.

## Métricas

| Evidencia | Cálculo | Referencia |
| --- | --- | --- |
| incurred_alignment | A(C incurrido / U registrado) | §§4.2–4.3 |
| paid_alignment | A(C pagado / U registrado) | §§4.2–4.3 |
| incurred_gradient | A(log(C incurrido[j] / C incurrido[j−1])) | §4.7 |
| paid_gradient | A(log(C pagado[j] / C pagado[j−1])) | §4.7 |
| premium_growth | Factor P[t]/P[t−5] y variación acumulada P[t]/P[t−5]−1 | Prima a cinco años: §5.3; convención de extremos explícita de esta implementación |

Para cada cohorte i se toma su último desarrollo observado j*. Los pares son las otras cohortes con datos en esa misma columna. Se calcula su media y desviación típica **muestral** (ddof=1), excluyendo la propia cohorte. Solo son elegibles cohortes con al menos dos pares y dispersión estrictamente positiva:

`z_i = (M[i,j*] − media_pares) / desviación_pares`

`A(M) = clip(sum(n_pares_i × clip(z_i, −5, +5)) / número_cohortes_elegibles, −10, +10)`

El denominador es el número de cohortes elegibles, **no** la suma de ponderaciones. La tabla conserva z, z limitado, número de pares, media, desviación, contribución previa al límite global y motivo de exclusión. No se reemplaza un gradiente inválido del último periodo por otro más antiguo. Los logaritmos exigen ambos acumulados positivos y periodos consecutivos.

Sin pares suficientes o dispersión, el score es **no calculable**. Un ultimate ausente/no positivo impide el ratio, pero no los gradientes, que no dependen del ultimate. Los duplicados se señalan sin sumarlos. Las primas deben existir en los dos años exactos; no se toma «la quinta fila anterior», no se calcula CAGR y no se imputa crecimiento neutro si faltan datos (a diferencia de la imputación empleada en la muestra del paper).

Como apoyo se muestran frecuencia por mil exposiciones, severidad media, LR incurrido y tasa de cierre de la última diagonal. Estas series no están ajustadas por diferencias de madurez.

## Carta, preguntas y pruebas

La pantalla contiene los cuatro scores, crecimiento de primas, tres diagnósticos destacados por magnitud del score, discusión y preguntas. Cada pregunta referencia una evidencia por ID e incorpora el gráfico y la tabla exacta. Para cada pregunta se pueden registrar **estado, responsable y respuesta**. La evidencia de calidad combina sus incidencias con un mapa de disponibilidad; las celdas futuras tampoco tienen observación y no se interpretan por sí solas como errores.

Las curvas grises representan cohortes y los diamantes resaltan el último dato observado de cada AY. Así se ve la comparación que evalúa A(M). La columna de acciones contiene comprobaciones propuestas, sin cambiar automáticamente hipótesis ni métodos.

La estructura está inspirada en la figura 19. **No se reproduce su probabilidad del 88%, ni se calculan SHAP o una probabilidad local de deterioro.** Eso necesitaría aplicar y validar un modelo predictivo y su calibración. El gradiente pagado tiene evidencia predictiva más débil en el estudio. No se importan al portfolio como resultados propios los porcentajes de éxito observados en Schedule P.

## Papel del LLM y coste

El LLM redacta una síntesis, preguntas, hipótesis a contrastar y siguientes comprobaciones. Python calcula y adjunta las cifras. El prompt distingue errores del dato, señales de razonabilidad y posibles explicaciones (mezcla, inflación, gestión, case reserves, grandes siniestros).

- Botón **Generar carta con LLM**; ninguna llamada al abrir el panel, cambiar segmento, ver gráficos o responder.
- La clave se toma de `OPENAI_API_KEY` o del campo oculto «Clave OpenAI». No se usa entrada de consola dentro del botón. El campo se vacía al terminar el intento y su valor no se escribe en la caché ni en las exportaciones.
- Una llamada por línea sin caché; salida JSON limitada a 1.600 tokens. Se envían valores y hasta tres cohortes relevantes por score, sin imágenes ni triángulos completos.
- Caché por hash del snapshot/valoración, versión de diagnóstico, modelo y hash del prompt. Los registros de uso devueltos por el proveedor se conservan en el JSON.
- IDs de evidencia validados, entre tres y cinco preguntas, sin duplicados. La salida narrativa no puede contener dígitos ni porcentajes: las cifras visibles las inserta Python.
- Datos e incidencias se tratan como datos, nunca como instrucciones. Los textos se escapan al renderizar HTML.
- La validación de estructura no demuestra que el razonamiento del LLM sea correcto: la carta permanece como **borrador para el actuario**.
- Ante error de conexión, JSON inválido o referencias no admitidas, se conserva el borrador anterior sin reintento automático. El primer borrador es una plantilla Python identificada como tal.

## Guardado y trazabilidad

**Guardar carta y respuestas** crea HTML autónomo (con gráficos Plotly) y JSON en `data/data_reviews/`, con un nombre por snapshot y fecha. Se incluyen preguntas, respuestas, métricas, tablas de evidencia, modelo/prompt cuando corresponda y hash de datos. La caché está en `data/data_review_cache.json`. Ambos destinos están excluidos de Git por defecto.

Las respuestas se conservan por línea durante la sesión. Guardar una revisión no confirma el Checkpoint 1, no envía correos y no sube datos del usuario a GitHub. Los archivos guardados sirven para consultar o archivar; no hay importador automático de respuestas de sesiones anteriores.

## Pruebas

`python -m unittest discover -s tests -p 'test_data_review.py'`

Incluye un caso de cálculo manual, límites, gradientes, extremos exactos de primas, corte temporal, duplicados, referencias inválidas, caché, ausencia de llamadas al explorar, persistencia de respuestas al cambiar de línea y exportación HTML/JSON. No realiza llamadas reales a proveedores LLM.

## Presentación en cuadernos

Las tarjetas, avisos y cabeceras incluyen estilos en el propio HTML para que funcionen en salidas aisladas, como las de Colab. Los controles usan dimensiones y ajuste de filas de ipywidgets; no dependen de CSS emitido por una celda anterior.
