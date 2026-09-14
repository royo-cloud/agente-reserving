# Interfaz interactiva de reservas

## Por dónde empezar

| Cuaderno | Uso |
| --- | --- |
| 01 | Calidad de datos y confirmación humana mediante botón |
| 02 | Explorador de triángulos, curvas, datos exactos, frecuencia/severidad y compañía |
| 03 | Mesa de reservas para una línea, organizada en seis pestañas |
| 04 | Centro principal: decisiones por línea, indicadores y síntesis de portfolio |
| 05 | Informe con indicadores ejecutivos y gráficos exportables |
| 06 | Benchmark con tres cifras visibles: reglas, LLM reportado y LLM verificado |

Instala `requirements.txt`, abre Jupyter desde el repositorio y ejecuta las celdas en orden.
En 03 el panel se monta al final de las celdas de configuración. En 04 se monta en
«Panel unificado». GitHub muestra el código; para usar los controles abre Jupyter o Colab.
Colab clona la rama del rediseño si no hay checkout y conserva cualquier checkout existente.
Si este no contiene `src/notebook_ui.py`, se detiene con instrucciones; no borra auditorías ni caché.
Después de integrar la propuesta, cambia `REPO_BRANCH` a `main` en los arranques Colab.

## Diseño y lectura

- Azul profundo y turquesa, indicadores con significado y unidades, tablas con huecos explícitos.
- Gráficos adaptables al ancho disponible y exportación SVG desde la cámara de Plotly.
- Las curvas observadas/proyectadas conservan sus trazos sólidos/discontinuos.
- Frecuencia y severidad usan gráficos separados para evitar confundir escalas.
- Los colores divergentes indican diferencias; no califican automáticamente una reserva como buena o mala.
- El explorador conserva negativos incrementales y huecos. No divide por cero.
- Hogar/Total sigue disponible para explorar, identificado como rollup; no se añade al portfolio.
- Cambiar filtros no llama al LLM. En el benchmark, los botones muestran progreso y el origen caché/nueva llamada.
- El control aritmético del LLM no valida sus hipótesis actuariales.
- El explorador 02 sustituye la antigua proyección preliminar de media simple por una referencia explícita
  a los importes registrados; las selecciones de métodos se mantienen en 03 y 04.

## Alcance y comprobación

La presentación compartida vive en `src/notebook_ui.py`. No modifica `src/reserving.py`,
`src/llm_full.py` ni las fórmulas de los cuadernos de cálculo. Los checkpoints conservan
su revisión humana; 01 sustituye la edición manual del booleano por una confirmación interactiva.

Pruebas: `python -m unittest discover -s tests`.
Las nuevas pruebas comprueban sintaxis de celdas, datos ausentes, HTML escapado y cambios de filtros.
No requieren API keys. La ejecución completa de 03–06 conserva sus dependencias originales:
algunos pasos necesitan credenciales LLM y 05 necesita el paquete del checkpoint 3.

Pendiente de verificar en una sesión real de Jupyter/Colab: renderizado, clic de exclusión ATA,
cambio de segmento, recálculo, revisión de hipótesis y confirmación de checkpoints.
Las pruebas automatizadas no sustituyen esa revisión visual.
