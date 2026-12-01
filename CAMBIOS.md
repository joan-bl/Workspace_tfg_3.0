# Registro de cambios — Workspace TFG 3.0

Este documento recoge **qué cambia en la 3.0 respecto a las versiones anteriores y por qué**.
Las versiones anteriores no se modifican en ningún caso:

- `../Workspace_tfg/` — versión entregada y evaluada del TFG (original).
- `../Workspace_tfg_2.0/` — revisión posterior a la entrega (punto de partida de la 3.0).

---

## Fase 0 — Puesta en marcha en el PC nuevo (30/11/2026)

### Entorno
- Sin Anaconda: entorno virtual de Python 3.12 en `.venv/` (≈5 GB, borrable sin dejar rastro).
- PyTorch 2.11 con CUDA 12.8 → la detección corre en la GPU (RTX 3080).
- Librerías fijadas en `requirements.txt`.
- Reinstalación: `py -3.12 -m venv .venv` y después
  `.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
  y `.venv\Scripts\pip install -r requirements.txt`.

### Copia del código 2.0 en `legacy_2.0/`
Copia de las tres apps de la 2.0 con **un único tipo de cambio**: rutas.

| Archivo | Cambio | Motivo |
|---|---|---|
| `1detection_app/improved_detection_app.py` | Rutas fijas `C:\Users\joanb\OneDrive\...` → rutas relativas al proyecto. El modelo se busca en `models/weights.pt`. Se crea la carpeta de log si no existe. | El portátil antiguo ya no existe. |
| `3distribution_app/distribution_app_complete.py` | Ruta base fija → ruta relativa al propio archivo. | Ídem. |
| `2breaking_app/advanced-fragility-app.py` | Ninguno (ya usaba rutas relativas). | — |

Las líneas cambiadas están marcadas con el comentario `# [3.0]`.

### Verificación
- Las tres apps arrancan sin errores.
- Detection App sobre `AH6 Mosaic.jpg`: 150 segmentos, **1.954 canales detectados en ~113 s** con GPU.

### Hallazgos que motivan las siguientes fases
1. **Modelo verificado.** `models/weights.pt` es un YOLO11s entrenado en Roboflow (19/05/2025, 300 épocas
   programadas). Métricas guardadas en el propio archivo: mAP50 = 0,815, precisión = 0,762,
   recall = 0,791, mAP50-95 = 0,636. Las cifras de detección de la memoria son correctas.
2. **Escala física encontrada.** `AH1 Mosaic.tif` (exportado con ImageJ 1.53t) lleva la calibración
   `unit=micron`, resolución 0,660008 px/µm → **1,515 µm por píxel**. El corte mide ≈22,6 mm de ancho,
   coherente con una diáfisis femoral. Las otras TIF no llevan calibración: se asumirá la misma
   escala si proceden del mismo equipo, y se ajustará si la imagen fue redimensionada.
3. **Detecciones fuera del hueso.** Hay detecciones en el fondo y en la cavidad medular que se cuentan
   como canales. Se pueden filtrar con una máscara del tejido cortical (procesamiento de imagen clásico,
   sin reentrenar).
4. **Cortes entre segmentos.** La imagen se divide en 15×10 trozos sin solape. Los canales que caen en
   un borde pueden perderse o contarse dos veces. Además, los píxeles sobrantes de la división entera
   no se analizan. Se arregla con segmentos solapados y fusión de detecciones (sin reentrenar).
5. **Unidades de la Distribution App.** Las densidades por defecto (25–60 osteonas/**cm²**) quedan unas
   100 veces por debajo de los valores de la literatura que cita la propia memoria (≈10–15 osteonas/**mm²**).
   Con la escala real, la densidad medida en las muestras servirá para corregirlo.
6. **Índice de fragilidad de la Breaking App.** Es una fórmula heurística, sin base experimental.
   Se sustituirá por métricas histomorfométricas estándar (porosidad cortical, densidad de osteonas,
   diámetro de canal) y por un análisis mecánico basado en relaciones publicadas entre porosidad y rigidez.

---

## Fase 1 — Motor de análisis nuevo `havers/` (01/12/2026)

Código nuevo, independiente de `legacy_2.0/`. Ejecutar: `.venv\Scripts\python.exe -m havers.pipeline [AH1 ...]`
y `.venv\Scripts\python.exe -m havers.figures`. Resultados en `outputs/<muestra>/` y `outputs/figures/`.

### Datos
- `data/mosaics/AH1..AH7.jpg` a **resolución nativa**. En la 2.0, AH2, AH5 y AH7 estaban reducidos (a 179 Mpx),
  lo que cambiaba la escala. AH2, AH5 y AH7 se han regenerado desde su TIF original (JPEG calidad 95).
- AH6 solo existe como JPG (17356×13363 px, sin TIF ni calibración). Tiene canales sistemáticamente
  mayores (Ca.Dm mediana 81 µm frente a 52–65 µm en el resto). **Su escala no está confirmada**: puede
  que se fotografiara con otro aumento.

### Cambios respecto a la 2.0

| Aspecto | 2.0 | 3.0 | Motivo |
|---|---|---|---|
| Troceado | 15×10 trozos sin solape; píxeles sobrantes sin analizar | Trozos de 1200 px con 256 px de solape; las cajas cortadas en bordes interiores se descartan; NMS global | Canales en bordes perdidos o duplicados |
| Escala del trozo | Variable según la imagen | Fija (1,875 px nativos por px de entrada, en el rango del entrenamiento) | Consistencia con el entrenamiento |
| Tiempo por muestra | ~113 s (solo detección) | ~5 s detección; ~45 s el análisis completo | GPU por lotes |
| Zona analizada | Toda la imagen (incluye fondo y médula) | Solo hueso cortical (máscara automática) | Se contaban falsos positivos fuera del hueso (67–273 por muestra) |
| Tamaño del canal | Elipse inscrita en la caja, en px² | Contorno real con SAM 2.1 (modelo general preentrenado, sin reentrenar) + control de calidad; si falla, elipse. En µm² | Medida física real |
| Unidades | Píxeles | µm, mm² (1,515 µm/px, calibración ImageJ de AH1) | — |
| Fragilidad | Fórmula heurística `Área×log(N)×…` | Teoría de vigas con rigidez ponderada por porosidad (Schaffler & Burr 1988) | Base física publicada |

### Máscara de tejido (`havers/tissue.py`)
Procesamiento clásico a escala 1/8:
1. Tejido = saturación de color (Otsu). El brillo no funcionaba: dejaba fuera zonas claras de hueso.
2. Restringido a zonas con ≥2 canales/mm². Los canales de Havers solo existen en la corteza, y así se
   excluyen el fondo y el relleno de sedimento de la médula aunque tengan color de hueso.
3. Limpieza morfológica; el agujero interior mayor es la cavidad medular.
4. Recorte del borde periosteal: se quitan los huecos con color de fondo conectados al exterior.
Resultado verificado visualmente en las 7 muestras. Límite conocido: en AH2 una banda gris junto a
la médula queda como médula y podría ser hueso. Para esto se prevé corrección manual en la app.

### Medidas (`havers/morphometry.py`)
Nomenclatura ASBMR (Dempster et al. 2013): Tt.Ar, Ct.Ar, Ma.Ar, N.Ca/Ct.Ar, Ca.Dm, Ca.Ar/Ct.Ar,
gradiente por tercios radiales (endóstico/medio/periosteal), 8 sectores angulares, índice de Clark-Evans.

Resultados (umbral de confianza 0,40):

| Muestra | Ct.Ar mm² | Ct/Tt % | Canales | Canales/mm² | Ca.Dm mediana µm | Porosidad canales % | Clark-Evans R |
|---|---|---|---|---|---|---|---|
| AH1 | 198 | 69 | 1.792 | 9,0 | 65 | 4,6 | 1,13 |
| AH2 | 186 | 61 | 2.658 | 14,3 | 54 | 5,1 | 1,25 |
| AH3 | 131 | 72 | 968 | 7,4 | 52 | 1,9 | 1,19 |
| AH4 | 164 | 77 | 1.537 | 9,3 | 53 | 2,8 | 1,21 |
| AH5 | 246 | 82 | 3.735 | 15,2 | 53 | 4,7 | 1,33 |
| AH6* | 192 | 59 | 1.681 | 8,6 | 81 | 7,8 | 1,27 |
| AH7 | 213 | 83 | 3.099 | 14,6 | 55 | 6,2 | 1,24 |

\*escala sin confirmar. Clark-Evans R > 1 en todas: los canales están **más regularmente espaciados que
al azar**, coherente con la inhibición espacial entre osteonas.

Advertencias de interpretación:
- La densidad de canales ≈ densidad de osteonas intactas. **No es la OPD forense**, que suma fragmentos.
- La porosidad de canales es una **cota inferior**: no incluye Volkmann, lagunas ni cavidades de
  reabsorción grandes. Por eso la zona endóstica sale poco porosa, al revés que en la literatura.
- `macroporosity_color_pct_EXPERIMENTAL` (huecos por color): fiable en AH2, AH3 y AH7; inflada por
  manchas de tinción en AH1, AH4 y AH6. Solo informativa.

### Mecánica (`havers/mechanics.py`), sustituye a la Breaking App
- Momentos de inercia (Ixx, Iyy, Imax, Imin, J) geométricos y ponderados por rigidez local.
- Rigidez local relativa E/E0 = (1−P)^10.92 (Schaffler & Burr 1988, J Biomech 21:13-16; el exponente se
  ha verificado solo en una fuente secundaria). Se usa de forma relativa, sin valores absolutos.
- Mapa de deformación por flexión en la peor dirección (criterio de deformación). El punto crítico se
  marca con una estrella en las figuras.
- Contexto: según McCalden et al. (1993, J Bone Joint Surg Am 75:1193-1205), la porosidad explica el 76 %
  de la pérdida de resistencia a tracción del fémur con la edad.

### Decisión: NO se incluye estimación de edad
Se revisó Minella et al. 2025 (Forensic Sci 5(4):50), que intentó estimar la edad con cortes femorales
completos y **no logró un modelo predictivo fiable**. Además, los métodos forenses (Kerley, Ericksen)
usan osteonas intactas + fragmentos en campos concretos, y el modelo YOLO solo detecta canales.
Implementarlo exigiría inventar o forzar coeficientes. Se deja documentado como no viable con estos datos.

---

## Fase 2 — App web local (01/12/2026)

Sustituye a las tres ventanas Tkinter de la 2.0 por **una sola aplicación web local** (`app/`).
Arranque: doble clic en `iniciar_app.bat` → http://127.0.0.1:8765

| Pestaña / función | Qué hace | Sustituye a |
|---|---|---|
| Visor | Mosaico completo con zoom tipo Google Maps (OpenSeadragon, pirámide Deep Zoom). Capas: densidad, porosidad, rigidez, deformación por flexión, bordes de corteza y médula, huecos (experimental), contornos de cada canal coloreados por zona, diámetro o confianza. Clic en un canal → ficha con sus medidas. Barra de escala y coordenadas en mm. | Detection App (mapas PNG estáticos) |
| Resumen | Medidas principales + histograma de diámetros | Detection App (Excel) |
| Zonas | Gradiente radial (endóstica/media/periosteal) y rosa de 8 sectores enlazada con el visor | Breaking App (cuadrícula 6×6) |
| Mecánica | Momentos de inercia, J, módulo resistente, pérdida de rigidez por porosidad, eje neutro crítico y punto de máxima deformación en el visor | Breaking App (fórmula de fragilidad) |
| Comparar | Las 7 muestras: barras por medida, densidad frente a diámetro, tabla ordenable | — (nuevo) |
| Generador | Distribuciones de canales para Grasshopper calibradas con lo medido (densidad por zona, Clark-Evans R, diámetros reales) y **validadas** frente a la muestra real (KS del vecino más próximo). Escenarios «densidad ×» y «diámetro ×» con su efecto en la rigidez. Exporta CSV/JSON compatibles con el flujo de Grasshopper de la 2.0 (`section_name, x_mm, y_mm, z_mm, angle_degrees, radial_mm, canal_diam_um, zone`), además del CSV de los canales reales. | Distribution App (parámetros inventados) |
| Método | Explicación, limitaciones y referencias | — |
| Corregir corteza a mano | Pincel para añadir o quitar corteza; recalcula todas las medidas en ~10 s | — (nuevo) |
| Analizar muestra | Sube un mosaico nuevo (lee la escala de los TIF de ImageJ) y lo procesa completo (~20–60 s + pirámide) | Detection App |

Validación del generador con AH2 (semilla 1): densidad 14,29 frente a 14,25 /mm²; R 1,250 frente a 1,250;
diámetro mediano 54,2 frente a 54,2 µm; porosidad 5,05 frente a 5,10 %; KS del vecino más próximo 0,106.

Ajuste de la máscara en esta fase: apertura morfológica de 80 µm en el borde (quita flecos de fondo).
Las cifras de la Fase 1 cambian ligeramente: por ejemplo, AH2 Ct.Ar 186 → 179 mm².

Diseño: tema oscuro (habitual en microscopía). Colores de datos de la paleta validada para daltonismo;
una rampa de un solo tono por mapa (densidad azul, porosidad magenta, rigidez violeta, deformación roja).

La misma interfaz funciona **sin servidor** (modo demo): pensada para la demo del portfolio.

---

## Fase 3 — Identidad visual y demo para el portfolio (01/12/2026)

### Diseño
- Tipografías del portfolio (sistema «Plano»): **Archivo** para el texto e **IBM Plex Mono** para datos y
  etiquetas. Archivos copiados de los paquetes de la web (licencia OFL) a `app/static/fonts/`.
- Acento del proyecto Havers en el portfolio (`#e2412b`) en los controles. Neutros cálidos a juego con
  el papel del portfolio. Los colores de los datos siguen siendo los de la paleta validada.
- Versión móvil: barra superior en dos líneas, panel de capas plegable, sin minimapa ni lectura de
  coordenadas, y ficha de canal abajo.

### Demo estática (`demo/`, generada con `python -m havers.demo`)
- La misma interfaz en modo demo: sin servidor, sin analizar muestras nuevas y sin corrección manual.
  Con tarjeta de bienvenida y enlace a la página del proyecto en el portfolio.
- Muestras en el visor: **AH2, AH5 y AH7**. Teselas a media resolución (≈3 µm/px); medidas, contornos y
  mapas a resolución completa. La pestaña Comparar incluye las 7 muestras.
- Tamaño: 44,6 MB en 907 archivos (~14–16 MB por muestra).
- Probar en local: `.venv\Scripts\python.exe -m http.server 8766 --directory demo` → http://127.0.0.1:8766

---

## Fase 4 — Publicación (01/12/2026)

- Repositorio público **github.com/joan-bl/Workspace_tfg_3.0** con el código, la app y la documentación.
  No incluye los mosaicos, los resultados ni los pesos de los modelos. El repositorio 2.0 queda **archivado**
  (solo lectura, sigue visible).
- Demo publicada en **https://joanblanchjimenez.com/demos/havers/** (copia de `demo/` en `public/demos/havers/` de la web).
- Portfolio:
  - Primera pieza de «Varios», una casilla grande que abre la demo. Con ella aparece la fila «Varios»
    de la portada, que ya estaba diseñada.
  - Botón «Ver demo interactiva» en la página de Havers Analysis.
  - Dos campos opcionales nuevos en las plantillas: `enlace` (piezas) y `demo` (proyectos).
