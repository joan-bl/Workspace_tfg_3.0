# Havers Analysis 3.0

Análisis histomorfométrico de secciones transversales de fémur humano a partir de mosaicos de microscopía.
Evolución del TFG de Joan Blanch Jiménez (ELISAVA, 2025).

**Demo interactiva:** https://joanblanchjimenez.com/demos/havers/ Las versiones anteriores están en `../Workspace_tfg`
(entregada) y `../Workspace_tfg_2.0`, sin modificar. Qué cambia y por qué: [CAMBIOS.md](CAMBIOS.md).

## Usar la app
Doble clic en **`iniciar_app.bat`**. Se abre http://127.0.0.1:8765 en el navegador.
Para cerrarla, cierra la ventana negra de la consola.

## Requisitos (ya instalados en este PC)
- Python 3.12 y el entorno `.venv` (~5 GB; se puede borrar y reinstalar):
  ```
  py -3.12 -m venv .venv
  .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  .venv\Scripts\pip install -r requirements.txt fastapi uvicorn python-multipart
  ```
- Modelos en `models/` (no incluidos en el repositorio): `weights.pt` (YOLO11s entrenado en Roboflow para el TFG)
  y `sam2.1_b.pt` (SAM 2.1, se descarga solo la primera vez).
- Mosaicos de entrada en `data/mosaics/` (no incluidos: son imágenes de 100–600 MB).

## Línea de comandos
```
.venv\Scripts\python.exe -m havers.pipeline AH1 AH2   # análisis completo (sin nombres: todas)
.venv\Scripts\python.exe -m havers.figures            # figuras resumen en outputs/figures/
.venv\Scripts\python.exe -m havers.webexport          # prepara los datos del visor
```

## Estructura
- `havers/`: motor de análisis (detección, tejido, contornos SAM, medidas, mecánica)
- `app/`: servidor (FastAPI) e interfaz web
- `data/mosaics/`: mosaicos a resolución nativa
- `outputs/`: resultados por muestra
- `legacy_2.0/`: las apps de la 2.0, solo con las rutas adaptadas (`iniciar_apps_2.0.bat`)

## Créditos
Detección: YOLO11 (Ultralytics). Contornos: SAM 2.1 (Meta). Visor: OpenSeadragon (BSD-3).
Fuentes: Archivo e IBM Plex Mono (SIL Open Font License, en `app/static/fonts/`).
Versión 3.0 desarrollada con Claude (Anthropic) a partir de la versión 2.0.
