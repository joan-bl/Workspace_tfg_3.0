@echo off
REM Havers Analysis 3.0 - abre la app web local en el navegador
cd /d "%~dp0"
echo Iniciando Havers Analysis 3.0 en http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
