@echo off
REM Lanza las apps originales de la versión 2.0 usando el entorno de este proyecto
cd /d "%~dp0"
echo.
echo   Havers Analysis - apps de la version 2.0
echo   1. Detection App   (deteccion de canales de Havers)
echo   2. Breaking App    (analisis de fragilidad)
echo   3. Distribution App (distribuciones para Grasshopper)
echo.
set /p op="Elige 1, 2 o 3: "
if "%op%"=="1" .venv\Scripts\python.exe "legacy_2.0\apps\1detection_app\improved_detection_app.py"
if "%op%"=="2" .venv\Scripts\python.exe "legacy_2.0\apps\2breaking_app\advanced-fragility-app.py"
if "%op%"=="3" .venv\Scripts\python.exe "legacy_2.0\apps\3distribution_app\distribution_app_complete.py"
