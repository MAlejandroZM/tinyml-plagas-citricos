@echo off
rem Pagina web local para ver en vivo la clasificacion de la XIAO ESP32-S3
cd /d "%~dp0.."
python -I demo_web\servidor_demo.py %*
pause
