@echo off
rem Pagina web de la demostracion, tambien desde el celular (misma red Wi-Fi)
cd /d "%~dp0.."
python -I demo_web\servidor_demo.py --red %*
pause
