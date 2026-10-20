@echo off
rem Start ComfyUI and open the browser when ready (logic in scripts\start_comfy.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\scripts\start_comfy.ps1" -OpenBrowser
pause
