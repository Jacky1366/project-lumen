@echo off
rem Stop ComfyUI and confirm VRAM is released (logic in scripts\stop_comfy.ps1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0..\scripts\stop_comfy.ps1"
pause
