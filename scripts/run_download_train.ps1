# 訓練模型下載的獨立程序執行器（載入 .env 後執行 download_train_models.py）
# 用法：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_download_train.ps1' `
#     -RedirectStandardOutput L:\LumenData\logs\download_train.out.log -RedirectStandardError L:\LumenData\logs\download_train.err.log -WindowStyle Hidden
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
& C:\Lumen\envs\train\Scripts\python.exe -X utf8 scripts\download_train_models.py
exit $LASTEXITCODE
