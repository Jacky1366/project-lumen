# 備份與雲端工具的獨立環境（Jacky 2026-11-22，issue #1：新工具一律用獨立 venv）：C:\Lumen\envs\ops
# - 基底：現有的 Python 3.12.10（同 comfy／qc／train），不安裝其他 Python 版本；qc、train、comfy 不動
# - 套件：b2sdk（Backblaze B2）、pyyaml（讀 configs\backup.yaml）；版本固定為 2026-11-22 建立時的結果
#   （完整 pip freeze 見 docs\env\ops.txt）
# - PIP_CACHE_DIR 依 .env（L:\LumenData\cache\）；TMP／TEMP = C:\Lumen\tmp
# 2026-11-22 已由 Claude Code 以相同指令建立；本腳本供重建用（環境已存在就停止，不覆蓋）。
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$env:PIP_CERT = $env:SSL_CERT_FILE
$py = 'C:\Users\s9701\AppData\Local\Programs\Python\Python312\python.exe'
$envDir = 'C:\Lumen\envs\ops'
if (Test-Path $envDir) { throw "$envDir 已存在，停止（不覆蓋）" }
& $py -m venv $envDir
if ($LASTEXITCODE) { throw 'venv 建立失敗' }
$p = "$envDir\Scripts\python.exe"
& $p -m pip install --upgrade pip -q
& $p -m pip install b2sdk==2.13.5 PyYAML==6.0.4 -q
if ($LASTEXITCODE) { throw '套件安裝失敗' }
& $p -m pip freeze
