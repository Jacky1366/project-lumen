# 以 API 模式（--api --nowebui，不開網頁介面）啟動舊工具 Forge（m5_pony；configs\m5_pony\experiment.yaml）
# - 不修改 C:\Stable Diffusion 的任何檔案：不經 webui-user.bat，參數只在命令列；
#   --data-dir 指到本 run 的 forge_data\（config.json、params.txt、快取寫在 L:），模型目錄直接指向原位置（只讀）
# - 不下載：--skip-prepare-environment、--skip-install、--skip-version-check、--no-download-sd-model、HF 離線
# - 不寫 .pyc（PYTHONDONTWRITEBYTECODE、-B）；只載入內建擴充（--disable-extra-extensions）
# 環境變數同 environment.bat（只在本程序內設定）。本腳本在前景執行 Forge，請以 Start-Process 啟動並導向 log。
# 用法：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\start_forge.ps1','-DataDir','L:\...\forge_data' -RedirectStandardOutput ... -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$DataDir,
    [int]$Port = 7861
)
$ErrorActionPreference = 'Stop'
if (-not $DataDir.ToUpper().StartsWith('L:')) { throw "DataDir 必須在 L:：$DataDir" }
$root = 'C:\Stable Diffusion\Forge\webui_forge_cu121_torch231'
$sys = "$root\system"
$webui = "$root\webui"
$env:PATH = "$sys\git\bin;$sys\python;$sys\python\Scripts;$env:PATH"
$env:PY_LIBS = "$sys\python\Scripts\Lib;$sys\python\Scripts\Lib\site-packages"
$env:PY_PIP = "$sys\python\Scripts"
$env:SKIP_VENV = '1'
$env:PIP_INSTALLER_LOCATION = "$sys\python\get-pip.py"
$env:TRANSFORMERS_CACHE = "$sys\transformers-cache"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
Set-Location -LiteralPath $webui
& "$sys\python\python.exe" -B launch.py --api --nowebui --port $Port --data-dir $DataDir `
    --ckpt-dir "$webui\models\Stable-diffusion" --lora-dir "$webui\models\Lora" --embeddings-dir "$webui\embeddings" `
    --skip-prepare-environment --skip-install --skip-version-check --no-download-sd-model --disable-extra-extensions
exit $LASTEXITCODE
