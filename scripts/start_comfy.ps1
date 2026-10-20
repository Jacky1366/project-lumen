# 啟動 ComfyUI（之後一律用本腳本啟動）
# 圖片輸出／輸入／暫存都在 L:\LumenData\comfy，模型路徑見 configs\comfy\extra_model_paths.yaml
param(
    [int]$Port = 8188,
    [switch]$OpenBrowser,  # 等 ComfyUI 就緒後開啟瀏覽器
    [switch]$SmartMemory   # 不加 --disable-smart-memory（讓權重留在系統 RAM；預設仍停用 smart memory）
)

$ErrorActionPreference = 'Stop'

$ComfyDir   = 'C:\Lumen\ComfyUI'
$Python     = 'C:\Lumen\envs\comfy\Scripts\python.exe'
$ModelPaths = Join-Path $PSScriptRoot '..\configs\comfy\extra_model_paths.yaml' | Resolve-Path
$DataRoot   = 'L:\LumenData\comfy'

if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
foreach ($d in 'output', 'input', 'temp') {
    New-Item -ItemType Directory -Force (Join-Path $DataRoot $d) | Out-Null
}

. "$PSScriptRoot\load_env.ps1"

if ($OpenBrowser) {
    # 背景等待 API 回應後開啟瀏覽器（最多 5 分鐘）
    $null = Start-Job -ArgumentList $Port -ScriptBlock {
        param($Port)
        $url = "http://127.0.0.1:$Port"
        for ($i = 0; $i -lt 300; $i++) {
            try { Invoke-RestMethod "$url/system_stats" -TimeoutSec 2 | Out-Null; Start-Process $url; return } catch { Start-Sleep 1 }
        }
    }
}

$MemoryArgs = @()
if (-not $SmartMemory) { $MemoryArgs += '--disable-smart-memory' }

Set-Location $ComfyDir
& $Python main.py `
    --listen 127.0.0.1 --port $Port `
    --output-directory "$DataRoot\output" `
    --input-directory  "$DataRoot\input" `
    --temp-directory   "$DataRoot\temp" `
    --extra-model-paths-config "$ModelPaths" `
    @MemoryArgs
