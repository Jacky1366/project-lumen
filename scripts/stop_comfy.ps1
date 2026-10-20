# 關閉 ComfyUI（由 start_comfy.ps1 啟動者），並確認顯存已釋放
param(
    [int]$Port = 8188
)

$Python = 'C:\Lumen\envs\comfy\Scripts\python.exe'

function Get-VramUsed {
    [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
}

function Test-ComfyUp {
    try { Invoke-RestMethod "http://127.0.0.1:$Port/system_stats" -TimeoutSec 2 | Out-Null; $true } catch { $false }
}

$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*main.py*' -and $_.CommandLine -like "*--port $Port*" }

if (-not $procs) {
    Write-Host "ComfyUI（port $Port）沒有在執行。"
} else {
    $before = Get-VramUsed
    Write-Host "關閉前已用 VRAM：$before MiB"
    foreach ($p in $procs) {
        Write-Host "結束程序 $($p.ProcessId)"
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }

    for ($i = 0; $i -lt 15 -and (Test-ComfyUp); $i++) { Start-Sleep 1 }
    if (Test-ComfyUp) { Write-Host "[警告] ComfyUI 仍在回應，請手動檢查。" -ForegroundColor Yellow }
    else { Write-Host "ComfyUI 已關閉。" }

    Start-Sleep 2
    $after = Get-VramUsed
    Write-Host ("關閉後已用 VRAM：{0} MiB（釋放 {1} MiB）" -f $after, ($before - $after))
}

Write-Host ''
& $Python "$PSScriptRoot\check_vram.py"
