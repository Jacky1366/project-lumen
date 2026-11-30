# #8 v1.0 的獨立程序執行器：訓練前資源檢查（不足等 10 分鐘重試 1 次）→ run_stage5.ps1（scale v10）
#   → run_bench.ps1（v10、full：生成 → 量測 → 匯入 → 計分板）→ 建 A、B、C 三場審核
# 用法（以 Start-Process 啟動）：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\run_v10_train_eval.ps1','-Run','20261129_v10full001' -WindowStyle Hidden
param([Parameter(Mandatory = $true)][string]$Run)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$rd = "L:\LumenData\characters\luna\runs\$Run"
$logs = "$rd\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
function Log($m) { $l = "[$(Get-Date -Format o)] $m"; Write-Output $l; Add-Content -Path "$logs\v10_train_eval.log" -Value $l -Encoding utf8 }

if (-not (Test-Path "$rd\eval\stage5.json")) {
    $pf = & $qc -X utf8 -c "import sys; sys.path.insert(0, 'scripts/lumen'); from common import load; _, p = load('luna'); f = p['training']['preflight']; print(f['min_free_vram_mib'], f['min_free_ram_mib'])"
    if ($LASTEXITCODE) { Log 'cannot read training.preflight'; exit 1 }
    $minV, $minR = ($pf -split ' ') | ForEach-Object { [int]$_ }
    $ok = $false
    for ($t = 1; $t -le 2; $t++) {
        $v = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
        $r = [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
        $ok = ($v -ge $minV) -and ($r -ge $minR)
        Log "訓練前檢查 $t/2：可用 VRAM $v MiB（需要 ≥ $minV）、可用 RAM $r MiB（需要 ≥ $minR）→ $(if ($ok) {'通過'} else {'不足'})"
        if ($ok) { break }
        if ($t -lt 2) { Start-Sleep 600 }
    }
    if (-not $ok) { Log 'VRAM／RAM 重試後仍不足；停止（不降低門檻、不關閉程式）'; exit 3 }
    Log '>> run_stage5.ps1 -Scale v10'
    $p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\run_stage5.ps1', '-Run', $Run, '-Scale', 'v10') `
        -RedirectStandardOutput "$logs\stage5_v10.out.log" -RedirectStandardError "$logs\stage5_v10.err.log" -WindowStyle Hidden -Wait -PassThru
    if ($p.ExitCode) { Log "訓練失敗（$($p.ExitCode)）；log：$logs\stage5_v10.out.log"; exit $p.ExitCode }
    Log '訓練完成'
} else { Log 'stage5.json 已存在：略過訓練' }

Log '>> run_bench.ps1 -Model v10 -Scale full'
$p = Start-Process powershell -ArgumentList @('-ExecutionPolicy', 'Bypass', '-File', 'C:\Lumen\app\scripts\run_bench.ps1', '-Model', 'v10', '-Scale', 'full', '-Logs', $logs) `
    -RedirectStandardOutput "$logs\bench_v10_full.out.log" -RedirectStandardError "$logs\bench_v10_full.err.log" -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode) { Log "bench 失敗（$($p.ExitCode)）；log：$logs\bench_v10_full.out.log"; exit $p.ExitCode }
Log 'bench 完成'

foreach ($s in 'A', 'B', 'C') {
    $out = & $qc -X utf8 scripts\lumen\bench.py build-review --session $s --model v10 --base v02 --scale full 2>&1
    $rc = $LASTEXITCODE
    $out | ForEach-Object { Log "$_" }
    if ($rc) { Log "建 $s 場失敗（$rc）"; exit $rc }
}
Log '全部完成'
exit 0
