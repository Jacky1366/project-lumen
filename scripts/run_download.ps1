# 模型下載（scripts\lumen\download_models.py）的獨立程序執行器
# 以 Start-Process 另開隱藏的獨立程序；log 寫到 L:\LumenData\logs\download_<設定名>_<時間>.out.log／.err.log
# 監看（以程序是否結束為準）：.launch.json（PID、log 路徑）、.exit.json（成功或失敗、退出碼、最後 20 行 log）
#   C:\Lumen\envs\qc\Scripts\python.exe -X utf8 scripts\lumen\watch_job.py --launch <launch.json>
# 用法：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\run_download.ps1 -Config configs\m5_angle\downloads.yaml [-Only vae]
param(
    [Parameter(Mandatory = $true)][string]$Config,
    [string[]]$Only,
    [string]$LogBase,   # 內部使用
    [switch]$Inner      # 內部使用：已在獨立程序中
)
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
$qc = 'C:\Lumen\envs\qc\Scripts\python.exe'
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'

function Write-JsonFile($path, $obj) {
    [IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Depth 4), (New-Object Text.UTF8Encoding $false))
}

function Get-Tail($path, $n) {
    if (-not (Test-Path $path)) { return @() }
    $fs = [IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try { $lines = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd() -split "`r?`n" } finally { $fs.Close() }
    return @($lines | Where-Object { $_ -ne '' } | Select-Object -Last $n)
}

if (-not $Inner) {
    if (-not (Test-Path 'L:\LumenData')) { throw 'L:\LumenData 不存在，請確認 USB 已接上且代號為 L:' }
    $name = Split-Path (Split-Path $Config -Parent) -Leaf
    $out = "L:\LumenData\logs\download_$($name)_$(Get-Date -Format yyyyMMdd_HHmmss)"
    $argList = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath, '-Config', $Config, '-LogBase', $out, '-Inner')
    if ($Only) { $argList += @('-Only', ($Only -join ',')) }
    $p = Start-Process powershell -ArgumentList $argList -RedirectStandardOutput "$out.out.log" -RedirectStandardError "$out.err.log" `
        -WindowStyle Hidden -PassThru
    Write-JsonFile "$out.launch.json" ([ordered]@{ job = "download $name"; pid = $p.Id; started_at = (Get-Date -Format o);
        out_log = "$out.out.log"; err_log = "$out.err.log"; exit_file = "$out.exit.json" })
    Write-Output "已啟動下載 $name（PID $($p.Id)）；監看：$qc -X utf8 scripts\lumen\watch_job.py --launch $out.launch.json"
    exit 0
}

$rc = $null; $errText = $null
try {
    . "$PSScriptRoot\load_env.ps1"
    $pyArgs = @('-X', 'utf8', 'scripts\lumen\download_models.py', '--config', $Config)
    if ($Only) { $pyArgs += @('--only') + ($Only -join ',').Split(',') }
    & $qc @pyArgs
    $rc = $LASTEXITCODE
} catch {
    $errText = "$_"
    if ($null -eq $rc) { $rc = 99 }
} finally {
    Write-JsonFile "$LogBase.exit.json" ([ordered]@{ status = $(if ($rc -eq 0) { 'success' } else { 'failed' }); exit_code = $rc;
        finished_at = (Get-Date -Format o); error = $errText;
        out_tail = (Get-Tail "$LogBase.out.log" 20); err_tail = (Get-Tail "$LogBase.err.log" 20) })
}
exit $rc
