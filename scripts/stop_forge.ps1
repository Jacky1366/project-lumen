# 停止由 start_forge.ps1 啟動的 Forge（只找命令列含 launch.py 與 --data-dir L:\LumenData\experiments\ 的 Python 程序）
$ErrorActionPreference = 'Stop'
$procs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -and $_.CommandLine.Contains('launch.py') -and $_.CommandLine.Contains('L:\LumenData\experiments\') }
if (-not $procs) { Write-Output 'Forge 未執行'; exit 0 }
foreach ($p in $procs) {
    Write-Output "停止 Forge（PID $($p.ProcessId)）"
    Stop-Process -Id $p.ProcessId -Force
}
Start-Sleep 3
exit 0
