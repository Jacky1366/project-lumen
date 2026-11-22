# 註冊 Windows 工作排程器的每日備份（issue #1；docs/architecture.md 第 4、9 節）
# 會改系統設定，所以由 Jacky 自己執行（Claude Code 不執行）：
#   powershell -ExecutionPolicy Bypass -File C:\Lumen\app\scripts\register_backup_task.ps1 [-Time 03:30] [-Unregister]
#
# 每天執行 backup.py daily：lumen.db 一致性快照（階段 3 之後才有）＋ 上傳「不可重建」類別到 B2。
# - 只在使用者登入時執行（不存密碼）；錯過時間會在下次開機後補跑
# - L: 沒接上、沒有 B2 金鑰、lumen.db 還沒建立時都只提醒、不報錯
# - 金鑰從 Windows 使用者環境變數讀（B2_KEY_ID、B2_APPLICATION_KEY），不寫進工作設定
# - log：L:\LumenData\logs\backup\daily_<日期>.log
param(
    [string]$Time = '03:30',
    [switch]$Unregister
)
$ErrorActionPreference = 'Stop'
$name = 'Lumen daily backup'

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Output "已移除：$name"
    return
}

$py = 'C:\Lumen\envs\ops\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "找不到 ops 環境：$py（先執行 scripts\setup_ops_env.ps1）" }
$cmd = "& { `$d = Get-Date -Format yyyyMMdd; " +
       "if (-not (Test-Path 'L:\LumenData')) { exit 0 }; " +
       "New-Item -ItemType Directory -Force 'L:\LumenData\logs\backup' | Out-Null; " +
       "& '$py' 'C:\Lumen\app\scripts\lumen\backup.py' daily *>> ""L:\LumenData\logs\backup\daily_`$d.log"" }"
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command $cmd" -WorkingDirectory 'C:\Lumen\app'
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 6) -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Description 'Lumen: lumen.db snapshot + upload irreplaceable files to B2 (scripts\lumen\backup.py daily)' | Out-Null
Write-Output "已註冊：$name，每天 $Time"
