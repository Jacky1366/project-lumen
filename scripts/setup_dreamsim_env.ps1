# DreamSim 獨立環境（Jacky 2026-11-04 決定 1b；docs/judge-featsel-plan.md 第 10、11 節）：C:\Lumen\envs\dreamsim
# - 基底：現有的 Python 3.12.10（C:\Users\s9701\AppData\Local\Programs\Python\Python312，同 comfy／qc／train），不安裝其他 Python 版本
# - qc、train 不動
# - pip freeze：安裝前、安裝後都存到 docs\judge-featsel\env\（dreamsim_before.txt、dreamsim_after.txt）
# - torch／torchvision 同 qc 的版本（2.14.1+cu130、0.29.1+cu130）；dreamsim 0.2.1（其餘相依由 pip 解析，結果見 dreamsim_after.txt）
# - PIP_CACHE_DIR 依 .env（L:\LumenData\cache\）；TMP／TEMP = C:\Lumen\tmp
# 只裝套件，不下載任何模型權重（權重由 judge_dreamsim.py 下載到 L:\LumenData\models\dreamsim\）。
# 用法（獨立程序）：Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\setup_dreamsim_env.ps1'
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$env:PIP_CERT = $env:SSL_CERT_FILE
$py = 'C:\Users\s9701\AppData\Local\Programs\Python\Python312\python.exe'
$envDir = 'C:\Lumen\envs\dreamsim'
$pip = "$envDir\Scripts\python.exe"
$doc = 'C:\Lumen\app\docs\judge-featsel\env'
$log = "L:\LumenData\logs\setup_dreamsim_$(Get-Date -Format yyyyMMdd_HHmmss).log"
function Log($m) { $s = "[$(Get-Date -Format s)] $m"; Write-Output $s; Add-Content -Path $log -Value $s -Encoding utf8 }
function Freeze($name) {
    $f = & $pip -m pip freeze
    [IO.File]::WriteAllLines("$doc\$name", [string[]]@($f), (New-Object Text.UTF8Encoding $false))
    Log "pip freeze → $doc\$name（$(@($f).Count) 行）"
}
$rc = 0
try {
    New-Item -ItemType Directory -Force $doc | Out-Null
    if (Test-Path $envDir) { throw "$envDir 已存在，停止（不覆蓋）" }
    Log "Python：$(& $py --version)"
    & $py -m venv $envDir
    if ($LASTEXITCODE) { throw 'venv 建立失敗' }
    Freeze 'dreamsim_before.txt'
    # pip 會在 stderr 印出提示（例如新版通知）；Stop 會把它當成錯誤中斷（2026-11-04 第 2 次執行：套件已裝好但後續步驟沒跑），改看退出碼
    $ErrorActionPreference = 'Continue'
    & $pip -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130 2>&1 |
        ForEach-Object { Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE) { throw 'torch 安裝失敗' }
    & $pip -m pip install dreamsim==0.2.1 2>&1 | ForEach-Object { Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE) { throw 'dreamsim 安裝失敗' }
    $ErrorActionPreference = 'Stop'
    Freeze 'dreamsim_after.txt'
    $chk = & $pip -X utf8 -c "import torch, dreamsim, peft, transformers, open_clip, timm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'peft', peft.__version__, 'transformers', transformers.__version__, 'open_clip', open_clip.__version__, 'timm', timm.__version__)"
    if ($LASTEXITCODE) { throw '匯入檢查失敗' }
    Log "匯入檢查：$chk"
} catch {
    $rc = 1; Log "STOP: $_"
}
Log "結束（$rc）；log：$log"
exit $rc
