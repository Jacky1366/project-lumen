# 皺紋分割獨立環境（Jacky 2026-11-04 決定 4、2a）：C:\Lumen\envs\wrinkle
# - 基底：現有的 Python 3.12.10（C:\Users\s9701\AppData\Local\Programs\Python\Python312，同 comfy／qc／train／dreamsim），不安裝其他 Python 版本
# - qc、train、dreamsim 不動
# - pip freeze：安裝前、安裝後都存到 docs\judge-featsel\env\（wrinkle_before.txt、wrinkle_after.txt）
# - torch／torchvision 同 qc 的版本（2.14.1+cu130、0.29.1+cu130）；不裝 requirements.txt 固定的 torch 2.1.2、monai（推論不需要，docs/judge-featsel-plan.md 10.3）
# - 推論相依：numpy、pillow、tqdm、typing_extensions、opencv-python-headless；設定與峰值記錄用 pyyaml、psutil（2026-11-04 第一次執行後補裝，wrinkle_after.txt 為補裝後）
#   版本由 pip 解析，結果見 wrinkle_after.txt
# - PIP_CACHE_DIR 依 .env（L:\LumenData\cache\）；TMP／TEMP = C:\Lumen\tmp
# 只裝套件，不下載任何模型權重（權重由 judge_wrinkle.py 下載到 L:\LumenData\models\wrinkle\）。
# 用法（獨立程序）：Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\setup_wrinkle_env.ps1'
$ErrorActionPreference = 'Stop'
Set-Location C:\Lumen\app
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
. "$PSScriptRoot\load_env.ps1"
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
$env:PIP_CERT = $env:SSL_CERT_FILE
$py = 'C:\Users\s9701\AppData\Local\Programs\Python\Python312\python.exe'
$envDir = 'C:\Lumen\envs\wrinkle'
$pip = "$envDir\Scripts\python.exe"
$doc = 'C:\Lumen\app\docs\judge-featsel\env'
$log = "L:\LumenData\logs\setup_wrinkle_$(Get-Date -Format yyyyMMdd_HHmmss).log"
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
    Freeze 'wrinkle_before.txt'
    # pip 的 stderr 提示不當成錯誤（同 setup_dreamsim_env.ps1），改看退出碼
    $ErrorActionPreference = 'Continue'
    & $pip -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130 2>&1 |
        ForEach-Object { Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE) { throw 'torch 安裝失敗' }
    & $pip -m pip install numpy pillow tqdm typing_extensions opencv-python-headless pyyaml psutil 2>&1 | ForEach-Object { Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE) { throw '推論相依安裝失敗' }
    $ErrorActionPreference = 'Stop'
    Freeze 'wrinkle_after.txt'
    $chk = & $pip -X utf8 -c "import torch, torchvision, numpy, PIL, cv2, tqdm; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'torchvision', torchvision.__version__, 'numpy', numpy.__version__, 'PIL', PIL.__version__, 'cv2', cv2.__version__)"
    if ($LASTEXITCODE) { throw '匯入檢查失敗' }
    Log "匯入檢查：$chk"
} catch {
    $rc = 1; Log "STOP: $_"
}
Log "結束（$rc）；log：$log"
exit $rc
