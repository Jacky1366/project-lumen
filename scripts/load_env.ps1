# 讀取 app\.env，設為目前程序的環境變數（不寫入系統，不印出數值）
# 用法：. "$PSScriptRoot\load_env.ps1"
$EnvFile = Join-Path $PSScriptRoot '..\.env'
if (-not (Test-Path $EnvFile)) { throw "找不到 $EnvFile，請由 .env.example 複製並填入" }

foreach ($line in Get-Content $EnvFile -Encoding UTF8) {
    $line = $line.Trim()
    if (-not $line -or $line.StartsWith('#')) { continue }
    $name, $value = $line -split '=', 2
    if ($value) { Set-Item -Path "Env:$($name.Trim())" -Value $value.Trim() }
}

if ($env:SSL_CERT_FILE -and -not (Test-Path $env:SSL_CERT_FILE)) {
    throw "CA bundle 不存在：$env:SSL_CERT_FILE（重裝 Norton 後需重新產生）"
}
