# Start the console against the real Virtual SEM server.
# Keys are typed hidden, kept only in this window's memory, and never written to disk.
# When the console exits with code 3 (its Restart endpoint), it starts again with the same keys, so code changes load
# without typing the keys again. Ctrl+C stops it for good.
param([int]$Port = 8780)
function Read-Secret([string]$prompt) {
    $secure = Read-Host $prompt -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

$env:SEMTWIN_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
$env:SEMTWIN_KEY = Read-Secret "Paste your Virtual SEM key (hidden)"
$claude = Read-Secret "Paste your Anthropic API key, or press Enter to run without Claude (hidden)"
if ($claude) { $env:ANTHROPIC_API_KEY = $claude }
Remove-Variable claude

Set-Location (Join-Path $PSScriptRoot "..")
do {
    & .\.venv\Scripts\python -m semagent.ui.server --port $Port
    $code = $LASTEXITCODE
    if ($code -eq 3) { Write-Host "Restarting with the new code ..." }
} while ($code -eq 3)
