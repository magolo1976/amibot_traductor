# Installs official Windows x64 CPU llama.cpp binaries locally; no admin rights.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $root 'llama.cpp'
$exe = Join-Path $destination 'llama-server.exe'
if (Test-Path $exe) { Write-Host "llama-server already installed: $exe"; exit 0 }
$api = 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest'
$headers = @{ 'User-Agent' = 'amibot-traductor-installer'; 'Accept' = 'application/vnd.github+json' }
try {
    Write-Host 'Looking up official llama.cpp Windows x64 CPU release...'
    $release = Invoke-RestMethod -Uri $api -Headers $headers -TimeoutSec 30
    $assets = @($release.assets)
    $asset = $assets | Where-Object { $_.name -match 'win-(cpu|avx2)-x64\.zip$' } | Select-Object -First 1
    if (-not $asset) {
        $asset = $assets | Where-Object { $_.name -match 'win-(avx2|cpu)-x64.*\.zip$' } | Select-Object -First 1
    }
    if (-not $asset) { throw 'No compatible Windows x64 CPU ZIP found in official release. See https://github.com/ggml-org/llama.cpp/releases' }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('amibot-llama-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $temp | Out-Null
    try {
        $zip = Join-Path $temp 'llama.zip'
        Write-Host "Downloading $($asset.name) from official ggml-org/llama.cpp..."
        Invoke-WebRequest -Uri $asset.browser_download_url -Headers @{ 'User-Agent' = 'amibot-traductor-installer' } -OutFile $zip -TimeoutSec 600
        $extract = Join-Path $temp 'unpacked'
        Expand-Archive -Path $zip -DestinationPath $extract
        $found = Get-ChildItem -Path $extract -Filter 'llama-server.exe' -Recurse -File | Select-Object -First 1
        if (-not $found) { throw 'The downloaded ZIP does not contain llama-server.exe.' }
        $sourceDir = $found.Directory.FullName
        New-Item -ItemType Directory -Force -Path $destination | Out-Null
        Copy-Item -Path (Join-Path $sourceDir '*') -Destination $destination -Recurse -Force
        if (-not (Test-Path $exe)) { throw 'Installation did not produce llama-server.exe.' }
        Write-Host "Installed successfully: $exe"
        Write-Host "Source release: $($release.html_url)"
    } finally { Remove-Item -Path $temp -Recurse -Force -ErrorAction SilentlyContinue }
} catch {
    Write-Error "Could not install llama.cpp: $($_.Exception.Message)"
    exit 1
}
