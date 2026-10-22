param(
    [string]$Broker   = "192.168.137.1",
    [float] $HFov     = 60.0,
    [string]$Target   = "",
    [int]   $Camera   = 1,
    [switch]$Headless,
    [switch]$Elevated
)

# ?? Auto-elevate to Administrator if needed ???????????????????????????????????
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin -and -not $Elevated) {
    Write-Host "Re-launching as Administrator (needed to restart Mosquitto service)..." -ForegroundColor Yellow
    $args2 = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Elevated"
    if ($Broker)   { $args2 += " -Broker $Broker" }
    if ($HFov)     { $args2 += " -HFov $HFov" }
    if ($Camera)   { $args2 += " -Camera $Camera" }
    if ($Target)   { $args2 += " -Target $Target" }
    if ($Headless) { $args2 += " -Headless" }
    Start-Process powershell -Verb RunAs -ArgumentList $args2 -Wait
    exit
}

$ErrorActionPreference = "Stop"

$root      = "e:\Year3\Intelligent Robotics\Week1--Falcon Eye"
$projDir   = Join-Path $root "face-recognition-5pt"
$python    = Join-Path $projDir ".venv\Scripts\python.exe"
$mosquitto = "C:\Program Files\mosquitto\mosquitto.exe"
$mqConf    = Join-Path $root "mosquitto_falcon.conf"

Write-Host ""
Write-Host "=== Falcon Eye Launcher ===" -ForegroundColor Cyan
Write-Host ""

# ?? 1. Detect hotspot IP ??????????????????????????????????????????????????????
$hotspotIP = (Get-NetIPAddress -AddressFamily IPv4 |
              Where-Object { $_.IPAddress -like "192.168.137.*" } |
              Select-Object -First 1).IPAddress

if ($hotspotIP) {
    Write-Host "  [OK] Hotspot IP detected: $hotspotIP" -ForegroundColor Green
    $Broker = $hotspotIP
} else {
    $Broker = "127.0.0.1"
    Write-Host "  [!!] Hotspot not detected -- using 127.0.0.1 (localhost)." -ForegroundColor Yellow
    Write-Host "       ESP8266 needs the hotspot ON to connect." -ForegroundColor DarkYellow
    Write-Host "       Settings > Network & Internet > Mobile Hotspot > ON (2.4 GHz)" -ForegroundColor DarkYellow
    Write-Host ""
}

# ?? 2. Check Python venv ??????????????????????????????????????????????????????
if (-not (Test-Path $python)) {
    Write-Error "Python venv not found at $python"
}

# ?? 3. Stop existing Mosquitto (service or process) then start with our config
Write-Host "  [1/2] Stopping existing Mosquitto (if any) ..." -ForegroundColor Cyan
$svc = Get-Service mosquitto -ErrorAction SilentlyContinue
if ($svc -and $svc.Status -eq "Running") {
    Stop-Service mosquitto -Force -ErrorAction SilentlyContinue
    Write-Host "        Windows service stopped." -ForegroundColor DarkGray
}
Get-Process mosquitto -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 600

Write-Host "        Starting Mosquitto with falcon config (0.0.0.0:1883) ..." -ForegroundColor Cyan
$mqProcess = Start-Process -FilePath $mosquitto `
    -ArgumentList ('-c "' + $mqConf + '" -v') `
    -PassThru -WindowStyle Minimized
Write-Host "        PID: $($mqProcess.Id)"
Start-Sleep -Milliseconds 1400

# ?? 4. Build Python args ??????????????????????????????????????????????????????
$pyArgs = @(
    "-m", "src.falcon_mqtt",
    "--broker", $Broker,
    "--hfov",   $HFov,
    "--camera", $Camera
)
if ($Target -ne "") { $pyArgs += @("--target", $Target) }
if ($Headless)      { $pyArgs += "--headless" }

Write-Host ""
Write-Host "  [2/2] Starting Falcon Eye face tracker ..." -ForegroundColor Cyan
Write-Host "        Broker : $Broker"
Write-Host "        HFOV   : $HFov deg"
Write-Host "        Camera : $Camera"
if ($Target) {
    Write-Host "        Target : $Target"
} else {
    Write-Host "        Target : (largest face)"
}
Write-Host ""
Write-Host "  Press 'q' in the camera window to quit." -ForegroundColor Yellow
Write-Host ""

Push-Location $projDir
try {
    & $python @pyArgs
} finally {
    Pop-Location
    Write-Host ""
    Write-Host "  Stopping Mosquitto (PID $($mqProcess.Id)) ..." -ForegroundColor DarkGray
    Stop-Process -Id $mqProcess.Id -Force -ErrorAction SilentlyContinue

    # Restart the Windows service so the system is back to normal
    $svc2 = Get-Service mosquitto -ErrorAction SilentlyContinue
    if ($svc2) {
        Start-Service mosquitto -ErrorAction SilentlyContinue
        Write-Host "  Mosquitto service restored." -ForegroundColor DarkGray
    }
    Write-Host "  Done." -ForegroundColor DarkGray
}