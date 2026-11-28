# start.ps1 — запуск всей системы в одной консоли (логи в data\logs\, остановка по Ctrl+C)
param(
  [switch]$NoCamera,          # без камеры
  [string]$Fake = "",         # эмулятор поста: acid | alkali | salt | warm (пусто = не запускать)
  [switch]$Replay,            # повтор реального инцидента GECCO вместо -Fake
  [int]$ReplayEvent = -1,     # индекс события GECCO для -Replay (-1 = автовыбор)
  [int]$Cam = 1,
  [switch]$NoBrowser,         # не открывать браузер автоматически
  [switch]$SeparateWindows    # открыть каждый компонент в отдельном окне PowerShell
)

$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$RML  = "$HOME\river-ml"
$AGYS = if (Test-Path "$HOME\Documents\Agys") { "$HOME\Documents\Agys" } else { "$HOME\agys" }

if ($SeparateWindows) {
  function RunWin($title, $dir, $cmd) {
    Start-Process powershell -ArgumentList "-NoExit", "-Command",
      "`$host.UI.RawUI.WindowTitle='$title'; cd '$dir'; $cmd"
  }
  RunWin "1 broker" $RML "uv run --no-sync python -m riverml.infra.broker"
  while (-not (Test-NetConnection localhost -Port 1883 -InformationLevel Quiet -WarningAction SilentlyContinue)) { Start-Sleep 1 }
  RunWin "2 backend" "$AGYS\backend" "`$env:RIVERML_DIR='$RML'; `$env:CAMERA_URL='http://127.0.0.1:8090/stream'; uv run --no-sync uvicorn server:app --port 8000"
  RunWin "3 ml" $RML "uv run --no-sync python -m riverml.service --host localhost"
  if (-not $NoCamera) { RunWin "4 camera" $RML "uv run --no-sync python -m riverml.vision run --cam $Cam --host localhost --preview-port 8090" }
  if ($Replay) {
    $replayArgs = "--host localhost --speed 20"
    if ($ReplayEvent -ge 0) { $replayArgs += " --event-index $ReplayEvent" }
    RunWin "5 gecco replay" $RML "uv run --no-sync python scripts/replay_gecco.py $replayArgs"
  } elseif ($Fake) {
    RunWin "5 fake post" $RML "uv run --no-sync python -m riverml.infra.fake_post --host localhost --event $Fake --at 60"
  }
  if (-not $NoBrowser) { Start-Sleep 5; Start-Process "http://localhost:8000" }
  exit 0
}

$RmlPy  = if (Test-Path "$RML\.venv\Scripts\python.exe") { "$RML\.venv\Scripts\python.exe" } else { "python" }
$AgysPy = if (Test-Path "$AGYS\backend\.venv\Scripts\python.exe") { "$AGYS\backend\.venv\Scripts\python.exe" } else { "python" }

$LogDir = "$RML\data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$procs = New-Object System.Collections.Generic.List[object]

function Start-Bg([string]$name, [string]$dir, [string]$exe, [string[]]$argList) {
  $outLog = Join-Path $LogDir "$name.out.log"
  $errLog = Join-Path $LogDir "$name.err.log"
  $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $dir `
    -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
  $procs.Add([pscustomobject]@{ Name = $name; Proc = $p })
  return $p
}

function Wait-Port([int]$port, [int]$timeoutSec = 20) {
  $deadline = (Get-Date).AddSeconds($timeoutSec)
  while ((Get-Date) -lt $deadline) {
    $client = $null
    try {
      $client = New-Object System.Net.Sockets.TcpClient
      $iar = $client.BeginConnect("127.0.0.1", $port, $null, $null)
      if ($iar.AsyncWaitHandle.WaitOne(250, $false) -and $client.Connected) {
        $client.EndConnect($iar)
        return $true
      }
    } catch {} finally {
      if ($client) { $client.Dispose() }
    }
    Start-Sleep -Milliseconds 300
  }
  return $false
}

try {
  Write-Host "Запуск в одной консоли (логи: $LogDir)..." -ForegroundColor Cyan

  $pBroker = Start-Bg "broker" $RML $RmlPy @("-u", "-m", "riverml.infra.broker")
  if (-not (Wait-Port 1883 20)) {
    throw "Порт 1883 не поднялся (возможно, старый брокер ещё открыт). Проверь $LogDir\broker.err.log"
  }
  Write-Host "[OK] 1 broker  (MQTT :1883)" -ForegroundColor Green

  $env:RIVERML_DIR = $RML
  $env:CAMERA_URL  = "http://127.0.0.1:8090/stream"
  $pBackend = Start-Bg "backend" "$AGYS\backend" $AgysPy @("-u", "-m", "uvicorn", "server:app", "--port", "8000")
  if (Wait-Port 8000 20) {
    Write-Host "[OK] 2 backend (http://localhost:8000)" -ForegroundColor Green
  } else {
    Write-Host "[!!] 2 backend пока не ответил на :8000 (см. $LogDir\backend.err.log)" -ForegroundColor Yellow
  }

  Start-Bg "ml" $RML $RmlPy @("-u", "-m", "riverml.service", "--host", "localhost") | Out-Null
  Write-Host "[OK] 3 ml      (riverml.service)" -ForegroundColor Green

  if (-not $NoCamera) {
    Start-Bg "camera" $RML $RmlPy @("-u", "-m", "riverml.vision", "run", "--cam", "$Cam", "--host", "localhost", "--preview-port", "8090") | Out-Null
    if (Wait-Port 8090 15) {
      # Ждём первый захваченный кадр, чтобы браузер сразу открыл живой поток
      $snapDeadline = (Get-Date).AddSeconds(8)
      while ((Get-Date) -lt $snapDeadline) {
        try {
          $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8090/snapshot" -UseBasicParsing -TimeoutSec 2
          if ($resp.StatusCode -eq 200) { break }
        } catch {}
        Start-Sleep -Milliseconds 300
      }
      Write-Host "[OK] 4 camera  (http://127.0.0.1:8090/stream, cam=$Cam)" -ForegroundColor Green
    } else {
      Write-Host "[!!] 4 camera не поднялась на :8090 (см. $LogDir\camera.err.log)" -ForegroundColor Yellow
    }
  }

  if ($Replay) {
    $replayArgs = @("-u", "scripts/replay_gecco.py", "--host", "localhost", "--speed", "20")
    if ($ReplayEvent -ge 0) { $replayArgs += @("--event-index", "$ReplayEvent") }
    Start-Bg "replay_gecco" $RML $RmlPy $replayArgs | Out-Null
    Start-Sleep -Seconds 2
    $banner = Get-Content (Join-Path $LogDir "replay_gecco.out.log") -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($banner) {
      Write-Host "[OK] 5 replay  ($banner)" -ForegroundColor Green
    } else {
      Write-Host "[OK] 5 replay  (scripts/replay_gecco.py --speed 20)" -ForegroundColor Green
    }
  } elseif ($Fake) {
    Start-Bg "fake_post" $RML $RmlPy @("-u", "-m", "riverml.infra.fake_post", "--host", "localhost", "--event", $Fake, "--at", "60") | Out-Null
    Write-Host "[OK] 5 fake    (--event $Fake --at 60)" -ForegroundColor Green
  }

  if (-not $NoBrowser) {
    Start-Process "http://localhost:8000"
  }

  Write-Host ""
  Write-Host "Всё работает. События из water/+/event (остановка всего: Ctrl+C):" -ForegroundColor Cyan
  & $RmlPy -u -m riverml.infra.watch --host localhost
}
finally {
  Write-Host ""
  Write-Host "Останавливаю фоновые процессы..." -ForegroundColor Yellow
  for ($i = $procs.Count - 1; $i -ge 0; $i--) {
    $item = $procs[$i]
    if ($item.Proc -and -not $item.Proc.HasExited) {
      & taskkill /PID $item.Proc.Id /T /F 2>$null | Out-Null
    }
  }
  Write-Host "Готово." -ForegroundColor Gray
}
