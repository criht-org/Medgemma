$env:PYTHONUTF8 = "1"
$ErrorActionPreference = "Continue"

$jl   = "C:\Users\LENOVO\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\Scripts\jl.exe"
$dir  = "C:\Users\LENOVO\Music\Model Testing"
$zip  = Join-Path $dir "medgemma_deploy.zip"
$wrap = Join-Path $dir "run_provision.sh"
$log  = Join-Path $dir "jarvis_watcher.log"

$capable    = @("A100-80GB", "RTX-PRO6000")
$pollSec    = 60
$deadline   = (Get-Date).AddHours(8)
$launched   = $false

function Log([string]$m) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $log -Value $line -Encoding UTF8
    Write-Output $line
}

function Get-FreeGPU {
    try {
        $raw = (& $jl gpus --json 2>$null) -join "`n"
        if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
        $rows = $raw | ConvertFrom-Json
        # containers only - VMs have no public URL and no jl exec/upload
        foreach ($row in $rows) {
            if ($capable -contains $row.gpu_type -and
                [int]$row.num_free_devices -ge 1 -and
                "$($row.workload_type)" -eq "container") {
                return $row
            }
        }
    } catch {
        Log "  (gpus poll error: $($_.Exception.Message))"
    }
    return $null
}

Log "=== WATCHER ARMED === polling every ${pollSec}s for: $($capable -join ', ')  (until $($deadline.ToString('HH:mm')))"

while ((Get-Date) -lt $deadline) {
    $gpu = Get-FreeGPU

    if (-not $gpu) {
        Log "  no 26B-capable GPU free yet... (balance check skipped this tick)"
        Start-Sleep -Seconds $pollSec
        continue
    }

    # ---- FOUND ONE: launch immediately, then stop polling ----
    $launched = $true
    $gtype = $gpu.gpu_type
    $region = $gpu.region
    Log ">>> FREE GPU FOUND: $gtype in $region (free=$($gpu.num_free_devices)) - LAUNCHING"

    # 1) create - NO --http-ports: nothing is exposed publicly
    $craw = (& $jl create --gpu $gtype --region $region --storage 100 `
                --name medgemma2 --yes --json 2>&1) -join "`n"
    Log "create raw: $craw"
    $id = $null
    try {
        $c = $craw | ConvertFrom-Json
        if ($c.machine_id) { $id = $c.machine_id }
        elseif ($c.id)     { $id = $c.id }
        elseif ($c.instance_id) { $id = $c.instance_id }
    } catch { Log "create JSON parse failed" }

    if (-not $id) {
        Log "!!! FAILED to read machine id - NOT retrying (avoid double-billing). Raw output above."
        break
    }
    Log "instance id = $id"

    # 2) wait for the instance to accept uploads
    $ok = $false
    for ($i = 1; $i -le 30; $i++) {
        $u = (& $jl upload $id $zip /home/medgemma_deploy.zip 2>&1) -join "`n"
        if ($LASTEXITCODE -eq 0) { $ok = $true; Log "  zip uploaded (attempt $i)"; break }
        Log "  upload attempt $i failed: $u"
        Start-Sleep -Seconds 10
    }
    if (-not $ok) { Log "!!! upload never succeeded - instance $id is LIVE, check it manually."; break }

    # 3) upload the wrapper
    $u2 = (& $jl upload $id $wrap /home/run_provision.sh 2>&1) -join "`n"
    Log "wrapper upload: $u2 (exit=$LASTEXITCODE)"

    # 4) provision (pip + 49 GB model + start streamlit) - takes several minutes
    Log ">>> provisioning (pip + model download + streamlit) ... this blocks for ~6 min"
    $pout = (& $jl exec $id -- sh /home/run_provision.sh 2>&1) -join "`n"
    Log "----- provision output -----"
    Log $pout
    Log "----- end provision output -----"

    # 5) verify the app is serving - checked from INSIDE the instance, no public port
    Log ">>> verifying app inside the instance (internal healthz)..."
    $hv = (& $jl exec $id -- curl -s -m 15 http://localhost:8501/healthz 2>&1) -join "`n"
    Log ">>> internal healthz: $hv"

    # 6) build the SSH tunnel command - the ONLY way in
    $sshRaw = ((& $jl ssh $id --print-command 2>&1) -join "`n").Trim()
    Log "raw ssh command: $sshRaw"
    $tunnel = $sshRaw
    if ($tunnel -match '^ssh\b') {
        $tunnel = $tunnel -replace '^ssh\b', 'ssh -L 8502:localhost:8501'
    }
    Log ">>> NO PUBLIC PORT EXPOSED. To use the app, run this in a terminal:"
    Log ">>>   $tunnel"
    Log ">>> then open  http://localhost:8502  (8501 is taken by your local app)"
    Log ">>> In the sidebar switch the model to: MedGemma 2 26B-A4B"
    Log ">>> LAUNCH SEQUENCE COMPLETE - watcher exiting."
    break
}

if (-not $launched) {
    Log "=== WATCHER EXITED: 8-hour deadline reached, no 26B-capable GPU became free. ==="
}
