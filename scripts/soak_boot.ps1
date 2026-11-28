<#
.SYNOPSIS
    Reusable multi-run BIOS boot soak test under --jit --mtvu --mtgs [--vulkan].
.DESCRIPTION
    Exercises PS2 LLE BIOS boot repeatedly across one or more local BIOS dumps to verify
    zero lost-wakeup hangs, zero crashes, and deterministic PCRTC activation under the
    3-thread (EE-JIT + MTVU + MTGS) pipeline.
.EXAMPLE
    .\scripts\soak_boot.ps1 -Runs 10 -Vulkan
.EXAMPLE
    .\scripts\soak_boot.ps1 -Runs 2 -Bios "local\bios\SCPH-39001_BIOS_V7_USA_160.BIN" -Vulkan
#>
[CmdletBinding()]
param(
    [ValidateRange(1, 1000)]
    [int]$Runs = 10,

    [string[]]$Bios = @(
        "local\bios\scph10000.bin",
        "local\bios\SCPH-39001_BIOS_V7_USA_160.BIN",
        "local\bios\SCPH-70004_BIOS_V12_PAL_200.BIN",
        "local\bios\SCPH-70012_BIOS_V12_USA_200.BIN"
    ),

    [string]$Disc = "",

    [int]$StopAfterPcrtVblanks = 30,

    [uint64]$MaxCycles = 1000000000,

    [switch]$Vulkan,

    [switch]$NoCompanions,

    [ValidateRange(5, 3600)]
    [int]$TimeoutSeconds = 120,

    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $repoRoot
try {
    if (-not $SkipBuild) {
        $buildArgs = @("build", "--release", "-p", "ps2-autotest")
        if ($Vulkan) {
            $buildArgs += @("--features", "vulkan")
        }
        Write-Host "Building ps2-autotest (release, vulkan=$($Vulkan.IsPresent))..."
        & cargo @buildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    }

    $exe = Join-Path $repoRoot "target\release\ps2-autotest.exe"
    if (-not (Test-Path $exe)) {
        throw "ps2-autotest executable not found at $exe"
    }

    $totalRuns = 0
    $passedRuns = 0
    $failedRuns = 0

    Write-Host "=== PS2 3-THREAD SOAK TEST (Runs=$Runs, VBlanks=$StopAfterPcrtVblanks, MaxCycles=$MaxCycles, Vulkan=$($Vulkan.IsPresent), Timeout=${TimeoutSeconds}s) ==="

    foreach ($biosPath in $Bios) {
        if (-not (Test-Path $biosPath)) {
            Write-Warning "Skipping missing BIOS: $biosPath"
            continue
        }
        $biosName = Split-Path -Leaf $biosPath
        $wallTimes = New-Object System.Collections.Generic.List[double]
        $biosFails = 0

        for ($r = 1; $r -le $Runs; $r++) {
            $totalRuns++
            $cliArgs = @(
                "--boot-bios", $biosPath,
                "--jit", "--mtvu", "--mtgs",
                "--max-cycles", "$MaxCycles"
            )
            if ($StopAfterPcrtVblanks -gt 0) {
                $cliArgs += @("--stop-after-pcrtc-vblanks", "$StopAfterPcrtVblanks")
            }
            if ($Vulkan) {
                $cliArgs += "--vulkan"
            }
            if ($NoCompanions) {
                $cliArgs += "--no-companions"
            }
            if ($Disc -ne "") {
                $cliArgs += @("--boot-disc", $Disc)
            }

            $outLog = [System.IO.Path]::GetTempFileName()
            $errLog = [System.IO.Path]::GetTempFileName()
            try {
                $sw = [System.Diagnostics.Stopwatch]::StartNew()
                $proc = Start-Process -FilePath $exe -ArgumentList $cliArgs -NoNewWindow -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
                # Windows PowerShell 5.1 requires touching `.Handle` before `WaitForExit` so
                # `.ExitCode` is cached reliably once the child process terminates.
                $null = $proc.Handle
                $finished = $proc.WaitForExit($TimeoutSeconds * 1000)
                if ($finished) {
                    $proc.WaitForExit()
                }
                $sw.Stop()

                if (-not $finished) {
                    try { $proc.Kill() } catch {}
                    $failedRuns++
                    $biosFails++
                    Write-Host ("  [TIMEOUT] {0} run {1}/{2} exceeded {3}s watchdog!" -f $biosName, $r, $Runs, $TimeoutSeconds) -ForegroundColor Red
                    continue
                }

                $stdout = Get-Content -Raw -Path $outLog -ErrorAction SilentlyContinue
                $stderr = Get-Content -Raw -Path $errLog -ErrorAction SilentlyContinue
                $pcrtcActive = ($stdout -match "PCRTC:\s+ACTIVE")
                $ok = ($proc.ExitCode -eq 0) -and $pcrtcActive
                $sec = $sw.Elapsed.TotalSeconds

                if ($ok) {
                    $passedRuns++
                    $wallTimes.Add($sec)
                    $pcrtcLine = ($stdout -split "`r?`n" | Where-Object { $_ -match "^PCRTC:" } | Select-Object -First 1)
                    Write-Host ("  [PASS] {0} run {1}/{2} ({3:F3}s) | {4}" -f $biosName, $r, $Runs, $sec, $pcrtcLine)
                } else {
                    $failedRuns++
                    $biosFails++
                    Write-Host ("  [FAIL] {0} run {1}/{2} exit={3} pcrtc_active={4} ({5:F3}s)" -f $biosName, $r, $Runs, $proc.ExitCode, $pcrtcActive, $sec) -ForegroundColor Red
                    if ($stderr) { Write-Host $stderr }
                }
            } finally {
                Remove-Item -Force -ErrorAction SilentlyContinue $outLog, $errLog
            }
        }

        if ($wallTimes.Count -gt 0) {
            $sorted = $wallTimes | Sort-Object
            $minS = $sorted[0]
            $maxS = $sorted[$sorted.Count - 1]
            $medS = $sorted[[int]([Math]::Floor($sorted.Count / 2))]
            Write-Host ("Summary [{0}]: {1}/{2} PASS | wall min={3:F3}s med={4:F3}s max={5:F3}s" -f $biosName, ($Runs - $biosFails), $Runs, $minS, $medS, $maxS)
        } else {
            Write-Host ("Summary [{0}]: 0/{1} PASS" -f $biosName, $Runs) -ForegroundColor Red
        }
    }

    Write-Host ("=== SOAK COMPLETE: {0}/{1} PASSED, {2} FAILED ===" -f $passedRuns, $totalRuns, $failedRuns)
    if ($failedRuns -gt 0 -or $totalRuns -eq 0) {
        exit 1
    }
    exit 0
} finally {
    Pop-Location
}
