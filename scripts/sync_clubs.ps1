<#
.SYNOPSIS
    Synchronisiert vor-gerenderte OverTurbo Core-15 Club-Sprite-Archive (.tar)
    aus Google Drive ueber rclone und natives Windows tar.exe in das lokale Repo.

.DESCRIPTION
    Ersteinrichtung (Quickstart — siehe auch docs/CLUB_SYNC.md):
      1) Windows Defender Exclusion (Admin-PowerShell):
         Add-MpPreference -ExclusionPath 'C:\overturbo\assets\actions_stylized'
      2) rclone installieren & Google Drive einmalig verbinden:
         winget install Rclone.Rclone
         rclone config
      3) Dry-Run & Sync ausfuehren:
         .\scripts\sync_clubs.ps1 -DryRun
         .\scripts\sync_clubs.ps1 -SeedExisting
         .\scripts\sync_clubs.ps1

.EXAMPLE
    .\scripts\sync_clubs.ps1 -DryRun
.EXAMPLE
    .\scripts\sync_clubs.ps1 -Clubs fc_augsburg,koeln
.EXAMPLE
    .\scripts\sync_clubs.ps1 -Clubs bayern_muenchen -Force
#>

[CmdletBinding()]
param(
    [string]$Remote = "gdrive:Overturbo_Output/actions_stylized_archives",
    [string[]]$Clubs = @(),
    [switch]$DryRun,
    [switch]$Force,
    [switch]$SeedExisting,
    [string]$TargetDir = "",
    [string]$ManifestPath = "",
    [string]$TempDir = "",
    [string]$LocalSourceDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $TargetDir = Join-Path $RepoRoot "assets\actions_stylized"
}
if ([string]::IsNullOrWhiteSpace($ManifestPath)) {
    $ManifestPath = Join-Path $RepoRoot "sync_manifest.json"
}
if ([string]::IsNullOrWhiteSpace($TempDir)) {
    $TempDir = Join-Path $RepoRoot ".sync_tmp"
}

function Format-ByteSize {
    param([long]$Bytes)
    if ($Bytes -ge 1GB) {
        return ("{0:N2} GB" -f ($Bytes / 1GB))
    }
    if ($Bytes -ge 1MB) {
        return ("{0:N1} MB" -f ($Bytes / 1MB))
    }
    if ($Bytes -ge 1KB) {
        return ("{0:N1} KB" -f ($Bytes / 1KB))
    }
    return ("{0} B" -f $Bytes)
}

function Normalize-PathForCompare {
    param([string]$PathValue)
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        return ""
    }
    try {
        return [System.IO.Path]::GetFullPath($PathValue).TrimEnd('\', '/').ToLowerInvariant()
    } catch {
        return $PathValue.TrimEnd('\', '/').ToLowerInvariant()
    }
}

function Format-CommandArgument {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) {
        return '""'
    }
    if ($Arg -notmatch '[\s"]') {
        return $Arg
    }
    $escaped = $Arg -replace '(\\*)"', '$1$1\"'
    $escaped = $escaped -replace '(\\+)$', '$1$1'
    return '"' + $escaped + '"'
}

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @()
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = (($ArgumentList | ForEach-Object { Format-CommandArgument -Arg $_ }) -join ' ')
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $proc.WaitForExit()
    [System.Threading.Tasks.Task]::WaitAll(@($outTask, $errTask))

    return [PSCustomObject]@{
        ExitCode = $proc.ExitCode
        StdOut   = $outTask.Result
        StdErr   = $errTask.Result
    }
}

function Test-DefenderExclusion {
    param([string]$CheckDir)
    $normalizedTarget = Normalize-PathForCompare -PathValue $CheckDir
    $oneLiner = "Add-MpPreference -ExclusionPath '$CheckDir'"

    try {
        $pref = Get-MpPreference -ErrorAction Stop
        $exclusions = @()
        if ($null -ne $pref -and $null -ne $pref.ExclusionPath) {
            $exclusions = @($pref.ExclusionPath | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
        }
        if ($exclusions.Count -eq 0 -or (@($exclusions | Where-Object { [string]$_ -match '^N/A:|Must be an administrator' }).Count -gt 0)) {
            Write-Host ("[HINWEIS] Defender-Exclusions sind ohne Admin-Rechte nicht auslesbar.") -ForegroundColor DarkGray
            Write-Host ("          Falls noch nicht gesetzt (Admin-PowerShell): {0}" -f $oneLiner) -ForegroundColor DarkGray
            return
        }
        $isCovered = $false
        foreach ($entry in $exclusions) {
            $normEntry = Normalize-PathForCompare -PathValue ([string]$entry)
            if (-not [string]::IsNullOrWhiteSpace($normEntry)) {
                if ($normalizedTarget -eq $normEntry -or $normalizedTarget.StartsWith("$normEntry\")) {
                    $isCovered = $true
                    break
                }
            }
        }
        if (-not $isCovered) {
            Write-Warning ("Windows Defender Exclusion fehlt fuer '{0}'. Bei 3,6M+ .webp-Dateien bremst Echtzeit-Scan extrem stark." -f $CheckDir)
            Write-Host ("       Admin-PowerShell-Befehl: {0}" -f $oneLiner) -ForegroundColor Yellow
        } else {
            Write-Host ("[OK]   Windows Defender Exclusion aktiv fuer: {0}" -f $CheckDir) -ForegroundColor DarkGreen
        }
    } catch {
        Write-Host ("[HINWEIS] Defender-Exclusions konnten ohne Admin-Rechte nicht geprueft werden.") -ForegroundColor DarkGray
        Write-Host ("          Falls noch nicht gesetzt (Admin-PowerShell): {0}" -f $oneLiner) -ForegroundColor DarkGray
    }
}

function Read-SyncManifest {
    param([string]$Path)
    $entries = @{}
    if (-not (Test-Path -LiteralPath $Path)) {
        return $entries
    }
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return $entries
    }
    $parsed = $raw | ConvertFrom-Json
    if ($null -ne $parsed -and ($parsed.PSObject.Properties.Name -contains "archives") -and $null -ne $parsed.archives) {
        foreach ($prop in $parsed.archives.PSObject.Properties) {
            $val = $prop.Value
            $entries[$prop.Name] = [ordered]@{
                club      = [string]$val.club
                kit       = [string]$val.kit
                size      = [long]$val.size
                mod_time  = [string]$val.mod_time
                synced_at = [string]$val.synced_at
                seeded    = [bool](($val.PSObject.Properties.Name -contains "seeded") -and $val.seeded)
            }
        }
    }
    return $entries
}

function Write-SyncManifestAtomic {
    param(
        [string]$Path,
        [hashtable]$Entries,
        [string]$RemoteUri
    )
    $sortedArchives = [ordered]@{}
    foreach ($key in ($Entries.Keys | Sort-Object)) {
        $sortedArchives[$key] = $Entries[$key]
    }
    $payload = [ordered]@{
        version    = 1
        remote     = $RemoteUri
        updated_at = (Get-Date).ToUniversalTime().ToString("o")
        archives   = $sortedArchives
    }
    $json = $payload | ConvertTo-Json -Depth 6
    $parent = Split-Path -Parent $Path
    if (-not [string]::IsNullOrWhiteSpace($parent) -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $tmpPath = "$Path.tmp"
    [System.IO.File]::WriteAllText($tmpPath, $json + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $tmpPath -Destination $Path -Force
}

# ------------------------------------------------------------------------------
# 1. Pre-flight Checks
# ------------------------------------------------------------------------------
$tarCmd = Get-Command tar.exe -ErrorAction SilentlyContinue
if ($null -eq $tarCmd) {
    Write-Error "Natives Windows tar.exe wurde nicht gefunden (System32\tar.exe erwartet)."
    exit 1
}

$useLocalSource = -not [string]::IsNullOrWhiteSpace($LocalSourceDir)
if (-not $useLocalSource) {
    $rcloneCmd = Get-Command rclone -ErrorAction SilentlyContinue
    if ($null -eq $rcloneCmd) {
        Write-Host "[FEHLER] rclone ist nicht installiert oder nicht im PATH." -ForegroundColor Red
        Write-Host "  1. Installieren:  winget install Rclone.Rclone" -ForegroundColor Yellow
        Write-Host "  2. Konfigurieren: rclone config   (Google Drive Remote z. B. als 'gdrive' anlegen)" -ForegroundColor Yellow
        exit 1
    }

    if ($Remote -notmatch '^([^:]+):') {
        Write-Host ("[FEHLER] Ungueltiger Remote-Pfad '{0}'. Erwartet Format '<remote>:<pfad>' (z. B. gdrive:Overturbo_Output/actions_stylized_archives)." -f $Remote) -ForegroundColor Red
        exit 1
    }
    $remoteName = $Matches[1]
    $listRes = Invoke-NativeCapture -FilePath $rcloneCmd.Source -ArgumentList @("listremotes")
    if ($listRes.ExitCode -ne 0) {
        Write-Host ("[FEHLER] 'rclone listremotes' ist fehlgeschlagen (Exit {0}). Bitte rclone-Konfiguration pruefen:" -f $listRes.ExitCode) -ForegroundColor Red
        if (-not [string]::IsNullOrWhiteSpace($listRes.StdErr)) {
            Write-Host ("  " + $listRes.StdErr.Trim()) -ForegroundColor DarkGray
        }
        Write-Host "  winget install Rclone.Rclone" -ForegroundColor Yellow
        Write-Host "  rclone config" -ForegroundColor Yellow
        exit 1
    }
    $configuredRemotes = @($listRes.StdOut -split "`r?`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
    if ($configuredRemotes -notcontains ($remoteName + ":")) {
        Write-Host ("[FEHLER] rclone Remote '{0}:' ist nicht konfiguriert (gefunden: {1})." -f $remoteName, (($configuredRemotes -join ', ') -replace '^$', 'keine')) -ForegroundColor Red
        Write-Host ("  1. Falls noch nicht installiert: winget install Rclone.Rclone") -ForegroundColor Yellow
        Write-Host ("  2. Google Drive einrichten:      rclone config   (Remote '{0}' vom Typ 'drive' anlegen)" -f $remoteName) -ForegroundColor Yellow
        exit 1
    }
} else {
    if (-not (Test-Path -LiteralPath $LocalSourceDir -PathType Container)) {
        Write-Error ("LocalSourceDir existiert nicht: {0}" -f $LocalSourceDir)
        exit 1
    }
}

Test-DefenderExclusion -CheckDir $TargetDir

# Filter-Normalisierung (-Clubs fc_augsburg,koeln oder Array)
$clubFilter = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($item in $Clubs) {
    if ([string]::IsNullOrWhiteSpace($item)) { continue }
    foreach ($part in ($item -split ',')) {
        $trimmed = $part.Trim().ToLowerInvariant()
        if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
            [void]$clubFilter.Add($trimmed)
        }
    }
}

# ------------------------------------------------------------------------------
# 2. Archive listen (rclone lsjson oder LocalSourceDir)
# ------------------------------------------------------------------------------
Write-Host ""
if ($useLocalSource) {
    Write-Host ("[SYNC] Quelle (Lokal): {0}" -f $LocalSourceDir) -ForegroundColor Cyan
} else {
    Write-Host ("[SYNC] Quelle (Drive): {0}" -f $Remote) -ForegroundColor Cyan
}
Write-Host ("[SYNC] Zielordner:     {0}" -f $TargetDir) -ForegroundColor Cyan
Write-Host ("[SYNC] Manifest:       {0}" -f $ManifestPath) -ForegroundColor Cyan

$rawItems = @()
if ($useLocalSource) {
    $localFiles = @(Get-ChildItem -LiteralPath $LocalSourceDir -File -Filter "*.tar")
    foreach ($f in $localFiles) {
        $rawItems += [PSCustomObject]@{
            Name    = $f.Name
            Size    = [long]$f.Length
            ModTime = $f.LastWriteTimeUtc.ToString("o")
        }
    }
} else {
    $lsRes = Invoke-NativeCapture -FilePath $rcloneCmd.Source -ArgumentList @("lsjson", "--files-only", $Remote)
    if ($lsRes.ExitCode -ne 0) {
        $errDetail = if (-not [string]::IsNullOrWhiteSpace($lsRes.StdErr)) { $lsRes.StdErr.Trim() } else { $lsRes.StdOut.Trim() }
        Write-Error ("rclone lsjson fehlgeschlagen fuer '{0}' (Exit {1}):`n{2}" -f $Remote, $lsRes.ExitCode, $errDetail)
        exit 1
    }
    $lsText = if ($null -ne $lsRes.StdOut) { $lsRes.StdOut.Trim() } else { "" }
    if (-not [string]::IsNullOrWhiteSpace($lsText)) {
        $parsedJson = $lsText | ConvertFrom-Json
        if ($null -ne $parsedJson) {
            $rawItems = @($parsedJson)
        }
    }
}

$manifest = Read-SyncManifest -Path $ManifestPath
$manifestDirty = $false

$toSync = New-Object System.Collections.Generic.List[object]
$skippedCount = 0
$seededCount = 0

foreach ($item in ($rawItems | Sort-Object -Property Name)) {
    $name = [string]$item.Name
    if (-not $name.EndsWith(".tar", [System.StringComparison]::OrdinalIgnoreCase)) {
        continue
    }
    if ($name -notmatch '^([a-z0-9_]+)__([a-z0-9_]+)\.tar$') {
        Write-Warning ("Ueberspringe unbekanntes Archiv-Schema (erwartet <club>__<kit>.tar): {0}" -f $name)
        continue
    }
    $clubId = $Matches[1].ToLowerInvariant()
    $kitId  = $Matches[2].ToLowerInvariant()

    if ($clubFilter.Count -gt 0 -and -not $clubFilter.Contains($clubId)) {
        continue
    }

    $size = [long]$item.Size
    $modTime = [string]$item.ModTime
    $kitDir = Join-Path (Join-Path $TargetDir $clubId) $kitId

    if (-not $Force) {
        if ($manifest.ContainsKey($name)) {
            $entry = $manifest[$name]
            if ([long]$entry.size -eq $size -and [string]$entry.mod_time -eq $modTime -and (Test-Path -LiteralPath $kitDir)) {
                Write-Host ("[SKIP] {0} (aktuell laut Manifest, {1})" -f $name, (Format-ByteSize $size)) -ForegroundColor DarkGray
                $skippedCount++
                continue
            }
        } elseif (Test-Path -LiteralPath $kitDir -PathType Container) {
            $hasContent = $null -ne (Get-ChildItem -LiteralPath $kitDir -ErrorAction SilentlyContinue | Select-Object -First 1)
            if ($hasContent) {
                if ($SeedExisting) {
                    if ($DryRun) {
                        Write-Host ("[SEED] {0} -> wuerde lokales Verzeichnis '{1}/{2}' im Manifest registrieren" -f $name, $clubId, $kitId) -ForegroundColor DarkYellow
                    } else {
                        $manifest[$name] = [ordered]@{
                            club      = $clubId
                            kit       = $kitId
                            size      = $size
                            mod_time  = $modTime
                            synced_at = (Get-Date).ToUniversalTime().ToString("o")
                            seeded    = $true
                        }
                        $manifestDirty = $true
                        Write-Host ("[SEED] {0} -> lokales Verzeichnis '{1}/{2}' im Manifest registriert" -f $name, $clubId, $kitId) -ForegroundColor DarkCyan
                    }
                    $seededCount++
                    continue
                } else {
                    Write-Host ("[SKIP] {0} (bereits lokal unter {1}\{2} vorhanden — nutze -Force oder -SeedExisting)" -f $name, $clubId, $kitId) -ForegroundColor DarkGray
                    $skippedCount++
                    continue
                }
            }
        }
    }

    $toSync.Add([PSCustomObject]@{
        Name    = $name
        Club    = $clubId
        Kit     = $kitId
        Size    = $size
        ModTime = $modTime
        KitDir  = $kitDir
    })
}

if ($manifestDirty -and -not $DryRun) {
    $sourceLabel = if ($useLocalSource) { $LocalSourceDir } else { $Remote }
    Write-SyncManifestAtomic -Path $ManifestPath -Entries $manifest -RemoteUri $sourceLabel
}

# ------------------------------------------------------------------------------
# 3. Sync / Dry-Run
# ------------------------------------------------------------------------------
Write-Host ""
$totalToSync = $toSync.Count
if ($totalToSync -eq 0) {
    Write-Host ("[DONE] Nichts zu laden. Uebersprungen: {0}, Seeded: {1}" -f $skippedCount, $seededCount) -ForegroundColor Green
    exit 0
}

$totalBytes = ($toSync | Measure-Object -Property Size -Sum).Sum
Write-Host ("[PLAN] {0} Archiv(e) zu synchronisieren (gesamt {1}), {2} uebersprungen." -f $totalToSync, (Format-ByteSize ([long]$totalBytes)), $skippedCount) -ForegroundColor Cyan

if ($DryRun) {
    $idx = 0
    foreach ($job in $toSync) {
        $idx++
        Write-Host ("  [DRY-RUN {0}/{1}] {2} ({3}) -> {4}" -f $idx, $totalToSync, $job.Name, (Format-ByteSize $job.Size), $job.KitDir) -ForegroundColor Yellow
    }
    Write-Host ""
    Write-Host ("[DRY-RUN] Keine Dateien heruntergeladen oder entpackt.") -ForegroundColor Yellow
    exit 0
}

if (-not (Test-Path -LiteralPath $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}
if (-not (Test-Path -LiteralPath $TempDir)) {
    New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
}

$syncedCount = 0
$failedCount = 0
$sourceLabel = if ($useLocalSource) { $LocalSourceDir } else { $Remote }

for ($i = 0; $i -lt $totalToSync; $i++) {
    $job = $toSync[$i]
    $pos = $i + 1
    $tmpTar = Join-Path $TempDir $job.Name
    $sizeStr = Format-ByteSize $job.Size

    Write-Host ""
    Write-Host ("[{0}/{1}] {2} ({3}) ..." -f $pos, $totalToSync, $job.Name, $sizeStr) -ForegroundColor White

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        if (Test-Path -LiteralPath $tmpTar) {
            Remove-Item -LiteralPath $tmpTar -Force
        }

        if ($useLocalSource) {
            $srcFile = Join-Path $LocalSourceDir $job.Name
            Copy-Item -LiteralPath $srcFile -Destination $tmpTar -Force
        } else {
            $remoteFile = ($Remote.TrimEnd('/')) + "/" + $job.Name
            $prevPref = $ErrorActionPreference
            $copyExit = 0
            try {
                $ErrorActionPreference = 'Continue'
                & $rcloneCmd.Source copyto $remoteFile $tmpTar --progress
                $copyExit = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $prevPref
            }
            if ($copyExit -ne 0) {
                throw ("rclone copyto beendet mit Exit-Code {0}" -f $copyExit)
            }
        }

        if (-not (Test-Path -LiteralPath $tmpTar)) {
            throw ("Temporaeres Archiv wurde nicht gefunden: {0}" -f $tmpTar)
        }

        $extractSw = [System.Diagnostics.Stopwatch]::StartNew()
        $tarRes = Invoke-NativeCapture -FilePath $tarCmd.Source -ArgumentList @("-xf", $tmpTar, "-C", $TargetDir)
        if ($tarRes.ExitCode -ne 0) {
            $tarErr = if (-not [string]::IsNullOrWhiteSpace($tarRes.StdErr)) { $tarRes.StdErr.Trim() } else { $tarRes.StdOut.Trim() }
            throw ("tar.exe beendet mit Exit-Code {0}: {1}" -f $tarRes.ExitCode, $tarErr)
        }
        $extractSw.Stop()

        Remove-Item -LiteralPath $tmpTar -Force

        $stdTarget = Join-Path $RepoRoot "assets\actions_stylized"
        if ((Normalize-PathForCompare $TargetDir) -eq (Normalize-PathForCompare $stdTarget)) {
            $safeCacheKitDir = Join-Path (Join-Path $RepoRoot "cache\webp_ffmpeg_safe\assets\actions_stylized") (Join-Path $job.Club $job.Kit)
            if (Test-Path -LiteralPath $safeCacheKitDir) {
                Remove-Item -LiteralPath $safeCacheKitDir -Recurse -Force
                Write-Host ("       Safe-Cache invalidiert: {0}" -f $safeCacheKitDir) -ForegroundColor DarkGray
            }
        }

        $manifest[$job.Name] = [ordered]@{
            club      = $job.Club
            kit       = $job.Kit
            size      = $job.Size
            mod_time  = $job.ModTime
            synced_at = (Get-Date).ToUniversalTime().ToString("o")
            seeded    = $false
        }
        Write-SyncManifestAtomic -Path $ManifestPath -Entries $manifest -RemoteUri $sourceLabel

        $sw.Stop()
        $syncedCount++
        Write-Host ("[OK]   [{0}/{1}] {2} ({3}) entpackt in {4:N1}s (gesamt {5:N1}s)" -f $pos, $totalToSync, $job.Name, $sizeStr, $extractSw.Elapsed.TotalSeconds, $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    } catch {
        $failedCount++
        Write-Host ("[FAIL] [{0}/{1}] {2}: {3}" -f $pos, $totalToSync, $job.Name, $_.Exception.Message) -ForegroundColor Red
    } finally {
        if (Test-Path -LiteralPath $tmpTar) {
            Remove-Item -LiteralPath $tmpTar -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host ""
Write-Host ("=== Sync-Zusammenfassung: {0} gesynct | {1} uebersprungen | {2} seeded | {3} fehlgeschlagen ===" -f $syncedCount, $skippedCount, $seededCount, $failedCount) -ForegroundColor Cyan

if ($failedCount -gt 0) {
    exit 1
}
exit 0
