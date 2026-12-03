<#
.SYNOPSIS
    OverTurbo — Zerstoerungsfreies Staging-Skript fuer den Google-Drive-Export.

.DESCRIPTION
    Kopiert (verschiebt NICHT!) alle unverzichtbaren Binaer-Assets sauber strukturiert
    in einen separaten Staging-Ordner `..\overturbo_drive_export\` (Standard: relativ zum Repo-Root).
    Zeigt vor dem Kopieren eine exakte Groessen- und Dateianzahl-Uebersicht an und wartet
    auf eine explizite Bestaetigung (sofern nicht -Force angegeben wurde).

    Enthalten (Core-Export, ~1,23 GB):
      - blender/player.blend, blender/field.blend, blender/mixamo_fbx/
      - leagues/**/assets/heads/ & leagues/**/assets/raw/ (SSOT Club-Heads & Rohbilder)
      - assets/backgrounds/, sfx/, props/, kits/, audio/, models/, badges/, clubs/,
        overlay/, numbers/, weather/, fonts/, goal.png, empty.png
      - assets/ui/hair_thumbs/, hair_catalog_grid.png,
        assets/ui/broadcast_pack/{lower_third, scorebug, preview_sample.png}

    Ausgeschlossen (NICHT kopiert):
      - .venv/, __pycache__/, scratch/, output/, cache/, jobs/, matchday/, debug/
      - assets/ui/broadcast_pack/cache/ (~1,75 GB regenerierbare UI-Cache-Frames)
      - assets/heads/ (Legacy-Duplikat von leagues/**/assets/heads/)
      - assets/actions/ (~7,63 GB vorgerenderte Sprites; nur mit -IncludeRenderedActions)
      - blender/player_pre_mixamo_backup.blend (~192 MB; nur mit -IncludeBlenderBackup)

.EXAMPLE
    .\prepare_drive_export.ps1 -DryRun
    Zeigt exakt an, was kopiert wuerde und wie gross der Export ist (ohne zu kopieren).

.EXAMPLE
    .\prepare_drive_export.ps1
    Zeigt die Groessenanalyse an und startet den Core-Export (~1,23 GB) nach Bestaetigung.

.EXAMPLE
    .\prepare_drive_export.ps1 -IncludeRenderedActions
    Nimmt zusaetzlich bereits fertig gerenderte Bundesliga-Action-Sprites (assets/actions/) mit.
#>

[CmdletBinding()]
param(
    [string]$Destination = "",
    [switch]$IncludeRenderedActions,
    [switch]$IncludeBlenderBackup,
    [switch]$DryRun,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $ParentDir = Split-Path -Path $RepoRoot -Parent
    $Destination = Join-Path $ParentDir "overturbo_drive_export"
}

function Get-PathStats {
    param(
        [string]$Path,
        [string[]]$ExcludeDirs = @(),
        [string[]]$ExcludeFiles = @()
    )
    if (-not (Test-Path -LiteralPath $Path)) {
        return [PSCustomObject]@{ Bytes = [int64]0; Files = 0 }
    }
    $item = Get-Item -LiteralPath $Path
    if (-not $item.PSIsContainer) {
        return [PSCustomObject]@{ Bytes = [int64]$item.Length; Files = 1 }
    }

    [int64]$totalBytes = 0
    [int]$totalFiles = 0
    $normExDirs = $ExcludeDirs | ForEach-Object { $_.ToLowerInvariant() }
    $normExFiles = $ExcludeFiles | ForEach-Object { $_.ToLowerInvariant() }

    Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
        $rel = $_.FullName.Substring($Path.Length).TrimStart('\', '/')
        $parts = $rel -split '[\\/]'
        $skip = $false
        if ($normExDirs.Count -gt 0 -and $parts.Count -gt 1) {
            for ($i = 0; $i -lt ($parts.Count - 1); $i++) {
                if ($normExDirs -contains $parts[$i].ToLowerInvariant()) {
                    $skip = $true
                    break
                }
            }
        }
        if (-not $skip -and ($normExFiles -contains $_.Name.ToLowerInvariant())) {
            $skip = $true
        }
        if (-not $skip) {
            $totalBytes += $_.Length
            $totalFiles += 1
        }
    }
    return [PSCustomObject]@{ Bytes = $totalBytes; Files = $totalFiles }
}

function Invoke-SafeCopy {
    param(
        [string]$Source,
        [string]$Target,
        [string[]]$ExcludeDirs = @(),
        [string[]]$ExcludeFiles = @()
    )
    if (-not (Test-Path -LiteralPath $Source)) {
        return
    }
    $item = Get-Item -LiteralPath $Source
    if (-not $item.PSIsContainer) {
        $targetDir = Split-Path -Path $Target -Parent
        if (-not (Test-Path -LiteralPath $targetDir)) {
            New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        }
        Copy-Item -LiteralPath $Source -Destination $Target -Force
        return
    }

    if (-not (Test-Path -LiteralPath $Target)) {
        New-Item -ItemType Directory -Path $Target -Force | Out-Null
    }

    # Robocopy kopiert extrem schnell & zerstörungsfrei (kein /MIR, kein /MOVE!)
    $rcArgs = @(
        $Source,
        $Target,
        "/E",
        "/R:2",
        "/W:2",
        "/MT:8",
        "/NFL",
        "/NDL",
        "/NJH",
        "/NJS",
        "/NC",
        "/NS"
    )
    if ($ExcludeDirs.Count -gt 0) {
        $rcArgs += "/XD"
        $rcArgs += $ExcludeDirs
    }
    if ($ExcludeFiles.Count -gt 0) {
        $rcArgs += "/XF"
        $rcArgs += $ExcludeFiles
    }

    & robocopy @rcArgs | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "Robocopy-Fehler (ExitCode $LASTEXITCODE) bei: $Source -> $Target"
    }
}

# ==============================================================================
# 1. Export-Plan zusammenstellen (nur unverzichtbare Binaer-Assets)
# ==============================================================================
$ExportEntries = New-Object System.Collections.Generic.List[object]

function Add-ExportEntry {
    param(
        [string]$Label,
        [string]$RelSource,
        [string[]]$ExcludeDirs = @(),
        [string[]]$ExcludeFiles = @()
    )
    $src = Join-Path $RepoRoot $RelSource
    if (-not (Test-Path -LiteralPath $src)) {
        return
    }
    $dst = Join-Path $Destination $RelSource
    $stats = Get-PathStats -Path $src -ExcludeDirs $ExcludeDirs -ExcludeFiles $ExcludeFiles
    if ($stats.Files -eq 0) {
        return
    }
    $ExportEntries.Add([PSCustomObject]@{
        Label        = $Label
        RelSource    = $RelSource
        Source       = $src
        Target       = $dst
        ExcludeDirs  = $ExcludeDirs
        ExcludeFiles = $ExcludeFiles
        Bytes        = $stats.Bytes
        Files        = $stats.Files
    })
}

# --- A) Blender Master-Szenen & Rig/Mixamo-Assets ---
Add-ExportEntry -Label "Blender Master Rig + 29 Hairs" -RelSource "blender\player.blend"
Add-ExportEntry -Label "Blender Stadium Field"         -RelSource "blender\field.blend"
Add-ExportEntry -Label "Mixamo FBX Quellen"            -RelSource "blender\mixamo_fbx"
if ($IncludeBlenderBackup) {
    Add-ExportEntry -Label "Blender Pre-Mixamo Backup" -RelSource "blender\player_pre_mixamo_backup.blend"
}

# --- B) SSOT Club-Heads & Spieler-Rohbilder (leagues/<league>/<club>/assets/{heads,raw}) ---
$LeaguesRoot = Join-Path $RepoRoot "leagues"
if (Test-Path -LiteralPath $LeaguesRoot) {
    Get-ChildItem -LiteralPath $LeaguesRoot -Directory | ForEach-Object {
        $leagueName = $_.Name
        Get-ChildItem -LiteralPath $_.FullName -Directory | ForEach-Object {
            $clubName = $_.Name
            $relHeads = Join-Path "leagues" (Join-Path $leagueName (Join-Path $clubName "assets\heads"))
            $relRaw   = Join-Path "leagues" (Join-Path $leagueName (Join-Path $clubName "assets\raw"))
            Add-ExportEntry -Label "SSOT Heads ($clubName)" -RelSource $relHeads
            Add-ExportEntry -Label "SSOT Raw ($clubName)"   -RelSource $relRaw
        }
    }
}

# --- C) Unverzichtbare Shared-Assets (ohne actions/, ohne heads/-Duplikat, ohne ui/broadcast_pack/cache/) ---
$CoreAssetDirs = @(
    @{ Label = "Stadion-Hintergruende";   Rel = "assets\backgrounds" },
    @{ Label = "SFX Audio";               Rel = "assets\sfx" },
    @{ Label = "Props (Ball etc.)";       Rel = "assets\props" },
    @{ Label = "Kit-Bibliothek";          Rel = "assets\kits" },
    @{ Label = "Audio / Musik";           Rel = "assets\audio" },
    @{ Label = "ML Face-Landmarker";      Rel = "assets\models" },
    @{ Label = "Stylized Club Badges";    Rel = "assets\badges" },
    @{ Label = "Club Logos";              Rel = "assets\clubs" },
    @{ Label = "Broadcast Overlays";      Rel = "assets\overlay" },
    @{ Label = "Trikot-Nummern";          Rel = "assets\numbers" },
    @{ Label = "Wetter-Overlays";         Rel = "assets\weather" },
    @{ Label = "Fonts";                   Rel = "assets\fonts" }
)
foreach ($entry in $CoreAssetDirs) {
    Add-ExportEntry -Label $entry.Label -RelSource $entry.Rel
}

Add-ExportEntry -Label "Goal Texture"         -RelSource "assets\goal.png"
Add-ExportEntry -Label "Empty Alpha Texture"  -RelSource "assets\empty.png"
Add-ExportEntry -Label "Hair Picker Thumbs"   -RelSource "assets\ui\hair_thumbs"
Add-ExportEntry -Label "Hair Catalog Grid"    -RelSource "assets\ui\hair_catalog_grid.png"
Add-ExportEntry -Label "Broadcast UI Pack (ohne Cache)" -RelSource "assets\ui\broadcast_pack" -ExcludeDirs @("cache")

# --- D) Optional: Bereits fertig vorgerenderte Action-Sprites ---
if ($IncludeRenderedActions) {
    Add-ExportEntry -Label "OPTIONAL: Vorgerenderte Actions" -RelSource "assets\actions"
}

# ==============================================================================
# 2. Zusammenfassung & Gesamtgroesse VOR dem Start anzeigen
# ==============================================================================
[int64]$GrandTotalBytes = 0
[int]$GrandTotalFiles = 0
foreach ($e in $ExportEntries) {
    $GrandTotalBytes += $e.Bytes
    $GrandTotalFiles += $e.Files
}
$GrandTotalMB = [math]::Round($GrandTotalBytes / 1MB, 2)
$GrandTotalGB = [math]::Round($GrandTotalBytes / 1GB, 2)

Write-Host ""
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "  OVERTURBO GOOGLE-DRIVE EXPORT-PLAN (KOPIEREN, NICHT VERSCHIEBEN)" -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "  Quelle:  $RepoRoot"
Write-Host "  Ziel:    $Destination"
Write-Host "  Optionen: IncludeRenderedActions=$($IncludeRenderedActions.IsPresent) | IncludeBlenderBackup=$($IncludeBlenderBackup.IsPresent)"
Write-Host "------------------------------------------------------------------------------"

# Kompakte Gruppierung fuer uebersichtliche Anzeige (SSOT Heads/Raw zusammengefasst)
$ssotHeadsBytes = ($ExportEntries | Where-Object { $_.RelSource -like "*\assets\heads" } | Measure-Object -Property Bytes -Sum).Sum
$ssotHeadsFiles = ($ExportEntries | Where-Object { $_.RelSource -like "*\assets\heads" } | Measure-Object -Property Files -Sum).Sum
$ssotRawBytes   = ($ExportEntries | Where-Object { $_.RelSource -like "*\assets\raw" }   | Measure-Object -Property Bytes -Sum).Sum
$ssotRawFiles   = ($ExportEntries | Where-Object { $_.RelSource -like "*\assets\raw" }   | Measure-Object -Property Files -Sum).Sum

$DisplayRows = New-Object System.Collections.Generic.List[object]
foreach ($e in $ExportEntries) {
    if ($e.RelSource -like "*\assets\heads" -or $e.RelSource -like "*\assets\raw") {
        continue
    }
    $DisplayRows.Add([PSCustomObject]@{
        Kategorie = $e.Label
        Pfad      = $e.RelSource
        Dateien   = $e.Files
        MB        = [math]::Round($e.Bytes / 1MB, 2)
    })
}
if ($ssotHeadsFiles -gt 0) {
    $DisplayRows.Add([PSCustomObject]@{
        Kategorie = "SSOT Club-Heads (alle Clubs)"
        Pfad      = "leagues\*\*\assets\heads"
        Dateien   = $ssotHeadsFiles
        MB        = [math]::Round($ssotHeadsBytes / 1MB, 2)
    })
}
if ($ssotRawFiles -gt 0) {
    $DisplayRows.Add([PSCustomObject]@{
        Kategorie = "SSOT Rohbilder (alle Clubs)"
        Pfad      = "leagues\*\*\assets\raw"
        Dateien   = $ssotRawFiles
        MB        = [math]::Round($ssotRawBytes / 1MB, 2)
    })
}

$DisplayRows | Sort-Object -Property MB -Descending | Format-Table -AutoSize

Write-Host "------------------------------------------------------------------------------"
Write-Host ("  GESAMT-PAYLOAD: {0:N2} MB ({1:N2} GB) in {2:N0} Dateien" -f $GrandTotalMB, $GrandTotalGB, $GrandTotalFiles) -ForegroundColor Yellow
Write-Host "  NICHT enthalten: .venv, __pycache__, scratch, output, cache, broadcast_pack/cache, Legacy assets/heads" -ForegroundColor DarkGray
Write-Host "==============================================================================" -ForegroundColor Cyan

if ($DryRun) {
    Write-Host "`n[DRY-RUN] Keine Dateien kopiert." -ForegroundColor Green
    exit 0
}

if (-not $Force) {
    $answer = Read-Host "`nExport nach '$Destination' jetzt starten (kopieren, Originale bleiben unberuehrt)? [j/N]"
    if ($answer -notin @("j", "J", "y", "Y", "ja", "JA")) {
        Write-Host "Abgebrochen. Es wurden keine Dateien kopiert." -ForegroundColor Yellow
        exit 0
    }
}

# ==============================================================================
# 3. Kopiervorgang ausfuehren
# ==============================================================================
if (-not (Test-Path -LiteralPath $Destination)) {
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
}

$tStart = Get-Date
$done = 0
$totalSteps = $ExportEntries.Count

foreach ($e in $ExportEntries) {
    $done++
    $mb = [math]::Round($e.Bytes / 1MB, 2)
    Write-Host ("[{0}/{1}] Kopiere {2} ({3:N2} MB, {4} Dateien)..." -f $done, $totalSteps, $e.RelSource, $mb, $e.Files)
    Invoke-SafeCopy -Source $e.Source -Target $e.Target -ExcludeDirs $e.ExcludeDirs -ExcludeFiles $e.ExcludeFiles
}

# Manifest-Notiz im Export-Ordner ablegen
$summaryPath = Join-Path $Destination "DRIVE_EXPORT_INFO.txt"
@(
    "OverTurbo Google Drive Asset Export"
    "Erstellt am: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    "Quelle: $RepoRoot"
    "Gesamtgroesse: $GrandTotalMB MB ($GrandTotalGB GB)"
    "Dateien: $GrandTotalFiles"
    "IncludeRenderedActions: $($IncludeRenderedActions.IsPresent)"
    "IncludeBlenderBackup: $($IncludeBlenderBackup.IsPresent)"
) | Set-Content -LiteralPath $summaryPath -Encoding UTF8

$elapsed = [math]::Round(((Get-Date) - $tStart).TotalSeconds, 1)
Write-Host ""
Write-Host "==============================================================================" -ForegroundColor Green
Write-Host "  EXPORT ERFOLGREICH ABGESCHLOSSEN in ${elapsed}s!" -ForegroundColor Green
Write-Host "  Staging-Ordner bereit fuer Google Drive Upload: $Destination" -ForegroundColor Green
Write-Host "==============================================================================" -ForegroundColor Green
