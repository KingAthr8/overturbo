# Lokaler Club-Sprite-Sync (Quickstart)

Synchronisiert die vor-gerenderten Core-15 Club-Archive (`<club_id>__<kit>.tar`) aus Google Drive (`Overturbo_Output/actions_stylized_archives`) per `rclone` + nativem Windows `tar.exe` direkt nach `C:\overturbo\assets\actions_stylized`.

## Ersteinrichtung (3 Schritte)

### 1. Windows Defender-Ausnahme setzen (Admin-PowerShell)
Verhindert, dass der Echtzeit-Virenscanner beim Entpacken von 3,6+ Mio. `.webp`-Sprites massiv ausbremst:

```powershell
Add-MpPreference -ExclusionPath 'C:\overturbo\assets\actions_stylized'
```

### 2. `rclone` installieren & einmalig mit Google Drive verbinden
```powershell
winget install Rclone.Rclone
rclone config
```
Bei `rclone config`:
- `n` (New remote) → Name: **`gdrive`**
- Storage-Typ: **`drive`** (Google Drive)
- Restliche Felder mit Enter (Default) bestätigen und einmal im Browser per Google-Login autorisieren.

### 3. Dry-Run testen & Voll-Sync starten
```powershell
# 1. Trockenlauf: zeigt nur an, welche Archive neu/geändert sind (kein Download)
.\scripts\sync_clubs.ps1 -DryRun

# 2. Bereits lokal vorhandene Klubs (z. B. Bayern, Leverkusen, Werder, HSV) ins Manifest aufnehmen
.\scripts\sync_clubs.ps1 -SeedExisting -DryRun
.\scripts\sync_clubs.ps1 -SeedExisting

# 3. Voll-Sync aller fehlenden/aktualisierten Archive starten
.\scripts\sync_clubs.ps1
```

## Weitere nützliche Optionen

- **Nur bestimmte Klubs laden:**
  ```powershell
  .\scripts\sync_clubs.ps1 -Clubs fc_augsburg,koeln
  ```
- **Neu-Download erzwingen (Manifest & lokale Ordner ignorieren):**
  ```powershell
  .\scripts\sync_clubs.ps1 -Clubs bayern_muenchen -Force
  ```
- **Anderen Remote-Pfad angeben:**
  ```powershell
  .\scripts\sync_clubs.ps1 -Remote "gdrive:Overturbo_Output/actions_stylized_archives"
  ```

## Archiv-Hygiene & Multi-Part-Archive

- Das lokale Asset-Archiv umfasst grob **3,6+ Mio. `.webp`-Sprites** als Richtwert; Archive stets auf verschachtelte Ordner, `.ipynb_checkpoints` und `._*` prüfen.
- `vfb_stuttgart__away.tar` und `vfb_stuttgart__away_part2.tar` müssen lokal zusammengeführt und anschließend auf **44/44 Actions** sowie vollständige Frame-Sätze je 14 Spieler geprüft werden.
- Das ältere `bayer_leverkusen__away.tar` in Drive kann noch den alten verschachtelten Stand enthalten. Lokal wurde der Kader bei `bade` am `2026-12-21` bereinigt: `scissor_kick_r/scissor_kick_l` wurde eine Ebene hochgeschoben und `.ipynb_checkpoints` entfernt; alle 8 `CAM_*` mit je 90 WebPs bleiben intakt.
