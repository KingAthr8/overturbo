OverTurbo Custom Stadium Audio Slot (assets/audio/custom/)
==========================================================

Lege hier eigene, hochwertige Stadion- und SFX-Samples als `.wav` oder `.mp3` ab.
Die Engine prueft diesen Ordner AUTOMATISCH VOR den synthetischen Fallback-Sounds
in `assets/sfx/`. Solange eine Datei hier nicht vorhanden ist, greift nahtlos
der bestehende Synth-Fallback.

WICHTIG (Ueberschreib-Schutz):
`generate_synthetic_sfx_assets()` schreibt ausschliesslich nach `assets/sfx/` und
wird Dateien in `assets/audio/custom/` NIEMALS ueberschreiben, aendern oder loeschen.

Unterstuetzte Dateinamen (jeweils `.wav` oder `.mp3`, `.wav` hat Vorrang):
---------------------------------------------------------------------------
1. whistle.wav / whistle.mp3             -> Schiedsrichter-Pfeife (Freistoss, Elfmeter, Ecke)
2. kick_power.wav / kick_power.mp3       -> Satter Torschuss / Kopfball-Abschluss
3. kick_pass.wav / kick_pass.mp3         -> Pass / Ballkontakt / Chip / Tap-In
4. net_swish.wav / net_swish.mp3         -> Ball schlaegt ins Tornetz ein
5. post_hit.wav / post_hit.mp3           -> Pfosten- / Lattentreffer (Metall-Ping)
6. crowd_goal.wav / crowd_goal.mp3             -> Stadion-Torjubel / Aufschrei nach dem Tor
7. crowd_sigh.wav / crowd_sigh.mp3             -> Kollektives Raunen / Aufstoehnen bei Fehlschuss oder Parade
8. crowd_ambient.wav / crowd_ambient.mp3       -> Stadion-Grundatmosphaere (wird nahtlos geloopt)
9. transition_whoosh.wav / transition_whoosh.mp3 -> Broadcast-Wipe / Szenenwechsel-Whoosh
10. gk_catch.wav / gk_catch.mp3                -> Torwart-Fanggeraeusch (Handschuh-Dumpf)
11. gk_deflect.wav / gk_deflect.mp3            -> Torwart-Parade / Abklatschen

Hinweis zum Audio-Mix:
Alle Custom-Samples werden beim FFmpeg-Mix automatisch auf 44.1 kHz Stereo resampled,
an die konfigurierten SFX-/Ambient-Pegel angepasst, bei Loops sanft ein-/ausgeblendet
und ueber einen Peak-Limiter (`alimiter=limit=0.92`) gegen Uebersteuerung geschuetzt.
