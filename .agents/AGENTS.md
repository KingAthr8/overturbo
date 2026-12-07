# Keeper Freeze Rule
Für alle zukünftigen Choreographien und Resolver: Der Torwart muss am Ende immer exakt im letzten Frame der Catch-Action ODER der Folgeaktion einfrieren (via dynamisch geladenem frame_end als start_frame). Während des Freeze-Frames darf es keine Verschiebung auf der X- oder Y-Achse geben (x und y bleiben konstant auf dem Landing-Wert).

# User Directives
- **No Automatic Rendering**: Never run heavy image/video rendering commands automatically (e.g. `worker_composite_layers.py`). Let the user initiate renders manually via their UI workspace.