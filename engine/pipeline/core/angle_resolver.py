def resolve_action_angle(action_base: str, start_sx: float, start_sy: float, end_sx: float, end_sy: float) -> str:
    """
    Ermittelt die korrekte Animations-Endung (_r, _l, _up, _down) basierend auf
    der Bewegung auf dem Bildschirm (Screen-Koordinaten).
    Da die Engine die 3D-Metern bereits in Screen-Pixel umrechnet, können wir
    anhand der Pixel-Differenz exakt sagen, in welche Richtung sich der Spieler visuell bewegt.
    """
    dx = end_sx - start_sx
    dy = end_sy - start_sy

    # Wenn kaum Bewegung stattfindet, nutze die Standard-Aktion
    if abs(dx) < 1.0 and abs(dy) < 1.0:
        return action_base

    # Bestimme die dominante Bewegungsachse
    if abs(dx) > abs(dy) * 1.2:
        # Dominant horizontale Bewegung
        if dx > 0:
            suffix = "_r"
        else:
            suffix = "_l"
    else:
        # Dominant vertikale Bewegung
        if dy < 0:
            suffix = "" # Standard (z.B. fast_run) ist oft "away / up" in CAM_back
        else:
            suffix = "_down"

    # Hänge Suffix an, falls es noch nicht existiert (um Doppelungen wie free_kick_r_r zu vermeiden)
    if action_base.endswith(suffix):
        return action_base
    
    if suffix == "":
        return action_base
        
    return f"{action_base}{suffix}"
