import bpy
import json
import os
from pathlib import Path

def hex_to_rgba(hex_str):
    """Konvertiert einen HEX String (#RRGGBB oder #RRGGBBAA) in ein Blender RGBA Tuple."""
    hex_str = hex_str.lstrip('#')
    if len(hex_str) == 6:
        r, g, b = tuple(int(hex_str[i:i+2], 16) / 255.0 for i in (0, 2, 4))
        return (r, g, b, 1.0)
    elif len(hex_str) == 8:
        r, g, b, a = tuple(int(hex_str[i:i+2], 16) / 255.0 for i in (0, 2, 4, 6))
        return (r, g, b, a)
    return (1.0, 1.0, 1.0, 1.0)

def set_base_color(material_name, rgba):
    """Setzt die Base Color eines Principled BSDF Materials."""
    mat = bpy.data.materials.get(material_name)
    if mat and mat.use_nodes:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = rgba
            print(f"  -> [OK] Set {material_name} Base Color to {rgba}")
        else:
            print(f"  -> [WARN] No Principled BSDF in {material_name}")
    else:
        print(f"  -> [WARN] Material {material_name} not found or uses no nodes.")

def assemble_heads():
    repo_root = Path(__file__).resolve().parents[2]
    factory_dir = repo_root / "assets" / "factory"
    library_dir = repo_root / "assets" / "library" / "heads"
    players_cfg_dir = repo_root / "config" / "players"
    
    library_dir.mkdir(parents=True, exist_ok=True)
    
    # Suche alle .obj Dateien im factory Ordner (rekursiv)
    obj_files = list(factory_dir.rglob("*.obj"))
    
    print(f"\n==========================================")
    print(f"Starte Auto-Assembler für {len(obj_files)} gefundene Gesichter...")
    print(f"==========================================\n")
    
    for obj_path in obj_files:
        player_name = obj_path.stem
        print(f"--- Assembling: {player_name} ---")
        
        player_dir = obj_path.parent
        jpg_path = player_dir / f"{player_name}.jpg"
        json_path = players_cfg_dir / f"{player_name}.json"
        
        # 1. Lade JSON Config
        if not json_path.exists() or not jpg_path.exists():
            print(f"  -> [SKIP] Fehlende Dateien (Config oder JPG) für {player_name}.")
            continue
            
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                p_data = json.load(f)
        except Exception as e:
            print(f"  -> [ERROR] JSON Parse Fehler bei {player_name}: {e}")
            continue
            
        # 2. Lade JPG Textur
        mat_mask = bpy.data.materials.get("HRN_Master_MASK")
        if not mat_mask or not mat_mask.use_nodes:
            print("  -> [ERROR] Material HRN_Master_MASK nicht gefunden!")
            continue
            
        # Suche explizit nach dem Node "Bildtexturen", "Bildtextur" oder "Image Texture"
        tex_node = mat_mask.node_tree.nodes.get("Bildtexturen")
        if not tex_node:
            tex_node = mat_mask.node_tree.nodes.get("Bildtextur")
        if not tex_node:
            tex_node = mat_mask.node_tree.nodes.get("Image Texture")
            
        if tex_node and tex_node.type == 'TEX_IMAGE':
            try:
                new_img = bpy.data.images.load(filepath=str(jpg_path), check_existing=False)
                tex_node.image = new_img
                print(f"  -> [OK] Textur geladen (Cache ignoriert): {jpg_path.name}")
            except Exception as e:
                print(f"  -> [ERROR] Konnte JPG nicht laden: {e}")
                continue
        else:
            print("  -> [WARN] TEX_IMAGE Node fehlt im HRN_Master_MASK Material!")
            
        # 3. Importiere neues OBJ
        bpy.ops.object.select_all(action='DESELECT')
        try:
            bpy.ops.wm.obj_import(filepath=str(obj_path))
            print("  -> [OK] OBJ importiert (Blender 4.0+ API).")
        except AttributeError:
            bpy.ops.import_scene.obj(filepath=str(obj_path))
            print("  -> [OK] OBJ importiert (Legacy API).")
            
        imported_objs = bpy.context.selected_objects
        if not imported_objs:
            print("  -> [ERROR] Import fehlgeschlagen oder nichts selektiert.")
            continue
        new_face_obj = imported_objs[0]
        
        # 4. Der geniale Anchor-Ansatz!
        anchor = bpy.data.objects.get("mask_anchor")
        if not anchor:
            anchor = bpy.data.objects.get("Mask_Anchor")
        if not anchor:
            print("  -> [ERROR] Bitte erstelle ein Empty namens 'mask_anchor' in der Szene!")
            continue
            
        # Parenten an den Anchor (behält die lokalen Import-Rotationen bei, übernimmt aber Position/Skalierung des Anchors)
        new_face_obj.parent = anchor
        new_face_obj.matrix_parent_inverse = anchor.matrix_world.inverted()
        
        # WICHTIG: Die Modifier-Logik
        # Wir kopieren die perfekten Modifier (Shrinkwrap etc.) exakt von deinem HRN_Placeholder!
        old_placeholder = bpy.data.objects.get("HRN_Placeholder")
        if old_placeholder:
            bpy.ops.object.select_all(action='DESELECT')
            new_face_obj.select_set(True)
            old_placeholder.select_set(True)
            bpy.context.view_layer.objects.active = old_placeholder
            bpy.ops.object.make_links_data(type='MODIFIERS')
            print("  -> [OK] Maske an Anchor gehängt und Modifier vom Placeholder kopiert.")
        else:
            print("  -> [WARN] HRN_Placeholder nicht gefunden, Modifier konnten nicht kopiert werden!")
        
        # 5. Material sicherstellen
        new_face_obj.data.materials.clear()
        new_face_obj.data.materials.append(mat_mask)
        
        # Lösche nervige leere Collections (Ebenen), die der OBJ-Importer anlegt
        for coll in list(bpy.data.collections):
            if not coll.objects and not coll.children and coll.name not in ["HRN", "Collection"]:
                bpy.data.collections.remove(coll)
        
        # WICHTIG: Blender updaten
        bpy.context.view_layer.update()
        
        # 6. Hex zu RGBA
        skin_dict = p_data.get("skin", {})
        set_base_color("base_skin", hex_to_rgba(skin_dict.get("tint_hex", "#FFFFFF")))
        
        hair_dict = p_data.get("hair", {})
        hair_type = hair_dict.get("type", "hair_01")
        set_base_color("hair_color", hex_to_rgba(hair_dict.get("tint_hex", "#3B2818")))
        
        # 7. EXPORT
        bpy.ops.object.select_all(action='DESELECT')
        
        base_head = bpy.data.objects.get("base_head")
        hair_obj = bpy.data.objects.get(hair_type)
        
        export_objs = [base_head, new_face_obj, hair_obj]
        for obj in export_objs:
            if obj:
                obj.select_set(True)
            else:
                print(f"  -> [WARN] Objekt für den Export fehlt!")
                
        export_path = library_dir / f"{player_name}_head.glb"
        
        try:
            bpy.ops.export_scene.gltf(
                filepath=str(export_path),
                use_selection=True,
                export_format='GLB'
            )
            print(f"  -> [SUCCESS] Kopf erfolgreich gebacken: {export_path.name}")
        except Exception as e:
            print(f"  -> [ERROR] Fehler beim Export: {e}")
            
        # Aufräumen: Lösche das importierte Gesicht, damit die Szene sauber bleibt!
        bpy.data.objects.remove(new_face_obj, do_unlink=True)
            

    print(f"\n==========================================")
    print("Alle Köpfe abgearbeitet!")
    print(f"==========================================\n")

if __name__ == "__main__":
    assemble_heads()
