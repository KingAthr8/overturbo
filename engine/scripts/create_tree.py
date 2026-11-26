import os

def generate_tree(startpath, output_file):
    # Diese Ordner ignorieren wir, damit die Liste sauber und lesbar bleibt
    ignore_dirs = {'.venv', '.git', '__pycache__', '.vscode', '.agents'}

    with open(output_file, 'w', encoding='utf-8') as f:
        for root, dirs, files in os.walk(startpath):
            # Ignorierte Ordner aus der aktuellen Suche entfernen
            dirs[:] = [d for d in dirs if d not in ignore_dirs]

            # EinrÃ¼ckungen berechnen, damit es wie ein echter Baum aussieht
            level = root.replace(startpath, '').count(os.sep)
            indent = ' ' * 4 * level
            f.write(f'{indent}{os.path.basename(root)}/\n')
            
            subindent = ' ' * 4 * (level + 1)
            for file in files:
                f.write(f'{subindent}{file}\n')

if __name__ == '__main__':
    from pathlib import Path
    current_dir = str(Path(__file__).resolve().parents[2])
    
    # Speichert das Ergebnis in einer neuen Textdatei
    output_filename = 'struktur_komplett.txt'
    
    # Hier wird der eigentliche Prozess gestartet
    generate_tree(current_dir, output_filename)
    
    print(f"Fertig! Die Ãœbersicht wurde in '{output_filename}' gespeichert.")