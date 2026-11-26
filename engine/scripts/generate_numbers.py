from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import os

# NEUER Ordner für die schwarzen Nummern, damit die weißen erhalten bleiben!
output_dir = str(Path(__file__).resolve().parents[2] / "assets" / "numbers_black")
os.makedirs(output_dir, exist_ok=True)

# BildgrÃ¶ÃŸe beibehalten
img_size = (512, 512)

# Pfad zu deiner Roboto-Schriftart (ggf. Laufwerksbuchstaben anpassen)
font_path = "C:/tools/google_fonts/roboto/Roboto-VariableFont_wdth,wght.ttf"

try:
    font = ImageFont.truetype(font_path, 350) 
except IOError:
    print(f"Font unter '{font_path}' nicht gefunden. Bitte den Pfad Ã¼berprÃ¼fen!")
    font = ImageFont.load_default() 

for i in range(1, 100):
    # Transparentes Bild erstellen (RGBA)
    img = Image.new('RGBA', img_size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    
    text = str(i)
    
    # Text exakt zentriert auf das Bild zeichnen - HIER JETZT IN SCHWARZ (0, 0, 0)
    draw.text((256, 256), text, fill=(0, 0, 0, 255), font=font, anchor="mm")
    
    # Als PNG abspeichern (1.png, 2.png, ..., 99.png)
    img.save(os.path.join(output_dir, f"{i}.png"))

print("Alle schwarzen Trikotnummern (1-99) wurden erfolgreich generiert!")