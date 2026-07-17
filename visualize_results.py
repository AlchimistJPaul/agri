


from pathlib import Path
import shutil
import re

# =============================
# CONFIG
# =============================

# =============================
# CONFIGURATION
# =============================
input_dir = Path("E:/Multispectral")      # dossier contenant les .tif
output_dir = Path("images_triees")     # dossier de sortie

band_patterns = {
    "R":  re.compile(r"_MS_R($|[-_.])", re.IGNORECASE),
    "G":  re.compile(r"_MS_G($|[-_.])", re.IGNORECASE),
    "B":  re.compile(r"_MS_B($|[-_.])", re.IGNORECASE),
    "RE": re.compile(r"_MS_RE($|[-_.])", re.IGNORECASE),
    "NIR":re.compile(r"_MS_NIR($|[-_.])", re.IGNORECASE),
}

# =============================
# DOSSIERS
# =============================
for band in band_patterns:
    (output_dir / band).mkdir(parents=True, exist_ok=True)

# =============================
# TRI
# =============================
stats = {band: 0 for band in band_patterns}

for img in input_dir.glob("*.TIF","*"):
    name = img.stem

    matched = False
    for band, pattern in band_patterns.items():
        if pattern.search(name):
            shutil.copy(img, output_dir / band / img.name)
            stats[band] += 1
            print(f"✔ {img.name} → {band}")
            matched = True
            break

    if not matched:
        print(f"⚠ Bande inconnue : {img.name}")

# =============================
# RÉSUMÉ
# =============================
print("\n📊 RÉSUMÉ FINAL")
for band, count in stats.items():
    print(f"{band}: {count} fichiers")
