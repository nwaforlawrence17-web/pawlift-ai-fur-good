"""Generate lightweight local synthetic pet portraits in frontend/static/seed/."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

SEED_DIR = Path(__file__).resolve().parent.parent / "frontend" / "static" / "seed"

BG_PALETTES = [
    (254, 243, 199),
    (224, 242, 254),
    (220, 252, 231),
    (252, 231, 243),
    (237, 233, 254),
    (255, 237, 213),
    (241, 245, 249),
    (254, 226, 226),
    (209, 250, 229),
    (224, 231, 255),
]
COAT_PALETTES = [
    (180, 120, 72),
    (75, 65, 60),
    (217, 165, 91),
    (155, 115, 85),
    (210, 115, 55),
    (115, 120, 130),
    (235, 225, 210),
    (120, 82, 56),
    (190, 150, 110),
    (95, 85, 95),
]


def _draw_pet_portrait(species: int, idx: int, out_path: Path) -> None:
    """Draw a friendly stylized dog (species=1) or cat (species=2) portrait."""
    bg = BG_PALETTES[idx % len(BG_PALETTES)]
    coat = COAT_PALETTES[(idx + (3 if species == 2 else 0)) % len(COAT_PALETTES)]
    ear_color = tuple(max(20, c - 35) for c in coat)
    muzzle = tuple(min(250, c + 45) for c in coat)

    img = Image.new("RGB", (320, 320), color=bg)
    draw = ImageDraw.Draw(img)

    # Soft backdrop halo
    draw.ellipse([36, 36, 284, 284], fill=tuple(min(255, c + 12) for c in bg))

    if species == 1:
        # Floppy dog ears
        draw.ellipse([54, 92, 114, 210], fill=ear_color)
        draw.ellipse([206, 92, 266, 210], fill=ear_color)
    else:
        # Pointed cat ears
        draw.polygon([(78, 125), (94, 48), (144, 102)], fill=ear_color)
        draw.polygon([(242, 125), (226, 48), (176, 102)], fill=ear_color)
        draw.polygon([(92, 114), (100, 66), (132, 100)], fill=(244, 180, 190))
        draw.polygon([(228, 114), (220, 66), (188, 100)], fill=(244, 180, 190))

    # Shoulders & head
    draw.ellipse([88, 206, 232, 314], fill=coat)
    draw.ellipse([78, 78, 242, 238], fill=coat)

    # Muzzle
    draw.ellipse([118, 154, 202, 218], fill=muzzle)

    # Clear bright eyes
    for ex in (122, 184):
        draw.ellipse([ex, 124, ex + 22, 148], fill=(28, 25, 23))
        draw.ellipse([ex + 6, 129, ex + 13, 136], fill=(255, 255, 255))

    # Nose & smile
    if species == 1:
        draw.ellipse([146, 162, 174, 182], fill=(35, 30, 30))
    else:
        draw.polygon([(150, 166), (170, 166), (160, 178)], fill=(225, 120, 140))
    draw.arc([140, 178, 180, 200], start=15, end=165, fill=(60, 45, 40), width=3)

    # Collar tag
    collar = (234, 88, 12) if species == 1 else (13, 148, 136)
    draw.rectangle([112, 228, 208, 244], fill=collar)
    draw.ellipse([152, 240, 168, 256], fill=(250, 204, 21))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=88)


def main() -> None:
    for i in range(10):
        _draw_pet_portrait(1, i, SEED_DIR / f"dog-{i + 1:02d}.jpg")
        _draw_pet_portrait(2, i, SEED_DIR / f"cat-{i + 1:02d}.jpg")
    _draw_pet_portrait(1, 4, SEED_DIR / "uploaded-intake.jpg")
    print(f"Generated 21 local seed portraits in {SEED_DIR}")


if __name__ == "__main__":
    main()
