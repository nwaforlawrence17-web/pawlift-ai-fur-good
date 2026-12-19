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
        draw.ellipse([48, 92, 114, 218], fill=ear_color)
        draw.ellipse([206, 92, 272, 218], fill=ear_color)
    else:
        # Tall sleek pointed cat ears tilted slightly outward
        draw.polygon([(80, 134), (72, 34), (140, 96)], fill=ear_color)
        draw.polygon([(240, 134), (248, 34), (180, 96)], fill=ear_color)
        draw.polygon([(92, 120), (88, 54), (130, 96)], fill=(244, 180, 190))
        draw.polygon([(228, 120), (232, 54), (190, 96)], fill=(244, 180, 190))

    # Shoulders & head
    draw.ellipse([90, 206, 230, 314], fill=coat)
    if species == 1:
        draw.ellipse([78, 78, 242, 238], fill=coat)
        # Lighter dog muzzle
        draw.ellipse([114, 152, 206, 220], fill=muzzle)
    else:
        # Slightly wider tapered feline face
        draw.ellipse([74, 86, 246, 230], fill=coat)
        draw.polygon([(92, 184), (160, 236), (228, 184), (206, 156), (114, 156)], fill=coat)
        # Subtle tabby forehead stripes
        stripe_color = tuple(max(20, c - 42) for c in coat)
        draw.line([(160, 94), (160, 118)], fill=stripe_color, width=5)
        draw.line([(138, 99), (146, 121)], fill=stripe_color, width=4)
        draw.line([(182, 99), (174, 121)], fill=stripe_color, width=4)
        # Soft cat chin/whisker pads
        draw.ellipse([126, 168, 162, 198], fill=muzzle)
        draw.ellipse([158, 168, 194, 198], fill=muzzle)

    # Clear bright eyes
    if species == 1:
        for ex in (122, 184):
            draw.ellipse([ex, 124, ex + 22, 148], fill=(28, 25, 23))
            draw.ellipse([ex + 6, 129, ex + 13, 136], fill=(255, 255, 255))
    else:
        # Expressive almond cat eyes with vertical slit pupils
        iris = (74, 222, 128) if idx % 2 == 0 else (245, 190, 66)
        for ex in (110, 178):
            draw.ellipse([ex, 124, ex + 32, 150], fill=iris, outline=(35, 30, 30), width=2)
            draw.ellipse([ex + 12, 126, ex + 20, 148], fill=(22, 22, 26))
            draw.ellipse([ex + 15, 130, ex + 20, 136], fill=(255, 255, 255))

    # Nose, mouth & whiskers
    if species == 1:
        draw.ellipse([144, 160, 176, 182], fill=(35, 30, 30))
        draw.ellipse([152, 164, 160, 170], fill=(120, 115, 115))
        draw.arc([136, 178, 184, 202], start=15, end=165, fill=(60, 45, 40), width=3)
        # Cute little pink dog tongue peeking out
        draw.pieslice([150, 192, 170, 214], start=0, end=180, fill=(244, 114, 130))
    else:
        # Small pink cat triangle nose + delicate "w" mouth
        draw.polygon([(151, 164), (169, 164), (160, 176)], fill=(235, 120, 142))
        draw.line([(160, 176), (160, 183)], fill=(65, 45, 42), width=2)
        draw.arc([142, 176, 160, 192], start=15, end=170, fill=(65, 45, 42), width=3)
        draw.arc([160, 176, 178, 192], start=10, end=165, fill=(65, 45, 42), width=3)
        # Crisp cat whiskers (3 per cheek)
        whisker = (255, 252, 246)
        for wy_off, dy in ((-4, -8), (4, 0), (12, 8)):
            draw.line([(132, 178 + wy_off), (68, 174 + wy_off + dy)], fill=whisker, width=3)
            draw.line([(188, 178 + wy_off), (252, 174 + wy_off + dy)], fill=whisker, width=3)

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
