# pond.py — a 32-second ASCII animation of the Minecraft garden.
# Replace the original koi-pond scene with this file for the garden reel.
# Keep garden.png and music.mp3 beside pond.py and film.py.

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

PW, PH = 1080, 1200
CW, CH = 9, 12
COLS, ROWS = PW // CW, PH // CH
LOOP, FPS = 32.0, 30
TAU = 2.0 * math.pi
FONT = "C:/Windows/Fonts/consola.ttf" if os.path.exists("C:/Windows/Fonts/consola.ttf") else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
SOURCE = "garden.png"

# Character density: darker cells use lighter glyphs; bright detail uses denser glyphs.
GLYPHS = " .,:;irsXA253hMHGS#9B&@"
FONT_OBJ = ImageFont.truetype(FONT, 11)

def light(t):
    """A slow daylight pulse that warms and brightens the garden."""
    p = TAU * (t % LOOP) / LOOP
    return 0.82 + 0.18 * (0.5 + 0.5 * math.sin(p - 0.8))

def dapple(x, y, t):
    """Moving patches of sunlight filtering through the leaves."""
    p = TAU * t / LOOP
    return 0.5 + 0.5 * np.sin(0.035 * x + 1.8 * np.sin(0.025 * y + p) + 0.7 * np.sin(p * 1.7))

def mist(t):
    """A faint, slowly drifting haze in the sunlit background."""
    return 0.5 + 0.5 * math.sin(TAU * t / LOOP + 0.6)

def shadows(t):
    """Slow movement of soft foliage shadows."""
    return 0.5 + 0.5 * math.sin(TAU * t / LOOP - 1.1)

def swim(t):
    """The gentle camera drift that makes the still garden feel alive."""
    p = TAU * t / LOOP
    return 1.018 + 0.012 * math.sin(p)

def sparkle(x, y, t):
    """A subtle shimmer on the water and bright flower highlights."""
    return 0.5 + 0.5 * math.sin(2.1 * t + 0.035 * x + 0.027 * y)

def pixels(image):
    """Convert a colour image into a grid of coloured character cells."""
    small = image.resize((COLS, ROWS), Image.Resampling.LANCZOS).convert("RGB")
    arr = np.asarray(small, dtype=np.float32)
    lum = arr[..., 0] * 0.2126 + arr[..., 1] * 0.7152 + arr[..., 2] * 0.0722
    # Slightly increase contrast so leaves, flowers and water remain distinct.
    level = np.clip((lum - 18.0) / 225.0, 0.0, 0.999)
    idx = (level * (len(GLYPHS) - 1)).astype(np.int32)
    return arr, idx

def make_glyph_masks():
    """Pre-render each character once; frames then use fast array compositing."""
    masks = []
    for ch in GLYPHS:
        tile = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(tile).text((0, -1), ch, font=FONT_OBJ, fill=255, stroke_width=0)
        masks.append(np.asarray(tile, dtype=np.uint8))
    return np.stack(masks, axis=0)

GLYPH_MASKS = make_glyph_masks()

def render_ascii(arr, idx, t):
    """Paint the coloured character grid quickly, with living sunlight."""
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    sun = dapple(xx, yy, t)
    exposure = (1.02 + 0.16 * sun * light(t))[..., None]
    colours = np.clip(arr * exposure, 0, 255).astype(np.uint8)

    # Expand the pre-rendered glyph masks into a full-resolution alpha map.
    alpha = GLYPH_MASKS[idx].transpose(0, 2, 1, 3).reshape(PH, PW).astype(np.float32)[..., None] / 255.0
    colour_pixels = np.repeat(np.repeat(colours, CH, axis=0), CW, axis=1).astype(np.float32)
    background = np.zeros((PH, PW, 3), dtype=np.float32)
    background[:] = (8, 13, 12)
    out = np.clip(colour_pixels * alpha + background * (1.0 - alpha), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")

class Pond:
    """Scene renderer compatible with the original film.py interface."""

    def __init__(self, warm=LOOP):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), SOURCE)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {SOURCE}. Put your uploaded Minecraft garden image beside pond.py "
                f"and name it {SOURCE}."
            )
        self.source = Image.open(path).convert("RGB")
        self.warm = warm
        self.info = {"clock": 17.5, "name": "sunlit garden", "rings": 0, "chars": COLS * ROWS}

        # Build a portrait composition without cropping away the landscape image.
        scale = max(PW / self.source.width, PH / self.source.height)
        cover = self.source.resize((int(self.source.width * scale), int(self.source.height * scale)), Image.Resampling.LANCZOS)
        left = (cover.width - PW) // 2
        top = (cover.height - PH) // 2
        backdrop = cover.crop((left, top, left + PW, top + PH)).filter(ImageFilter.GaussianBlur(34))
        backdrop = ImageEnhance.Brightness(backdrop).enhance(0.38)
        backdrop = ImageEnhance.Color(backdrop).enhance(0.85)

        fit_scale = min(PW / self.source.width, PH / self.source.height)
        fw, fh = int(self.source.width * fit_scale), int(self.source.height * fit_scale)
        self.foreground = self.source.resize((fw, fh), Image.Resampling.LANCZOS)
        self.base = backdrop.convert("RGBA")
        self.base.alpha_composite(self.foreground.convert("RGBA"), ((PW - fw) // 2, (PH - fh) // 2))
        self.base = self.base.convert("RGB")

        # A warm, soft grade like late-afternoon sunlight.
        tint = Image.new("RGBA", (PW, PH), (255, 186, 105, 16))
        self.base = Image.alpha_composite(self.base.convert("RGBA"), tint).convert("RGB")

        rng = np.random.default_rng(27)
        self.motes = [
            (float(rng.uniform(0, PW)), float(rng.uniform(0, PH)),
             float(rng.uniform(8, 28)), float(rng.uniform(1.2, 3.0)),
             float(rng.uniform(0, TAU)))
            for _ in range(48)
        ]
        self.petal_seeds = [
            (float(rng.uniform(0, PW)), float(rng.uniform(-PH, PH)),
             float(rng.uniform(12, 32)), float(rng.uniform(0, TAU)))
            for _ in range(24)
        ]

    def frame(self, t):
        """Return (PIL image, status text), matching the old pond.Pond().frame(t)."""
        t = float(t) % self.warm
        z = swim(t)
        nw, nh = int(PW * z), int(PH * z)
        zoomed = self.base.resize((nw, nh), Image.Resampling.LANCZOS)
        dx = max(0, min(nw - PW, int((nw - PW) * (0.5 + 0.12 * math.sin(TAU * t / LOOP)))))
        dy = max(0, min(nh - PH, int((nh - PH) * (0.5 + 0.12 * math.cos(TAU * t / LOOP)))))
        scene = zoomed.crop((dx, dy, dx + PW, dy + PH))

        # Sunbeams and soft dappled highlights drift very gently.
        glow = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        pulse = light(t)
        gd.ellipse((120, -180, 620, 420), fill=(255, 224, 142, int(18 * pulse)))
        gd.ellipse((380, 220, 880, 760), fill=(255, 205, 105, int(8 * pulse)))
        glow = glow.filter(ImageFilter.GaussianBlur(75))
        scene = Image.alpha_composite(scene.convert("RGBA"), glow)

        # Floating pollen / firefly-like particles, drifting through the light.
        particles = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
        pd = ImageDraw.Draw(particles)
        for x0, y0, speed, size, phase in self.motes:
            x = (x0 + math.sin(t * 0.28 + phase) * 24) % PW
            y = (y0 - t * speed) % PH
            b = 0.35 + 0.65 * sparkle(x, y, t + phase)
            r = size * (0.55 + b * 0.45)
            pd.ellipse((x-r, y-r, x+r, y+r), fill=(255, 221, 133, int(55 + 125*b)))
        # A few tiny petals float across the foreground.
        for x0, y0, speed, phase in self.petal_seeds:
            x = (x0 + math.sin(t * 0.45 + phase) * 28) % PW
            y = (y0 + t * speed) % PH
            r = 3.0
            pd.ellipse((x-r, y-r*0.55, x+r, y+r*0.55), fill=(255, 190, 177, 125))
        particles = particles.filter(ImageFilter.GaussianBlur(1.2))
        scene = Image.alpha_composite(scene, particles)

        rgb = scene.convert("RGB")
        arr, idx = pixels(rgb)
        result = render_ascii(arr, idx, t)

        # Keep the animation's glow and contrast cinematic.
        result = ImageEnhance.Contrast(result).enhance(1.12)
        self.info = {
            "clock": 17.5 + 0.5 * math.sin(TAU * t / LOOP),
            "name": "golden garden",
            "rings": int(8 + 5 * sparkle(250, 500, t)),
            "chars": int((idx > 0).sum()),
        }
        status = f"golden garden · sunlight {light(t):.2f} · {self.info['chars']} chars"
        return result, status

if __name__ == "__main__":
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
    image, status = Pond().frame(seconds)
    output = sys.argv[1] if len(sys.argv) > 1 else "garden_preview.png"
    image.save(output)
    print(status)
