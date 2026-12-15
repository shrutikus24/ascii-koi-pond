# pond.py: a small garden pond seen from above, 32 s, looping. The loop is one day: morning mist, noon
# sun, golden hour, dusk, night, and a short dawn that brings the morning back. Every visible thing is one
# coloured character on a 120 x 100 grid. The character is chosen by what it is drawing: each material has
# its own letters, every edge and stroke takes the glyph that leans the way the shape leans, and brightness
# only picks between the heavier and lighter letters of that one family. The light of the hour decides the
# colours, how many characters the water holds, and the soft tone of the paper under them.
import math, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

PW, PH, CW, CH = 1080, 1200, 9, 12          # the picture, and one character cell, in pixels
COLS, ROWS = PW // CW, PH // CH
ASPECT = CH / CW                            # world units are columns, so a row is 1.33 units tall
LOOP, FPS, DT = 32.0, 30, 1 / 60
TAU = 2 * math.pi
FONT = "C:/Windows/Fonts/consola.ttf"

CHARS = "".join(chr(i) for i in range(32, 127)) + "·°"
GI = {c: i for i, c in enumerate(CHARS)}


def fam(s):
    return np.array([GI[c] for c in s])


# one family of letters per material, lightest first
STILL, WEB = fam(".,`'"), fam(".:")
WHITE, RED, GOLD, SUMI = fam("oO0"), fam("%#@"), fam("sS$"), fam("wWM")
PAD, MOSS, STONE = fam("eaa&"), fam(",;\""), fam(".:;+x#")
MOON = fam("-=0@")

X = np.arange(COLS)[None, :] + 0.5 + np.zeros((ROWS, 1))
Y = (np.arange(ROWS)[:, None] + 0.5) * ASPECT + np.zeros((1, COLS))
WX, WY = float(COLS), ROWS * ASPECT
RNG = np.random.default_rng(29)
HASH = RNG.random((ROWS, COLS))
HASH2 = RNG.random((ROWS, COLS))
ALL = HASH < 2


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def pick(family, level):
    """brightness only chooses inside one material's family"""
    return family[np.clip((np.nan_to_num(level) * len(family)).astype(int), 0, len(family) - 1)]


def stroke(tx, ty, nx=None, ny=None, flat="-"):
    """the glyph that leans like the line: tangent (tx, ty), y down. Given the outward normal as well,
    an upright edge bends into ( or ) and an edge along the bottom of a shape drops to _"""
    if nx is not None:
        tx, ty, nx, ny = np.broadcast_arrays(tx, ty, nx, ny)
    a = np.degrees(np.arctan2(ty, tx)) % 180
    g = np.full(np.shape(a), GI[flat])
    g[(a > 28) & (a <= 74)] = GI["\\"]
    g[(a > 74) & (a < 106)] = GI["|"]
    g[(a >= 106) & (a < 152)] = GI["/"]
    if nx is not None:
        up = (a > 62) & (a < 118)
        g[up & (nx < -0.25)] = GI["("]
        g[up & (nx > 0.25)] = GI[")"]
        g[((a <= 28) | (a >= 152)) & (ny > 0.3)] = GI["_"]
    return g


class Grid:
    """the sheet of characters: a glyph and a colour per cell, and the tone of the paper under it.
    z says what a cell is (0 water, 1 koi, 2 afloat, 3 the bank), e that it shines by itself,
    s how squarely it faces the sun"""

    def __init__(self, paper):
        self.g = np.zeros((ROWS, COLS), int)
        self.c = np.zeros((ROWS, COLS, 3))
        self.b = np.zeros((ROWS, COLS, 3)) + paper
        self.z = np.zeros((ROWS, COLS), int)
        self.e = np.zeros((ROWS, COLS), bool)
        self.s = np.ones((ROWS, COLS))
        self.k = np.ones((ROWS, COLS))                 # thin shadows, kept sharp on the paper
        self.layer = 0

    def put(self, m, glyph, col, glow=False, s=1.0):
        self.g[m] = glyph[m] if np.ndim(glyph) else glyph
        col = np.asarray(col, float)
        self.c[m] = col[m] if col.ndim == 3 else col
        self.z[m], self.e[m] = self.layer, glow
        self.s[m] = s[m] if np.ndim(s) else s

    def dot(self, x, y, ch, col, glow=False, only=None):
        r, c = int(y / ASPECT), int(x)
        if 0 <= r < ROWS and 0 <= c < COLS and x >= 0 and y >= 0 and (only is None or self.z[r, c] == only):
            self.g[r, c], self.c[r, c] = GI[ch], col
            self.z[r, c], self.e[r, c], self.s[r, c] = self.layer, glow, 1.0


# ---------------------------------------------------------------- light
# the day, as five hours of it. Between two hours everything is blended; night is held a little, then a
# short dawn runs into the morning the loop started with
HOURS = (0.07, 0.28, 0.50, 0.66, 0.82, 0.93)
NAMES = ("morning", "noon", "golden hour", "dusk", "night")
DAY = dict(
    # A soft spring day: sakura pink, powder blue, lavender and warm cream.
    clock=(7.0, 11.8, 16.8, 19.0, 22.0),
    paper=((.58, .62, .68), (.62, .70, .74), (.76, .61, .62), (.58, .55, .70), (.16, .19, .29)),
    pool=((.30, .40, .48), (.30, .48, .54), (.54, .34, .42), (.34, .30, .48), (.08, .13, .25)),
    water=((.28, .48, .60), (.25, .52, .64), (.50, .34, .48), (.34, .31, .55), (.15, .25, .43)),
    net=((.82, .91, .96), (.86, .97, 1.0), (1.0, .83, .82), (.84, .80, 1.0), (.55, .68, .91)),
    amb=((.72, .68, .76), (.76, .80, .84), (.82, .66, .68), (.68, .62, .80), (.48, .52, .68)),
    sunc=((.30, .25, .34), (.32, .36, .42), (.48, .30, .30), (.28, .22, .42), (.08, .12, .22)),
    glitc=((1.0, .96, .96), (.94, 1.0, 1.0), (1.0, .88, .83), (.94, .89, 1.0), (.82, .87, 1.0)),
    sun=(0.78, 1.0, 0.88, 0.28, 0.04),
    open=(0.70, 0.45, 0.68, 0.52, 0.08),
    cast=((1.8, 1.6), (.25, .42), (-1.8, 1.5), (-1.6, .6), (.7, .7)),
    caus=(0.30, 0.90, 0.38, 0.08, 0.0),
    glit=(0.18, 0.32, 0.82, 0.12, 0.0),
    dens=(0.54, 0.82, 0.66, 0.48, 0.24),
    sky=((.12, .08, .12), (.04, .08, .12), (.16, .08, .10), (.12, .08, .20), (.02, .03, .08)),
    mist=(0.16, 0.0, 0.0, 0.06, 0.03),
    dew=(0.90, 0.0, 0.0, 0.0, 0.0),
    stars=(0.0, 0.0, 0.0, 0.42, 0.90),
    lamp=(0.0, 0.0, 0.0, 0.75, 1.0),
    moon=(0.0, 0.0, 0.0, 0.0, 0.85),
    flies=(0.0, 0.0, 0.0, 0.10, 0.70),
    glow=(0.05, 0.04, 0.24, 0.10, 0.0),
)
LAMPC = np.array([1.0, 0.78, 0.70])


class Light:
    pass


def light(t):
    """everything about the light at time t"""
    u = (t / LOOP) % 1.0
    if u < HOURS[0]:
        u += 1
    i = max(k for k in range(6) if HOURS[k] <= u)
    a, b = HOURS[i], HOURS[i + 1] if i < 5 else HOURS[0] + 1
    f = float(smooth(a, b, u))
    i0, i1 = min(i, 4), (i + 1 if i < 4 else (4 if i == 4 else 0))
    L = Light()
    for k, v in DAY.items():
        setattr(L, k, np.array(v[i0], float) * (1 - f) + np.array(v[i1], float) * f)
    if i == 5:
        L.clock = 23.0 + f * 7.5
    L.clock, L.name = float(L.clock) % 24, NAMES[i0] if f < 0.5 else NAMES[i1]
    if i == 5 and 0.15 < f < 0.85:
        L.name = "dawn"
    for k in ("sun", "open", "caus", "glit", "dens", "mist", "dew", "stars", "lamp", "moon", "flies", "glow"):
        setattr(L, k, float(getattr(L, k)))
    L.dir = L.cast / (np.hypot(*L.cast) + 1e-9)          # the way the light travels across the picture
    return L


def dapple(x, y, t):
    """sun through leaves: pools of light that wander and come home after one loop"""
    p = TAU * t / LOOP
    a = np.sin(0.070 * x + 1.4 * np.sin(0.050 * y + p) + 0.5)
    b = np.sin(0.058 * y - 1.2 * np.cos(0.046 * x - p) + 2.0)
    c = np.sin(0.090 * (x - y) + 2 * p)
    return smooth(0.34, 0.60, (a + b + 0.6 * c) / 2.0 + 0.05)


def caustic(x, y, t):
    """the bright net on the bottom: where three travelling sines cancel there is a thin line"""
    p = TAU * t / LOOP
    u = 0.52 * x + 1.5 * np.sin(0.29 * y + 3 * p)
    w = 0.50 * y + 1.5 * np.sin(0.25 * x - 2 * p)
    return np.sin(u) + np.sin(w) + 0.7 * np.sin(0.7 * (u - w) + 4 * p)


ROWPH, ROWK = RNG.random(ROWS) * TAU, RNG.uniform(0.22, 0.50, ROWS)
ROWSP = RNG.choice([-4, -3, -2, 2, 3, 4], ROWS)


def wavelets(t, sy):
    """what the wind leaves on the surface: short dashes sliding along their rows, 1 at the heart of a dash"""
    p = TAU * t / LOOP
    run = np.sin(ROWK[:, None] * X + ROWPH[:, None] + ROWSP[:, None] * p + 9 * sy)
    return run * (0.72 + 0.28 * np.sin(0.21 * X - 0.4 * Y + 2 * p + 3 * ROWPH[:, None]))


def sparkle(cv, wv, weight, col):
    """light lying on the water: the wavelets that catch it are drawn as bright dashes"""
    weight = np.clip(weight, 0, 1)
    on = (wv > 1 - 1.15 * weight) & (weight > 0.03) & (cv.z == 0)
    g = np.where(wv > 1 - 0.5 * weight, GI["="], np.where(HASH2 < 0.3, GI["~"], GI["-"]))
    cv.put(on, g, np.asarray(col) * (0.40 + 0.85 * weight)[..., None], glow=True)


# ---------------------------------------------------------------- water
GX, GY, DX = 180, 200, 2 / 3                # the ripple grid: 6 px cells
SI = np.clip(1.5 * np.arange(COLS) + 0.25, 0, GX - 1.001)     # where each character sits on it
SJ = np.clip(2.0 * np.arange(ROWS) + 0.50, 0, GY - 1.001)
SI0, SJ0 = SI.astype(int), SJ.astype(int)
SFX, SFY = (SI - SI0)[None, :], (SJ - SJ0)[:, None]
WAVE_C = 13.0                               # ring speed, units a second


def tap(f):
    """read a ripple-grid field at every character cell"""
    a, b = f[SJ0][:, SI0], f[SJ0][:, SI0 + 1]
    c, d = f[SJ0 + 1][:, SI0], f[SJ0 + 1][:, SI0 + 1]
    return (a * (1 - SFX) + b * SFX) * (1 - SFY) + (c * (1 - SFX) + d * SFX) * SFY


def box(a, n):
    out = a.copy()
    for ax in (0, 1):
        acc = out.copy()
        for k in range(1, n + 1):
            acc += np.roll(out, k, ax) + np.roll(out, -k, ax)
        out = acc / (2 * n + 1)
    return out


def shore(x, y):
    """> 0 on land. The pond is a fat rounded square, bigger than the picture, so land shows in the corners"""
    e = (np.abs((x - 64) / 68) ** 3 + np.abs((y - 72) / 78) ** 3) ** (1 / 3)
    return (e - 1) * 70 + 1.2 * np.sin(0.31 * x + 1) + 1.2 * np.sin(0.27 * y)


DEPTH = smooth(0, 45, -shore(X, Y))           # 0 at the bank, 1 out in the middle

SPOUT_A, SPOUT_B = np.array([1.0, 12.0]), np.array([27.0, 31.0])        # the bamboo pipe: root, lip
DRIP = SPOUT_B + np.array([1.6, 1.2])
DROPS = [(k * 4.0 + 1.0, DRIP[0], DRIP[1], 1.0) for k in range(8)]      # the spout drips every 4 s
DROPS += [(6.3, 84.0, 104.0, 0.8), (14.6, 46.0, 62.0, 0.7), (21.2, 92.0, 28.0, 0.8), (27.4, 58.0, 118.0, 0.7)]


class Water:
    """a damped 2D wave equation: h is the height, v its speed"""

    def __init__(self):
        self.h = np.zeros((GY, GX))
        self.v = np.zeros((GY, GX))
        gx = (np.arange(GX)[None, :] + 0.5) * DX
        gy = (np.arange(GY)[:, None] + 0.5) * DX
        land = smooth(-1.0, 3.0, shore(gx, gy))
        edge = np.minimum(np.minimum(gx, WX - gx), np.minimum(gy, WY - gy))
        self.keep = np.exp(-DT * (0.42 + 9.0 * land + 5.0 * smooth(4, 0, edge)))
        k = np.arange(-4, 5)
        self.stamp = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / 4.5)

    def poke(self, x, y, f):
        i, j = int(x / DX), int(y / DX)
        if 4 <= i < GX - 5 and 4 <= j < GY - 5:
            self.v[j - 4:j + 5, i - 4:i + 5] += f * self.stamp

    def step(self, t, kois):
        for t0, x, y, s in DROPS:                       # a drop: the surface rings like a struck bell
            age = (t - t0) % LOOP
            if age < 1.3:
                self.poke(x, y, -4.0 * s * math.cos(TAU * 1.7 * age) * math.exp(-age / 0.45) * DT * 60)
        for k in kois:                                  # a tail pushes water sideways as it beats
            p, push = k.tail(t)
            self.poke(p[0], p[1], 0.10 * push * DT * 60)
        h = self.h
        lap = np.roll(h, 1, 0) + np.roll(h, -1, 0) + np.roll(h, 1, 1) + np.roll(h, -1, 1) - 4 * h
        self.v = (self.v + DT * (WAVE_C / DX) ** 2 * lap) * self.keep
        self.h = h + DT * self.v

    def fields(self):
        """height, slope, how big the waves are here, and which way they travel"""
        gy, gx = np.gradient(self.h, DX)
        env = np.sqrt(box(self.h ** 2, 4) * 2)
        fx, fy = box(-self.v * gx, 3), box(-self.v * gy, 3)       # energy flows outward from a drop
        return tap(self.h), tap(gx), tap(gy), tap(env), tap(fx), tap(fy)

    def at(self, x, y):
        i, j = int(np.clip(x / DX, 1, GX - 2)), int(np.clip(y / DX, 1, GY - 2))
        h = self.h
        return h[j, i], (h[j, i + 1] - h[j, i - 1]) / (2 * DX), (h[j + 1, i] - h[j - 1, i]) / (2 * DX)


def draw_water(cv, t, L, sunf, shade, wv):
    """still water holds a few specks and the wind's dashes, more of them the brighter the hour; where the
    sun falls in, the caustic net is drawn along its own lines. Shade stays water: a boulder's shadow only
    cools it, a reed's shadow is one clean line of leaning glyphs with nothing else in it"""
    f = caustic(X, Y, t)
    fy, fx = np.gradient(f, ASPECT, 1.0)
    thin = np.abs(f) / (np.hypot(fx, fy) + 1e-6)
    line, lean, soft = shade
    day = float(smooth(0.3, 0.7, L.sun))
    dim = (1 - 0.42 * soft * day)[..., None]
    tone = L.water * (0.45 + 0.5 * HASH[..., None]) * (0.50 + 0.80 * sunf[..., None]) * dim
    towards = smooth(-75, 75, -((X - 60) * L.dir[0] + (Y - 66) * L.dir[1]))
    cv.b = (cv.b * (0.80 + 0.5 * DEPTH[..., None]) + L.pool * sunf[..., None] + L.sky * towards[..., None] ** 1.5) * dim
    cv.put(ALL, np.where(HASH < 0.42 * L.dens, pick(STILL, HASH2), 0), tone, glow=True)
    wind = wv > 1 - 0.50 * L.dens * (0.55 + 0.6 * sunf)
    cv.put(wind, np.where(wv > 0.93, GI["~"], GI["-"]), tone * 1.35, glow=True)
    lit = np.clip(sunf * L.caus * 1.25, 0, 1)
    net = (thin < 0.50) & (lit > 0.30 + 0.3 * HASH)
    cv.put(net, stroke(-fy, fx, flat="~"), L.water + (L.net - L.water) * (lit * (1.0 - thin))[..., None], glow=True)
    if day > 0.05:                                      # a reed's shadow: a still, dark blade lying on the water
        cv.put(line > 0, lean, cv.b * 0.25, glow=True)
        cv.k = 1 - 0.40 * day * line
    return (thin < 0.5) * (1 - thin) * lit


def draw_ripples(cv, t, L, h, env, fx, fy, sunf):
    """only the crests are drawn, each with the glyph that lies along the ring. Low sun lies long on them"""
    n = np.hypot(fx, fy) + 1e-9
    ox, oy = fx / n, fy / n
    crest = (h > (0.74 - 0.18 * L.glit) * env) & (env > 0.022)
    a = smooth(0.018, 0.10, env)
    face = np.clip(0.5 - 0.5 * (ox * L.dir[0] + oy * L.dir[1]), 0, 1) * L.sun      # the side of a ring that looks at the sun
    col = (L.net * (0.34 + 0.66 * a)[..., None] + L.glitc * (L.glit * face * (0.4 + 0.8 * a))[..., None]) * (0.85 + 0.3 * sunf[..., None])
    g = stroke(-oy, ox, ox, oy)
    faint = a < 0.22
    g[faint & (g == GI["-"])] = GI["."]
    g[faint & (g == GI["_"])] = GI[","]
    cv.put(crest, g, col, glow=True)


STARS = [(RNG.uniform(0, WX), RNG.uniform(0, WY), RNG.random() ** 1.6, RNG.uniform(0, TAU), int(RNG.integers(3, 9))) for _ in range(170)]
MOONXY = (92.0, 114.0, 6.5)


def draw_sky(cv, t, L, sx, sy, wv, sunf):
    """what the surface mirrors: the sun's road, the lantern's path, the first stars, the moon"""
    p = TAU * t / LOOP
    if L.glit > 0.02:                                   # the sun's glitter, strongest along the line towards it
        off = (X - 60) * -L.dir[1] + (Y - 72) * L.dir[0]
        sparkle(cv, wv, L.glit * (0.10 + 0.62 * np.exp(-(off / 21) ** 2)) * (0.45 + 0.55 * sunf / max(L.sun, 0.2)), L.glitc)
    if L.stars > 0.02:
        for x, y, mag, ph, k in STARS:
            if mag < 1 - L.stars:
                continue
            r, c = int(y / ASPECT), int(x)
            x, y = x + 14 * sx[r, c], y + 14 * sy[r, c]
            b = (0.45 + 0.55 * mag) * (0.62 + 0.38 * math.sin(k * p + ph)) * min(1.0, 2.5 * (mag - 1 + L.stars) + 0.35)
            cv.dot(x, y, "*" if b > 0.80 else "+" if b > 0.62 else "·" if b > 0.42 else ".", np.array([0.80, 0.86, 1.0]) * b, True, 0)
    if L.lamp > 0.02:                                   # the lantern's glint path, laid across the pond
        d = np.array([52.0 - LAMP[0], 98.0 - LAMP[1]])
        d /= np.hypot(*d)
        a = (X - LAMP[0]) * d[0] + (Y - LAMP[1]) * d[1]
        w = -(X - LAMP[0]) * d[1] + (Y - LAMP[1]) * d[0]
        path = np.exp(-np.clip(a, 0, None) / 80) * np.exp(-(w / (2.6 + 0.085 * np.clip(a, 0, None))) ** 2) * (a > 5)
        sparkle(cv, wv, 1.1 * L.lamp * path, LAMPC * 1.05)
        cv.b += L.lamp * 0.10 * path[..., None] * LAMPC
    if L.moon > 0.02:                                   # the moon: a disc cut into slices by every ripple
        x0, y0, R = MOONXY
        dx = X - x0 + 16 * sx + 1.3 * np.sin(1.3 * Y + 3 * p) + 0.9 * np.sin(2.9 * Y - 5 * p)
        dy = Y - y0 + 16 * sy
        rho = np.hypot(dx, dy)
        cream = np.array([1.0, 0.97, 0.80]) * L.moon
        disc = (rho < R) & (wv > -0.62) & (cv.z == 0)
        cv.put(disc, pick(MOON, 1.05 - rho / R - 0.25 * (wv < 0)), cream * (0.72 + 0.28 * (1 - rho / R))[..., None], glow=True)
        edge = disc & (rho > R - 1.0) & (np.abs(dx) > np.abs(dy))
        cv.put(edge, np.where(dx < 0, GI["("], GI[")"]), cream * 0.8, glow=True)
        spill = np.exp(-(dx / (0.8 * R)) ** 2) * np.exp(-np.clip(np.abs(dy) - R, 0, None) / 13) * (rho >= R)
        sparkle(cv, wv, 0.85 * L.moon * spill, cream * 0.8)
        cv.b += L.moon * 0.085 * np.exp(-rho / 13)[..., None] * np.array([0.75, 0.85, 1.0])


# ---------------------------------------------------------------- koi
QB = 0.76                                   # the body is the first 76% of the spine, the rest is tail fin
KOHAKU = dict(base=(1.00, 0.98, 0.94), fam=WHITE, mark=(1.00, 0.43, 0.48), mfam=RED, fin=(0.91, 0.91, 1.00),
              blobs=[(0.10, 0.0, 0.085, 0.70), (0.40, -0.20, 0.15, 1.00), (0.69, 0.30, 0.10, 0.95), (0.90, -0.1, 0.05, 0.8)])
UTSURI = dict(base=(0.95, 0.79, 0.67), fam=GOLD, mark=(0.40, 0.40, 0.58), mfam=SUMI, fin=(0.94, 0.78, 0.86),
              blobs=[(0.06, 0.50, 0.05, 0.5), (0.30, -0.45, 0.085, 0.60), (0.50, 0.45, 0.075, 0.65), (0.70, -0.25, 0.07, 0.8),
                     (0.90, 0.3, 0.045, 0.8)])


def girth(q):
    """half-width along the spine, 0 = nose, 1 = tip of the tail fin (as a share of the widest point)"""
    x = q / QB
    nose = 0.34 + 0.66 * np.sqrt(np.clip(1 - (1 - x / 0.26) ** 2, 0, 1))
    back = 1 - 0.66 * np.clip((x - 0.26) / 0.74, 0, 1) ** 1.4
    f = np.clip((q - QB) / (1 - QB), 0, 1)
    return np.where(q < QB, np.where(x < 0.26, nose, back), 0.34 + 0.92 * f ** 0.9)


class Koi:
    K = 30                                  # vertebrae

    def __init__(self, coat, length, path, beats, lag, phase, deep=1.0):
        self.coat, self.len, self.beats, self.lag, self.phase, self.deep = coat, length, beats, lag, phase, deep
        self.W = 0.094 * length
        p = path(np.linspace(0, TAU, 4097))
        self.px, self.py = p
        self.arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(p[0]), np.diff(p[1])))])
        self.q = np.linspace(0, 1, self.K)

    def along(self, s):
        s = np.asarray(s) % self.arc[-1]
        return np.interp(s, self.arc, self.px), np.interp(s, self.arc, self.py)

    def head(self, t):
        """how far round its lap the nose is: one lap a loop, gliding and surging three times"""
        u = t / LOOP + self.lag
        return self.arc[-1] * (u + 0.011 * math.sin(TAU * 3 * u))

    def swim(self, t):
        """the spine: every vertebra follows the nose along the path, and a wave runs from head to tail,
        small at the head and wide at the tail, which is what pushes the fish"""
        s = self.head(t) - self.q * self.len
        x, y = self.along(s)
        ax, ay = self.along(s + 0.6)
        bx, by = self.along(s - 0.6)
        tx, ty = ax - bx, ay - by
        n = np.hypot(tx, ty)
        surge = 1 + 0.35 * math.cos(TAU * 3 * (t / LOOP + self.lag))
        flex = np.clip((self.q - QB) / (1 - QB), 0, 1) ** 2                 # the tail fin is soft and whips further
        amp = 0.062 * self.len * surge * (0.06 + 0.94 * self.q ** 1.8 + 0.55 * flex)
        wave = amp * np.sin(TAU * (self.beats * t / LOOP - 0.85 * self.q - 0.22 * flex) + self.phase)
        return np.stack([x - ty / n * wave, y + tx / n * wave], 1)

    def tail(self, t):
        """the tail tip and how hard it is sweeping sideways"""
        a, b = self.swim(t - 0.02)[-3], self.swim(t + 0.02)[-3]
        d = self.swim(t)
        back = d[-3] - d[-6]
        v = (b - a) / 0.04
        return d[-3], float(np.clip((v[0] * -back[1] + v[1] * back[0]) / (np.hypot(*back) + 1e-9) / 14, -1.5, 1.5))

    def paint(self, x, v):
        """the coat in body coordinates: x along the body, v across it (-1 .. 1)"""
        c = self.coat
        wob = 0.22 * np.sin(11 * x + 3 * v + self.phase) + 0.16 * np.sin(23 * x - 4 * v)
        mark = np.zeros(x.shape, bool)
        for bx, bv, rx, rv in c["blobs"]:
            mark |= ((x - bx) / rx) ** 2 + ((v - bv) / rv) ** 2 < 1 + wob
        return mark

    def fin(self, put, px, py, root, aim, length, spread, rays):
        """a fan fin: bright rays spread from the root, a thin skin between them that the water shows through"""
        rx, ry = px - root[0], py - root[1]
        rho = np.hypot(rx, ry) + 1e-9
        a = np.arctan2(-rx * aim[1] + ry * aim[0], rx * aim[0] + ry * aim[1]) / spread        # -1 .. 1 across the fan
        reach = length * (1 - 0.34 * a * a + 0.05 * np.cos(a * rays * TAU))
        m = (np.abs(a) < 1) & (rho < reach)
        k = a * rays
        ray = np.abs(k - np.round(k)) * rho * spread / rays < 0.40
        f = (rho / length)[..., None]
        col = np.array(self.coat["fin"]) * (1.0 - 0.25 * f) * self.deep
        if self.coat is UTSURI:
            col = np.where(f < 0.36, np.array(self.coat["mark"]) * 1.3, col)          # black fin roots
        put(m, pick(WEB, 1.2 - rho / length), col * 0.40)
        put(m & ray, stroke(rx, ry), col * (1.12 - 0.3 * f))
        rim = m & (rho > reach - 0.85)
        put(rim, stroke(-ry, rx, rx / rho, ry / rho), col * 0.85)

    def draw(self, cv, t, px, py):
        P = self.swim(t)
        r0, r1 = int(max(0, (P[:, 1].min() - 12) / ASPECT)), int(min(ROWS, (P[:, 1].max() + 12) / ASPECT + 1))
        c0, c1 = int(max(0, P[:, 0].min() - 12)), int(min(COLS, P[:, 0].max() + 13))
        if r1 <= r0 or c1 <= c0:
            return
        sl = (slice(r0, r1), slice(c0, c1))
        px, py = px[sl], py[sl]
        g, c, z, e, s = cv.g[sl], cv.c[sl], cv.z[sl], cv.e[sl], cv.s[sl]

        def put(m, glyph, col):
            g[m], c[m] = glyph[m] if np.ndim(glyph) else glyph, (col[m] if np.ndim(col) == 3 else col)
            z[m], e[m], s[m] = 1, False, 1.0

        A, AB = P[:-1], P[1:] - P[:-1]
        L2 = (AB ** 2).sum(1)
        rx, ry = px[..., None] - A[:, 0], py[..., None] - A[:, 1]
        u = np.clip((rx * AB[:, 0] + ry * AB[:, 1]) / L2, 0, 1)
        ex, ey = rx - u * AB[:, 0], ry - u * AB[:, 1]
        d2 = ex * ex + ey * ey
        j = d2.argmin(-1)
        take = lambda a: np.take_along_axis(a, j[..., None], -1)[..., 0]
        dist, ex, ey = np.sqrt(take(d2)) + 1e-9, take(ex), take(ey)
        q = (j + take(u)) / (self.K - 1)
        tx, ty = AB[j, 0] / np.sqrt(L2[j]), AB[j, 1] / np.sqrt(L2[j])          # points from head to tail
        nx, ny = ex / dist, ey / dist
        side = np.sign(tx * ey - ty * ex)
        w = self.W * girth(q) + 1e-9
        v = side * dist / w
        x = q / QB
        inside = dist < w
        coat = self.coat

        # paired fins first, they sit under the body: pectorals paddle, pelvics trail
        beat = TAU * self.beats * t / LOOP + self.phase
        for at, size, rest, swing, ph, spread, rays in ((0.20, 0.215, 1.02, 0.36, 0.0, 0.50, 2), (0.50, 0.115, 0.62, 0.15, 1.5, 0.46, 1)):
            i = int(at * (self.K - 1))
            back = AB[i] / np.sqrt(L2[i])
            for sgn in (-1, 1):
                ang = sgn * (rest + swing * math.sin(beat * 0.5 + ph + (0.9 if sgn > 0 else 0)))
                aim = np.array([back[0] * math.cos(ang) - back[1] * math.sin(ang), back[0] * math.sin(ang) + back[1] * math.cos(ang)])
                root = P[i] + sgn * 0.55 * self.W * girth(self.q[i]) * np.array([-back[1], back[0]])
                self.fin(put, px, py, root, aim, size * self.len, spread, rays)

        # the tail fin grows out of the spine itself, so it bends and whips with it: a forked fan of rays
        f = np.clip((q - QB) / (1 - QB), 0, 1)
        hw = self.W * (0.30 + 1.55 * f ** 0.85)
        fv = dist / hw
        fork = 0.66 + 0.34 * fv ** 0.8
        fan = (q >= QB) & (fv < 1) & (f < fork)
        fcol = np.array(coat["fin"]) * (1.05 - 0.30 * f)[..., None] * self.deep
        lx, ly = tx + 0.5 * fv * nx, ty + 0.5 * fv * ny                        # the way a ray runs here
        put(fan, pick(WEB, 1.1 - f), fcol * 0.40)
        k = fv * 3
        put(fan & (np.abs(k - np.round(k)) * hw / 3 < 0.42), stroke(lx, ly), fcol)
        put(fan & (hw - dist < 0.85), stroke(lx, ly, nx, ny), fcol * 1.12)
        put(fan & (f > fork - 0.07) & (f > 0.3), stroke(nx + 0.5 * tx, ny + 0.5 * ty), fcol * 0.9)

        # the body: scales in the coat's own letters, heavier along the back, direction glyphs on the outline
        body = inside & (q < QB)
        mark = self.paint(x, v)
        ridge = 1 - v * v
        scale = ((np.floor(q * self.len / 1.5) + np.floor(v * 2.5)) % 2) * 0.22
        level = 0.25 + 0.60 * ridge + scale
        glyph = np.where(mark, pick(coat["mfam"], level), pick(coat["fam"], level))
        col = np.where(mark[..., None], coat["mark"], coat["base"]) * (0.62 + 0.38 * ridge)[..., None] * self.deep
        put(body, glyph, col)
        put(body & (w - dist < 0.85), stroke(-ny, nx, nx, ny), np.array(coat["base"]) * 0.92 * self.deep)
        put(body & (dist < 0.55) & (x > 0.36) & (x < 0.70), stroke(tx, ty), col * 0.78)        # the dorsal fin, edge-on
        cv.layer = 1
        for sgn in (-1, 1):                                                      # eyes
            i = 3
            back = AB[i] / np.sqrt(L2[i])
            eye = P[i] + sgn * 0.66 * self.W * girth(self.q[i]) * np.array([-back[1], back[0]])
            cv.dot(eye[0], eye[1], "@", (0.10, 0.11, 0.16))


def lap_a(th):
    return np.stack([60 + 33 * np.cos(th) + 4 * np.cos(2 * th + 1.0), 70 + 42 * np.sin(th) + 2 * np.sin(3 * th)])


def lap_b(th):
    return np.stack([60 + 17.5 * np.sin(th) + 2.5 * np.sin(2 * th + 0.5), 69 + 20 * np.cos(th) + 2 * np.cos(2 * th)])


# ---------------------------------------------------------------- things that float
PADS = [(105, 49, 8.5, 0.6), (111, 68, 6.5, 2.6), (102, 81, 5.2, 4.4), (15, 103, 8.5, 5.2), (30, 119, 6.5, 1.2),
        (11, 84, 5.5, 3.3), (66, 16, 6.0, 2.0), (53, 9, 4.5, 5.6)]
LOTUS = [(107.5, 60.0, 4.8, 0.2), (22.5, 113.0, 4.3, 0.9)]
DRIFT = [("leaf", 44, 38, 5.0, 0.3, (0.66, 0.76, 0.52)), ("leaf", 78, 96, 6.0, 2.2, (0.72, 0.82, 0.55)),
         ("petal", 82, 44, 4.5, 1.1, (1.0, 0.76, 0.84)), ("petal", 40, 92, 5.5, 3.1, (1.0, 0.86, 0.90)),
         ("petal", 108, 92, 3.5, 5.0, (1.0, 0.72, 0.82)), ("petal", 30, 60, 4.0, 5.9, (1.0, 0.88, 0.92)),
         ("petal", 60, 26, 3.0, 2.6, (0.96, 0.78, 0.88)), ("petal", 91, 116, 3.8, 4.8, (1.0, 0.82, 0.88))]


def wrap(a):
    return (a + np.pi) % TAU - np.pi


DEW = [[(RNG.uniform(0.2, 0.85), RNG.uniform(0, TAU), RNG.uniform(0, TAU), int(RNG.integers(4, 10))) for _ in range(int(1.6 * r))] for _, _, r, _ in PADS]


def draw_pads(cv, t, L, water):
    """lily pads: veins run out from the stem as rays, the rim follows the circle, the notch stays open.
    The ripple under each pad pushes it sideways and tips it. In the morning they carry dew"""
    p = TAU * t / LOOP
    for (x0, y0, r, notch), dew in zip(PADS, DEW):
        h, sx, sy = water.at(x0, y0)
        cx, cy = x0 - 9 * sx, y0 - 9 * sy
        dx, dy = X - cx, Y - cy
        rho = np.hypot(dx, dy)
        th = wrap(np.arctan2(dy, dx) - notch - 1.5 * h)
        m = (rho < r) & ~((np.abs(th) < 0.26) & (rho > 0.8))
        tip = np.clip(0.92 + 5.0 * (sx * dx + sy * dy) / r, 0.35, 1.3)[..., None]
        face = np.clip(0.75 - 0.35 * (dx * L.dir[0] + dy * L.dir[1]) / r, 0, 1)        # the rim curls up a little
        cv.put(m, pick(PAD, 0.30 + 0.6 * rho / r + 0.2 * HASH), np.array([0.40, 0.68, 0.48]) * tip, s=face)
        vein = m & (np.abs(wrap(th * 9) / 9) * rho < 0.42) & (rho > 1.2)
        cv.put(vein, stroke(dx, dy), np.array([0.65, 0.82, 0.62]) * tip, s=face)
        rim = m & (rho > r - 0.95)
        edge = np.array([0.72, 0.90, 0.72]) + L.dew * np.array([0.18, 0.12, 0.25])
        cv.put(rim, stroke(-dy, dx, dx / (rho + 1e-9), dy / (rho + 1e-9)), edge * tip, s=face)
        lip = m & ~rim & (np.abs(th) < 0.26 + 0.75 / (rho + 0.5)) & (rho > 1.2)
        cv.put(lip, stroke(dx, dy), edge * tip, s=face)
        if L.dew > 0.03:
            for fr, fa, ph, k in dew:
                b = L.dew * (0.70 + 0.30 * math.sin(k * p + ph))
                a = fa + notch + 0.5
                cv.dot(cx + fr * r * math.cos(a), cy + fr * r * math.sin(a), "°" if b > 0.75 else "·", np.array([0.92, 1.0, 1.0]) * b, True, 2)


ARROW = fam(">\\v/<\\^/")


def draw_lotus(cv, t, water):
    """a lotus from above: eight pointed petals whose tips are little arrows, five inner ones, a gold heart"""
    for x0, y0, R, rot in LOTUS:
        h, sx, sy = water.at(x0, y0)
        dx, dy = X - (x0 - 10 * sx), Y - (y0 - 10 * sy)
        rho = np.hypot(dx, dy)
        th = np.arctan2(dy, dx) - rot
        outer = R * (0.60 + 0.40 * np.abs(np.cos(4 * th)) ** 0.7)
        inner = 0.56 * R * (0.62 + 0.38 * np.abs(np.cos(2.5 * th + 0.7)))
        glow = 1.0
        m = rho < outer
        f = (rho / R)[..., None]
        pink = (np.array([1.0, 0.91, 0.94]) * (1 - f) + np.array([1.0, 0.56, 0.72]) * f) * glow
        cv.put(m, np.where(dx < 0, GI["{"], GI["}"]), pink * 0.85)
        cv.put(m & (rho > outer - 1.15), ARROW[((np.arctan2(dy, dx) + np.pi / 8) % TAU / (np.pi / 4)).astype(int) % 8], pink)
        cv.put(rho < inner, np.where(dx < 0, GI["("], GI[")"]), np.array([1.0, 0.96, 0.97]) * glow)
        cv.put(rho < 1.15, GI["@"], np.array([1.0, 0.84, 0.52]) * glow)


FALLING_PETALS = [
    (x, 0.08 + (i % 5) * 0.025, 0.13 + (i % 4) * 0.025, (i * 2.399) % TAU)
    for i, x in enumerate([4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59,
                           64, 69, 74, 79, 84, 89, 94, 99, 104, 109, 114, 118])
]


def draw_falling_petals(cv, t):
    """Sakura petals spiral gently down, then join the pond's drifting surface petals."""
    for i, (x0, speed, sway, phase) in enumerate(FALLING_PETALS):
        age = (t / LOOP + phase / TAU) % 1.0
        y = -5.0 + age * (WY + 10.0)
        x = x0 + 5.5 * math.sin(TAU * age * 1.35 + phase) + 1.6 * math.sin(TAU * age * 3.0 + phase * 0.7)
        x = (x + WX) % WX
        spin = TAU * age * 2.0 + phase
        col = np.array([(1.0, 0.78, 0.86), (1.0, 0.88, 0.91), (0.94, 0.78, 0.88)][i % 3])
        glyph = "~" if math.cos(spin) > 0.25 else "(" if math.sin(spin) > 0 else ")"
        cv.dot(x, y, glyph, col * (0.82 + 0.18 * math.sin(spin) ** 2), glow=True, only=0)
        if y > 0:
            cv.dot(x + 0.7 * math.sin(spin), y + 0.6, "·", col * 0.72, only=0)


def draw_drift(cv, t, water):
    """maple leaves and petals ride a slow eddy, one turn a loop, and the ripples nudge them"""
    for kind, x0, y0, r, ph, col in DRIFT:
        a = TAU * t / LOOP + ph
        x, y = x0 + r * math.cos(a), y0 + 0.7 * r * math.sin(a)
        h, sx, sy = water.at(x, y)
        x, y = x - 12 * sx, y - 12 * sy
        if kind == "petal":
            cv.dot(x, y, "(" if math.cos(a * 2) > 0 else ")", col)
            cv.dot(x + 1, y, "o", np.array(col) * 0.8)
            continue
        dx, dy = X - x, Y - y
        rho = np.hypot(dx, dy)
        th = np.arctan2(dy, dx) - a * 1.0
        m = rho < 2.5 * (0.35 + 0.65 * np.abs(np.cos(2.5 * th)) ** 1.5)
        cv.put(m, stroke(dx, dy), np.array(col) * 0.9)
        cv.put(m & (rho < 0.8), GI["*"], col)


# ---------------------------------------------------------------- the bank
LAMP = (107.0, 12.0, 9.0)


def make_stones():
    out = []
    for th in np.arange(0, TAU, 0.012):
        x = 64 + 68 * np.sign(math.cos(th)) * abs(math.cos(th)) ** (2 / 3)
        y = 72 + 78 * np.sign(math.sin(th)) * abs(math.sin(th)) ** (2 / 3)
        if math.hypot(x - LAMP[0], y - LAMP[1]) < LAMP[2] + 7:
            continue
        if -3 < x < WX + 3 and -3 < y < WY + 3 and all(math.hypot(x - s[0], y - s[1]) > 0.9 * (s[2] + 4.3) for s in out):
            a = RNG.uniform(4.6, 8.6)
            out.append((x, y, a, a * RNG.uniform(0.62, 0.9), RNG.uniform(0, np.pi), RNG.random() < 0.6, RNG.uniform(0, TAU), int(RNG.integers(3, 6))))
    return out


STONES = make_stones()
REEDS = [(118, 22, 2.45, 10), (3, 113, -0.35, 11), (22, 131, -1.25, 9), (41, 1, 1.45, 9), (0.5, 60, 0.15, 10)]
BLADES = [(x + RNG.uniform(-2.5, 2.5), y + RNG.uniform(-2.5, 2.5), a + RNG.normal(0, 0.50), RNG.uniform(7, 19), RNG.normal(0, 0.8),
           RNG.uniform(0, TAU), RNG.random() < 0.28) for x, y, a, n in REEDS for i in range(n)]
FLIES = [(x + 9 * math.cos(a) + RNG.uniform(-6, 6), y + 9 * math.sin(a) + RNG.uniform(-6, 6), RNG.uniform(3, 8), RNG.uniform(2, 6),
          int(RNG.integers(1, 4)), int(RNG.integers(1, 4)), RNG.uniform(0, TAU), int(RNG.integers(4, 9)))
         for x, y, a, n in REEDS for i in range(4)]


def blade(b, t):
    """a reed walked from root to tip: where it is, which way it leans, how high it stands"""
    x0, y0, ang, length, bend, ph, head = b
    n = int(length * 2.4)
    s = (np.arange(n) + 1.0) / n
    sway = 0.10 * math.sin(TAU * 2 * t / LOOP + ph) + 0.05 * math.sin(TAU * 5 * t / LOOP + 2 * ph)
    a = ang + (bend + sway * 3) * s * s
    return s, a, x0 + np.cumsum(0.42 * np.cos(a)), y0 + np.cumsum(0.42 * np.sin(a))


def shadows(t, L):
    """what stands up throws its shape along the light. A reed throws a line one character wide, drawn
    with the glyph that leans the way the shadow runs; a boulder throws a blunt, soft shape"""
    line, lean, soft = np.zeros((ROWS, COLS)), np.zeros((ROWS, COLS), int), np.zeros((ROWS, COLS))
    cx, cy = L.cast
    for b in BLADES:
        s, a, px, py = blade(b, t)
        k = np.linspace(0, len(s) - 1, len(s) * 6)
        s, px, py = np.interp(k, np.arange(len(s)), s), np.interp(k, np.arange(len(px)), px), np.interp(k, np.arange(len(py)), py)
        z = s * b[3] * 0.85
        x, y = px + cx * z, py + cy * z
        g = stroke(np.gradient(x), np.gradient(y))
        r, c = (y / ASPECT).astype(int), x.astype(int)
        ok = (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS) & (x >= 0) & (y >= 0)
        line[r[ok], c[ok]], lean[r[ok], c[ok]] = (1 - 0.35 * s)[ok], g[ok]
    for x0, y0, a, b, *_ in STONES + [(LAMP[0], LAMP[1], LAMP[2], LAMP[2] * 1.5)]:
        ex, ey = cx * 0.55 * b, cy * 0.55 * b
        u = np.clip(((X - x0) * ex + (Y - y0) * ey) / (ex * ex + ey * ey + 1e-9), 0, 1)
        d = np.hypot(X - x0 - u * ex, Y - y0 - u * ey)
        soft = np.maximum(soft, 0.85 * smooth(0.95, 0.70, d / (0.5 * (a + b))))
    return line, lean, soft


def draw_bank(cv, t, L):
    """moss on the ground, then the stones: each boulder is cut into a flat top and a few faces, and every
    face is as bright as it looks at the light"""
    land = shore(X, Y)
    patch = np.sin(0.5 * X + 2 * np.sin(0.4 * Y)) * np.sin(0.45 * Y + 1)
    cv.put(land > 0, pick(MOSS, HASH), np.array([0.48, 0.61, 0.43]) * (0.72 + 0.35 * HASH + 0.18 * patch)[..., None])
    for x0, y0, a, b, rot, mossy, f0, nf in STONES:
        dx, dy = X - x0, Y - y0
        u, w = dx * math.cos(rot) + dy * math.sin(rot), -dx * math.sin(rot) + dy * math.cos(rot)
        e = np.hypot(u / a, w / b)
        m = e < 1
        ang = np.arctan2(w / b, u / a)
        step = TAU / nf
        fa = np.round((ang - f0) / step) * step + f0                # the face this cell belongs to
        nx, ny = np.cos(fa + rot), np.sin(fa + rot)
        top = e < 0.52 + 0.07 * np.sin(3 * ang + f0)
        look = np.clip(0.5 - 0.5 * (nx * L.dir[0] + ny * L.dir[1]), 0, 1) ** 1.3
        lit = np.where(top, 0.68, 0.06 + 0.94 * look)
        grey = np.array([0.78, 0.77, 0.82])[None, None, :] * (0.38 + 0.75 * lit)[..., None]
        sun = np.where(top, 0.7, look)
        cv.put(m, pick(STONE, lit * 0.97), grey, s=sun)
        gx, gy = u / a ** 2, w / b ** 2
        ox, oy = gx * math.cos(rot) - gy * math.sin(rot), gx * math.sin(rot) + gy * math.cos(rot)
        n = np.hypot(ox, oy) + 1e-9
        ox, oy = ox / n, oy / n
        cv.put(m & (e > 1 - 0.95 / b), stroke(-oy, ox, ox, oy), grey * 1.1 + 0.10, s=sun)
        if mossy:
            cv.put(m & top & (patch + 0.6 * HASH > 0.62), pick(MOSS, HASH), np.array([0.56, 0.72, 0.48]) * (0.78 + 0.25 * HASH)[..., None], s=0.75)


def draw_sakura_tree(cv, t):
    """A clearly readable sakura tree entering from the upper-left, with a broad canopy."""
    # Strong, continuous trunk and limbs: the silhouette is deliberately darker than the blossoms.
    branches = [
        [(0.5, 43.0), (5.0, 36.0), (10.0, 28.0), (17.0, 21.0), (24.0, 16.0), (34.0, 12.0), (45.0, 10.0), (55.0, 7.0)],
        [(8.0, 31.0), (7.0, 24.0), (5.0, 17.0), (2.0, 11.0)],
        [(16.0, 22.0), (23.0, 24.0), (31.0, 23.0), (39.0, 20.0), (47.0, 18.0)],
        [(27.0, 15.0), (29.0, 9.0), (35.0, 4.0), (43.0, 1.5)],
        [(35.0, 12.0), (43.0, 14.0), (52.0, 13.0), (61.0, 9.0)],
        [(44.0, 10.0), (52.0, 5.0), (62.0, 2.0), (72.0, 1.0)],
    ]
    bark = np.array([0.29, 0.18, 0.19])
    for branch in branches:
        for a, b in zip(branch[:-1], branch[1:]):
            length = math.hypot(b[0]-a[0], b[1]-a[1])
            n = max(5, int(length * 4))
            for q in np.linspace(0, 1, n):
                x = a[0] * (1-q) + b[0] * q
                y = a[1] * (1-q) + b[1] * q
                cv.dot(x, y, "\\" if b[0] >= a[0] else "/", bark)
                # A second adjacent stroke gives the trunk visible width.
                if q < 0.72 and length > 5:
                    cv.dot(x + 0.65, y + 0.35, "|", bark * 0.88)

    # Large overlapping blossom masses follow the branches, leaving gaps so the limbs remain visible.
    clusters = [
        (3, 7, 7.0), (11, 10, 7.5), (20, 5, 7.0), (29, 8, 7.0),
        (39, 4, 7.0), (49, 7, 7.0), (59, 4, 6.5), (68, 5, 5.5),
        (23, 17, 5.5), (43, 17, 5.5), (56, 14, 5.0),
    ]
    palette = [np.array([0.76, 0.31, 0.48]), np.array([0.88, 0.43, 0.57]),
               np.array([0.94, 0.55, 0.66]), np.array([0.68, 0.25, 0.42])]
    for ci, (cx, cy, radius) in enumerate(clusters):
        dx, dy = X - cx, Y - cy
        wobble = 0.82 + 0.13 * np.sin(1.7 * X + ci) * np.cos(1.3 * Y - ci)
        mask = (dx * dx + (dy * 1.10) ** 2) < (radius * wobble) ** 2
        mask &= (HASH2 > 0.10)
        cv.put(mask, np.where(HASH > 0.58, GI["*"], GI["+"]),
               palette[ci % len(palette)] * (0.88 + 0.12 * HASH)[..., None], s=0.95)
        # A few dark pink blossom centres add flower detail.
        for a in np.linspace(0, TAU, 5, endpoint=False):
            cv.dot(cx + 1.25 * math.cos(a), cy + 0.9 * math.sin(a), "·", (0.58, 0.20, 0.35))


def draw_reeds(cv, t):
    """each blade leaves the glyph of its own lean in every cell it crosses: two cells wide at the root,
    one at the tip, some with a brown seed head"""
    for b in BLADES:
        s, a, px, py = blade(b, t)
        g = stroke(np.cos(a), np.sin(a))
        for i in range(len(s)):
            col = np.array([0.42, 0.62, 0.43]) * (1 - s[i]) + np.array([0.76, 0.86, 0.58]) * s[i]
            if s[i] < 0.38:
                cv.dot(px[i] - 0.8 * math.sin(a[i]), py[i] + 0.8 * math.cos(a[i]), CHARS[int(g[i])], col * 0.72)
            cv.dot(px[i], py[i], CHARS[int(g[i])] if s[i] < 0.94 else "'", col)
        if b[6]:
            for i in range(int(len(s) * 0.74), int(len(s) * 0.90)):
                cv.dot(px[i], py[i], "#", (0.76, 0.55, 0.48))


def draw_spout(cv, t):
    """the kakehi: a bamboo pipe lying over the water, drawn along its own slope, with a drop at its lip"""
    d = SPOUT_B - SPOUT_A
    n = np.hypot(*d)
    d = d / n
    u = (X - SPOUT_A[0]) * d[0] + (Y - SPOUT_A[1]) * d[1]
    w = -(X - SPOUT_A[0]) * d[1] + (Y - SPOUT_A[1]) * d[0]
    m = (u > -4) & (u < n) & (np.abs(w) < 1.75)
    lit = (0.62 + 0.38 * np.cos(w * 0.85) - 0.15 * (w > 0))[..., None]
    cv.put(m, stroke(d[0], d[1]), np.array([0.72, 0.78, 0.48]) * lit)
    cv.put(m & (np.abs(w) > 1.0), stroke(d[0], d[1]), np.array([0.55, 0.66, 0.42]) * lit)
    cv.put(m & (np.abs(u % 7.5 - 3.7) < 0.55), GI["#"], np.array([0.82, 0.84, 0.58]) * lit)      # the nodes
    cv.put(m & (u > n - 1.1), GI["O"], (0.16, 0.20, 0.10))
    age = (t - 1.0) % 4.0                                # the drop swells at the lip, falls, and splashes
    if age > 3.1:
        cv.dot(DRIP[0] - 0.8, DRIP[1] - 0.6, "o", (0.6, 0.9, 1.0), True)
    elif age < 0.22:
        cv.dot(DRIP[0], DRIP[1], "*", (0.95, 1.0, 1.0), True)


def draw_lamp(cv, t, L):
    """a stone lantern on its slab, seen from above: six roof faces, each as bright as it looks at the
    light, ridges drawn as rays, a knob on top. From dusk its windows throw fans of light on what is around"""
    x0, y0, R = LAMP
    dx, dy = X - x0, Y - y0
    th = np.arctan2(dy, dx)
    rho = np.hypot(dx, dy)
    slab = np.hypot(dx / (R + 4.0), dy / (R + 3.0))
    cv.put(slab < 1, np.where((np.floor(X) + np.floor(Y / ASPECT)) % 2 == 0, GI[":"], GI["."]), (0.36, 0.36, 0.39), s=0.8)
    cv.put((slab < 1) & (slab > 1 - 0.09), stroke(-dy / (R + 3.0) ** 2, dx / (R + 4.0) ** 2, dx, dy), (0.50, 0.50, 0.54), s=0.8)
    face = np.cos(wrap(th * 6 + np.pi) / 6)                 # a hexagon in polar form
    e = rho * face / (R * math.cos(np.pi / 6))
    k = np.round((th - np.pi / 6) / (np.pi / 3)) * (np.pi / 3) + np.pi / 6
    if L.lamp > 0.02:                                       # light out of three windows
        fanm = (e >= 1) & (e < 3.3) & (np.abs(wrap(th - k)) < 0.36) & (np.round((k - np.pi / 6) / (np.pi / 3)) % 2 == 0)
        fade = np.clip((3.3 - e) / 2.3, 0, 1)
        cv.put(fanm & (HASH < 0.35 + 0.6 * fade), stroke(dx, dy), LAMPC * (L.lamp * (0.25 + 0.85 * fade))[..., None], glow=True)
    m = e < 1
    look = np.clip(0.5 - 0.5 * (np.cos(k) * L.dir[0] + np.sin(k) * L.dir[1]), 0, 1)
    lit = 0.10 + 0.88 * look ** 1.3
    grey = np.array([0.60, 0.60, 0.64])[None, None, :] * (0.20 + 1.0 * lit)[..., None]
    cv.put(m, pick(STONE, lit * 0.97), grey, s=look)
    cv.put(m & (np.abs(wrap(th * 6) / 6) * rho < 0.5), stroke(dx, dy), grey * 1.3 + 0.16, s=look)
    cv.put(m & (e > 1 - 0.14), stroke(-np.sin(k), np.cos(k), np.cos(k), np.sin(k)), grey * 1.2 + 0.14, s=look)
    cv.put(e < 0.26, stroke(-np.sin(k), np.cos(k), np.cos(k), np.sin(k)), (0.60, 0.60, 0.64), s=0.8)
    cv.put(rho < 1.3, GI["@"], (0.70, 0.70, 0.74), s=0.9)
    if L.lamp > 0.02:
        cv.put((e >= 1) & (e < 1.17), GI["*"], LAMPC * (0.3 + 0.9 * L.lamp), glow=True)


def mist(cv, t, L, shade):
    """morning mist: slow wisps lying on the water, a paler paper and a few pale strokes, a veil on what is under"""
    p = TAU * t / LOOP
    f = np.sin(0.045 * X + 0.9 * np.sin(0.085 * Y + p) + p) + np.sin(0.110 * Y - 0.030 * X + 1.3 * np.sin(0.05 * X - p) + 2.0)
    f += 0.5 * np.sin(0.16 * X + 0.31 * Y - 2 * p)
    line, lean, soft = shade                                # the mist keeps off the reeds' shadows
    m = L.mist * smooth(0.60, 1.85, f) * (0.35 + 0.65 * smooth(-12, 6, -shore(X, Y))) * (1 - 0.4 * soft * min(1.0, 1.6 * L.sun)) * (line == 0)
    pale = np.array([0.74, 0.84, 0.90])
    cv.b += 0.20 * m[..., None] * pale
    cv.c = cv.c * (1 - 0.30 * m[..., None]) + 0.24 * m[..., None] * pale * (cv.g > 0)[..., None]
    wisp = (cv.z == 0) & (HASH2 < 0.62 * m) & (m > 0.2) & (line == 0)
    tilt = np.sin(0.5 * X + 0.9 * Y + 2 * p)
    cv.layer = 0
    cv.put(wisp, np.where(tilt > 0.5, GI["~"], np.where(tilt < -0.6, GI["\""], GI["-"])), pale * (0.30 + 0.60 * m)[..., None], glow=True)


def fireflies(cv, t, L):
    """a few fireflies over the reeds: each flies a small loop of its own and breathes its light"""
    p = TAU * t / LOOP
    for x0, y0, rx, ry, ka, kb, ph, kk in FLIES:
        b = L.flies * max(0.0, 0.3 + 0.8 * math.sin(kk * p + ph)) ** 1.5
        if b < 0.08:
            continue
        x, y = x0 + rx * math.sin(ka * p + ph), y0 + ry * math.sin(kb * p + 1.7 * ph)
        col = np.array([0.80, 1.0, 0.30]) * min(1.0, 0.35 + b)
        cv.dot(x, y, "*" if b > 0.55 else "+" if b > 0.3 else "·", col, True)
        cv.b += (0.20 * b * np.exp(-np.hypot(X - x, Y - y) / 3.0))[..., None] * np.array([0.6, 1.0, 0.2])


def grade(cv, L, sunf, caus):
    """the light of the hour falls on everything that does not shine by itself: shade and sun as far as
    a thing faces it, the caustic net over the koi, the lantern's warmth on whatever is near it"""
    koi = cv.z == 1
    d = np.hypot(X - LAMP[0], Y - LAMP[1])
    lamp = L.lamp * np.where(koi, 1.5 * np.exp(-d / 48), 1.25 * np.exp(-d / 24))
    sun = np.where(koi, 0.55 * sunf + 1.5 * caus, sunf * cv.s)
    lgt = L.amb + L.sunc * sun[..., None] + LAMPC * lamp[..., None]
    lgt = lgt + np.where(koi, 0.45 * L.moon, 0.16 * L.moon)[..., None] * np.array([0.30, 0.38, 0.55])
    lgt = np.where(koi[..., None], lgt + 0.35 * (lgt.max(-1, keepdims=True) - lgt), lgt)      # a wet back throws some of the light straight back
    lit = cv.c * lgt
    grey = lit.mean(-1, keepdims=True)                           # low warm sun makes the koi glow
    lit = np.where(koi[..., None], (grey + (lit - grey) * (1 + 0.25 * L.glow)) * (1 + 0.08 * L.glow), lit)
    cv.c = np.where(cv.e[..., None], cv.c, lit)
    cv.b += 0.11 * L.glow * koi[..., None] * cv.c
    land = cv.z == 3
    cv.b = np.where(land[..., None], np.array([0.52, 0.60, 0.48]) * lgt, cv.b)
    cv.b += (L.lamp * 0.24 * np.exp(-d / 13))[..., None] * LAMPC
    # the koi are under water: in clear light each lays a soft shadow on the bottom, away from the sun
    off = L.cast * 2.2 + np.array([1.0, 1.6])
    under = np.roll(koi, (int(round(off[1] / ASPECT)), int(round(off[0]))), (0, 1)) & (cv.z == 0)
    k = 0.55 * L.sun * under[..., None]
    cv.c, cv.b = cv.c * (1 - k), cv.b * (1 - 0.8 * k)


# ---------------------------------------------------------------- characters to pixels
def make_atlas():
    try:
        font = ImageFont.truetype(FONT, 13)
    except OSError:
        # Keep the Windows Consolas font on the user's machine; this fallback
        # also lets the preview render in Linux-based environments.
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13)
    out = np.zeros((len(CHARS), CH, CW), np.float32)
    for i, ch in enumerate(CHARS):
        im = Image.new("L", (CW, CH), 0)
        ImageDraw.Draw(im).text((CW / 2, 10), ch, font=font, fill=255, anchor="ms")
        out[i] = np.asarray(im) / 255
    return out


ATLAS = make_atlas()
def pixels(cv):
    """the paper first, in its soft tones, then every cell's glyph in its colour; the bright ones bleed a little"""
    ink = ATLAS[cv.g].transpose(0, 2, 1, 3).reshape(PH, PW)[..., None]
    col = np.repeat(np.repeat(cv.c, CH, 0), CW, 1)
    img = col * ink
    paper = np.stack([np.asarray(Image.fromarray((box(cv.b[..., k], 1) * cv.k).astype(np.float32), "F").resize((PW, PH), Image.BICUBIC))
                      for k in range(3)], -1)
    lum = cv.c.max(-1, keepdims=True)
    under = Image.fromarray((np.clip(cv.c * lum * (cv.g > 0)[..., None], 0, 1) * 255).astype(np.uint8))
    under = np.asarray(under.filter(ImageFilter.GaussianBlur(0.8)).resize((PW, PH), Image.BICUBIC)) / 255
    small = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((PW // 3, PH // 3), Image.BILINEAR)
    halo = np.asarray(small.filter(ImageFilter.GaussianBlur(2.2)).resize((PW, PH), Image.BILINEAR)) / 255
    cut = np.repeat(np.repeat(np.where(cv.k < 1, 0.96, 0.6), CH, 0), CW, 1)[..., None]      # a shadow's glyph is cut dark into the paper
    paper = np.clip(paper * 0.72 + np.array([0.015, 0.025, 0.040]), 0, 1)
    img = img * 0.96
    out = paper * (1 - cut * ink) + img + 0.035 * under + 0.045 * halo
    out += (np.random.default_rng(1).random((PH, PW, 1)) - 0.5) / 255          # no banding in the soft tones
    # Slightly deeper exposure: keep the pastel palette, but stop the water and blossoms
    # from looking washed out on a bright display.
    out = np.clip(out * 0.90, 0, 1)
    return Image.fromarray((out * 255).astype(np.uint8))


def readout(cv, text):
    for i, ch in enumerate(text):
        cv.g[ROWS - 2, 2 + i], cv.c[ROWS - 2, 2 + i] = GI.get(ch, 0), (0.55, 0.80, 0.85)


class Pond:
    def __init__(self, warm=12.0):
        self.koi = [Koi(UTSURI, 45.0, lap_b, 36, 0.80, 1.0, deep=0.94), Koi(KOHAKU, 50.0, lap_a, 32, 0.0, 0.0)]
        self.water, self.now, self.warm = Water(), None, warm

    def frame(self, t, label=True):
        """advance the water to time t, then draw the pond from the bottom up and let the hour light it"""
        if self.now is None or t < self.now - 1e-6:
            self.water, self.now = Water(), t - self.warm
        while self.now < t - 1e-6:
            self.water.step(self.now % LOOP, self.koi)
            self.now += DT
        t = t % LOOP
        L = light(t)
        cv = Grid(L.paper)
        h, sx, sy, env, fx, fy = self.water.fields()
        shade = shadows(t, L)
        pool = dapple(X, Y, t)
        sunf = L.sun * (pool + (1 - pool) * L.open) * (1 - np.maximum(0.5 * shade[2], 0.9 * shade[0]))
        wv = wavelets(t, sy)
        caus = draw_water(cv, t, L, sunf, shade, wv)
        draw_ripples(cv, t, L, h, env, fx, fy, sunf)
        draw_sky(cv, t, L, sx, sy, wv, sunf)
        draw_falling_petals(cv, t)
        bx, by = X + 7 * sx, Y + 7 * sy                         # the surface bends what is under it
        for k in self.koi:
            k.draw(cv, t, bx, by)
        cv.layer = 2
        draw_drift(cv, t, self.water)
        draw_pads(cv, t, L, self.water)
        draw_lotus(cv, t, self.water)
        cv.layer = 3
        draw_bank(cv, t, L)
        draw_sakura_tree(cv, t)
        draw_reeds(cv, t)
        draw_spout(cv, t)
        draw_lamp(cv, t, L)
        grade(cv, L, sunf, caus)
        mist(cv, t, L, shade)
        cv.layer = 3
        fireflies(cv, t, L)
        rings = len(self.koi) + sum((t - d[0]) % LOOP < 2.5 for d in DROPS)          # two tails, and every drop still ringing
        self.info = dict(clock=L.clock, name=L.name, rings=rings, chars=int((cv.g > 0).sum()))
        text = "%02d:%02d %s · fins %.1f Hz · ripples %d · chars %d" % (int(L.clock), int(L.clock % 1 * 60), L.name, self.koi[1].beats / LOOP, rings, self.info["chars"])
        if label:
            cv.put(np.s_[ROWS - 3:, :len(text) + 4], 0, 0, glow=True)
            cv.b[ROWS - 3:, :len(text) + 4] *= 0.4
            readout(cv, text)
        return pixels(cv), text


if __name__ == "__main__":
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    img, text = Pond().frame(t)
    img.save(sys.argv[1] if len(sys.argv) > 1 else "pond.png")
    print(text)