
from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import sys
import textwrap
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, List, Optional, Tuple

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

# ======================================================================
# CONFIGURATION
# ======================================================================

FPS = 24
TAU = math.tau

# Camera: we look at the orbital plane from ELEV above it.
ELEV = math.radians(38)
SIN_E, COS_E = math.sin(ELEV), math.cos(ELEV)

RAMP = " .:-=+*#%@"          # shading ramp, dark -> light
SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16]

RESET = "\033[0m"
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"
ALT_ON = "\033[?1049h"
ALT_OFF = "\033[?1049l"

RGB = Tuple[float, float, float]


# ======================================================================
# COLOUR HELPERS
# ======================================================================

def _detect_truecolor() -> bool:
    ct = os.environ.get("COLORTERM", "").lower()
    return "truecolor" in ct or "24bit" in ct or bool(os.environ.get("WT_SESSION"))


TRUECOLOR = _detect_truecolor()


def mix(a: RGB, b: RGB, t: float) -> RGB:
    return (a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t)


def ramp(stops, v: float) -> RGB:
    """Piece-wise linear colour gradient. stops = [(pos, rgb), ...]"""
    if v <= stops[0][0]:
        return stops[0][1]
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if v <= p1:
            return mix(c0, c1, (v - p0) / (p1 - p0))
    return stops[-1][1]


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = (x - e0) / (e1 - e0)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


def pk(c: RGB, k: float = 1.0) -> int:
    """Pack an RGB float tuple (scaled by k) into a quantised int."""
    r = min(255, max(0, int(c[0] * k))) & 0xFC
    g = min(255, max(0, int(c[1] * k))) & 0xFC
    b = min(255, max(0, int(c[2] * k))) & 0xFC
    return (r << 16) | (g << 8) | b


def _rgb_to_256(r: int, g: int, b: int) -> int:
    if abs(r - g) < 10 and abs(g - b) < 10:
        gray = (r + g + b) // 3
        if gray < 8:
            return 16
        if gray > 246:
            return 231
        return 232 + (gray - 8) * 24 // 239
    return 16 + 36 * round(r / 255 * 5) + 6 * round(g / 255 * 5) + round(b / 255 * 5)


@lru_cache(maxsize=None)
def sgr(packed: int) -> str:
    r, g, b = (packed >> 16) & 255, (packed >> 8) & 255, packed & 255
    if TRUECOLOR:
        return f"\033[38;2;{r};{g};{b}m"
    return f"\033[38;5;{_rgb_to_256(r, g, b)}m"


# ======================================================================
# NOISE (value noise + fBm) - used for procedural planet surfaces
# ======================================================================

_P = list(range(256))
random.Random(1969).shuffle(_P)
_P = _P * 2


def noise3(x: float, y: float, z: float) -> float:
    """3-D value noise in [0, 1]."""
    xi = math.floor(x)
    yi = math.floor(y)
    zi = math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u = xf * xf * (3 - 2 * xf)
    v = yf * yf * (3 - 2 * yf)
    w = zf * zf * (3 - 2 * zf)
    xi &= 255
    yi &= 255
    zi &= 255
    P = _P
    a = P[xi] + yi
    b = P[xi + 1] + yi
    aa, ab = P[a] + zi, P[a + 1] + zi
    ba, bb = P[b] + zi, P[b + 1] + zi

    x00 = P[aa] + (P[ba] - P[aa]) * u
    x10 = P[ab] + (P[bb] - P[ab]) * u
    x01 = P[aa + 1] + (P[ba + 1] - P[aa + 1]) * u
    x11 = P[ab + 1] + (P[bb + 1] - P[ab + 1]) * u
    y0 = x00 + (x10 - x00) * v
    y1 = x01 + (x11 - x01) * v
    return (y0 + (y1 - y0) * w) / 255.0


def fbm(x: float, y: float, z: float, octaves: int = 3) -> float:
    total, amp, norm = 0.0, 0.5, 0.0
    for _ in range(octaves):
        total += amp * noise3(x, y, z)
        norm += amp
        x *= 2.03
        y *= 2.03
        z *= 2.03
        amp *= 0.5
    return total / norm


# ======================================================================
# PLANET TEXTURES
#   signature: tex(x, y, z, spin) -> RGB
#   (x, y, z) = point on unit sphere, already rotated by the planet's spin
#   y is "up" (north pole = +1)
# ======================================================================

def tex_earth(x, y, z, spin):
    h = fbm(x * 2.1 + 3.0, y * 2.1, z * 2.1, 4)
    land = h > 0.52
    lat = abs(y)
    if land:
        e = min(1.0, (h - 0.52) / 0.30)
        col = ramp([(0.0, (52, 128, 56)), (0.45, (96, 146, 62)),
                    (0.75, (150, 122, 82)), (1.0, (205, 195, 180))], e)
        if lat < 0.35:                                   # tropics: a little jungle
            col = mix(col, (30, 100, 45), 0.35)
        elif 0.35 < lat < 0.55 and h < 0.60:             # desert belts
            col = mix(col, (196, 168, 100), 0.45)
    else:
        d = h / 0.52
        col = mix((6, 24, 92), (28, 104, 196), d * d)
    if lat > 0.87 or (land and lat > 0.78):              # polar ice
        col = mix(col, (240, 246, 252), smoothstep(0.78, 0.9, lat))
    # drifting cloud deck (rotates at a slightly different rate)
    c, s = math.cos(spin * 0.35), math.sin(spin * 0.35)
    cx, cz = x * c + z * s, -x * s + z * c
    cl = fbm(cx * 3.0 + 11.0, y * 3.6, cz * 3.0, 3)
    if cl > 0.60:
        col = mix(col, (255, 255, 255), min(0.9, (cl - 0.60) * 5))
    return col


def tex_mars(x, y, z, spin):
    n = fbm(x * 3.2, y * 3.2, z * 3.2, 4)
    col = mix((196, 100, 62), (122, 58, 40), smoothstep(0.42, 0.68, n))
    if abs(y) > 0.9:
        col = mix(col, (240, 232, 226), smoothstep(0.9, 0.96, abs(y)))
    return col


def tex_venus(x, y, z, spin):
    w = fbm(x * 2 + math.sin(y * 5 + spin) * 0.5, y * 4, z * 2, 3)
    return mix((226, 188, 118), (252, 236, 186), w)


def tex_mercury(x, y, z, spin):
    n = fbm(x * 5.0, y * 5.0, z * 5.0, 4)
    g = 95 + n * 110
    col = (g * 1.03, g * 0.98, g * 0.92)
    crater = noise3(x * 9.0 + 5, y * 9.0, z * 9.0)
    if crater < 0.2:
        col = mix(col, (60, 58, 56), 0.5)
    return col


def tex_jupiter(x, y, z, spin):
    warp = fbm(x * 2.0, y * 6.0, z * 2.0, 3)
    band = math.sin(y * 11.0 + warp * 2.4) * 0.5 + 0.5
    col = ramp([(0.0, (150, 94, 58)), (0.35, (206, 160, 114)),
                (0.65, (238, 218, 188)), (1.0, (182, 122, 80))], band)
    # Great Red Spot
    lon = math.atan2(x, z)
    dl = (lon + math.pi) % TAU - math.pi
    e = (dl / 0.34) ** 2 + ((y + 0.30) / 0.12) ** 2
    if e < 1.0:
        col = mix(col, (190, 66, 44), 1.0 - e * e)
    return col


def tex_saturn(x, y, z, spin):
    warp = fbm(x * 1.5, y * 5.0, z * 1.5, 2)
    band = math.sin(y * 9.0 + warp * 1.6) * 0.5 + 0.5
    return mix((206, 178, 126), (238, 224, 180), band)


def tex_uranus(x, y, z, spin):
    band = math.sin(y * 14.0) * 0.5 + 0.5
    return mix((136, 212, 222), (168, 232, 236), band * 0.6)


def tex_neptune(x, y, z, spin):
    warp = fbm(x * 2.0, y * 5.0, z * 2.0, 3)
    streak = math.sin(y * 13.0 + warp * 3.0) * 0.5 + 0.5
    col = mix((30, 58, 184), (84, 134, 240), streak * streak)
    lon = math.atan2(x, z)
    dl = (lon + math.pi) % TAU - math.pi
    e = (dl / 0.35) ** 2 + ((y + 0.32) / 0.16) ** 2
    if e < 1.0:
        col = mix(col, (14, 24, 100), 1.0 - e)
    return col


def tex_flat(color: RGB) -> Callable:
    def f(x, y, z, spin):
        n = noise3(x * 6, y * 6, z * 6)
        return mix(color, (color[0] * 0.6, color[1] * 0.6, color[2] * 0.6), n * 0.6)
    return f


# ======================================================================
# CELESTIAL DATA
# ======================================================================

@dataclass
class Moon:
    name: str
    dist: float                 # orbit radius in planet radii
    omega: float                # rad / sim-second
    color: RGB
    big: bool = False           # drawn as a tiny sphere in focus view
    phase: float = 0.0


@dataclass
class Body:
    name: str
    au: float                   # real distance (drives orbital speed)
    orbit: float                # display orbit radius, 0..1 (compressed)
    size: float                 # display radius (rows, at a 30-row terminal)
    spin: float                 # texture rotation rad / sim-second (<0 = retrograde)
    tex: Callable
    color: RGB                  # label colour
    kind: str
    diameter: str
    day: str
    year: str
    moons_txt: str
    temp: str
    blurb: str
    moons: List[Moon] = field(default_factory=list)
    rings: bool = False
    phase: float = 0.0

    @property
    def omega(self) -> float:
        # Kepler-ish, but time-compressed so Neptune still visibly moves
        return 0.32 / self.au ** 0.6


_rng = random.Random(2026)


def _moon(name, dist, omega, color, big=False):
    return Moon(name, dist, omega, color, big, _rng.random() * TAU)


BODIES: List[Body] = [
    Body("Mercury", 0.39, 0.20, 0.9, 0.12, tex_mercury, (200, 195, 188),
         "Terrestrial planet", "4,879 km", "58.6 Earth days", "88 Earth days",
         "0", "167 C avg (-180 to 430)",
         "The smallest planet and closest to the Sun. Its heavily cratered "
         "surface looks a lot like our Moon.",
         phase=3.9),
    Body("Venus", 0.72, 0.29, 1.4, -0.08, tex_venus, (236, 210, 140),
         "Terrestrial planet", "12,104 km", "243 Earth days (retro)", "225 Earth days",
         "0", "464 C",
         "The hottest planet. A runaway greenhouse effect under thick sulfuric "
         "acid clouds. It spins backwards.",
         phase=0.6),
    Body("Earth", 1.00, 0.38, 1.5, 1.2, tex_earth, (80, 170, 255),
         "Terrestrial planet", "12,742 km", "23 h 56 m", "365.25 days",
         "1", "15 C avg",
         "The only known world with life and liquid surface water. Oceans "
         "cover about 71% of its surface.",
         moons=[_moon("Moon", 2.3, 1.1, (200, 200, 196), True)],
         phase=2.5),
    Body("Mars", 1.52, 0.47, 1.1, 1.15, tex_mars, (240, 120, 80),
         "Terrestrial planet", "6,779 km", "24 h 37 m", "687 Earth days",
         "2", "-65 C avg",
         "A cold desert world home to Olympus Mons, the tallest volcano in "
         "the solar system.",
         moons=[_moon("Phobos", 1.7, 2.8, (160, 150, 140)),
                _moon("Deimos", 2.2, 1.7, (170, 160, 150))],
         phase=5.1),
    Body("Jupiter", 5.20, 0.63, 3.3, 2.9, tex_jupiter, (240, 170, 100),
         "Gas giant", "139,820 km", "9 h 56 m", "11.9 Earth years",
         "95+", "-110 C (cloud tops)",
         "The largest planet. Its Great Red Spot is a storm bigger than "
         "Earth that has raged for centuries.",
         moons=[_moon("Io", 1.7, 1.9, (232, 206, 80), True),
                _moon("Europa", 2.0, 1.4, (226, 214, 190), True),
                _moon("Ganymede", 2.35, 1.0, (170, 160, 150), True),
                _moon("Callisto", 2.75, 0.7, (120, 108, 96), True)],
         phase=3.7),
    Body("Saturn", 9.58, 0.77, 2.8, 2.7, tex_saturn, (238, 222, 160),
         "Gas giant", "116,460 km", "10 h 34 m", "29.4 Earth years",
         "270+", "-140 C (cloud tops)",
         "Famous for its spectacular rings of ice and rock. Saturn is less "
         "dense than water.",
         moons=[_moon("Titan", 3.0, 0.6, (216, 150, 70), True)],
         rings=True, phase=0.3),
    Body("Uranus", 19.2, 0.89, 2.0, -1.7, tex_uranus, (140, 230, 235),
         "Ice giant", "50,724 km", "17 h 14 m (retro)", "84 Earth years",
         "28", "-195 C",
         "An ice giant tipped on its side at 98 degrees, so it rolls around "
         "the Sun like a ball.",
         moons=[_moon("Titania", 2.0, 1.1, (170, 165, 160)),
                _moon("Oberon", 2.5, 0.8, (150, 140, 135))],
         phase=5.6),
    Body("Neptune", 30.1, 1.00, 2.0, 1.8, tex_neptune, (90, 140, 255),
         "Ice giant", "49,244 km", "16 h 6 m", "164.8 Earth years",
         "16", "-200 C",
         "The windiest world, with supersonic storms of up to 2,000 km/h. "
         "Discovered by mathematics before it was seen.",
         moons=[_moon("Triton", 2.2, -0.9, (200, 190, 190), True)],
         phase=2.2),
]


# ======================================================================
# CANVAS (z-buffered character grid)
# ======================================================================

class Canvas:
    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.ch = [[" "] * cols for _ in range(rows)]
        self.fg = [[0] * cols for _ in range(rows)]
        self.z = [[-1e18] * cols for _ in range(rows)]

    def plot(self, x: int, y: int, ch: str, fg: int, z: float = 0.0):
        if 0 <= x < self.cols and 0 <= y < self.rows:
            zr = self.z[y]
            if z >= zr[x]:
                zr[x] = z
                self.ch[y][x] = ch
                self.fg[y][x] = fg

    def text(self, x: int, y: int, s: str, fg: int, z: float = 1e12):
        for i, c in enumerate(s):
            if c != " ":
                self.plot(x + i, y, c, fg, z)

    def fill(self, x: int, y: int, w: int, h: int, z: float = 1e12):
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                self.plot(xx, yy, " ", 0, z)

    def render(self) -> str:
        out = []
        for y in range(self.rows):
            parts, last = [], -1
            row_ch, row_fg = self.ch[y], self.fg[y]
            for x in range(self.cols):
                c = row_ch[x]
                if c == " ":
                    parts.append(" ")
                    continue
                f = row_fg[x]
                if f != last:
                    parts.append(sgr(f))
                    last = f
                parts.append(c)
            out.append("".join(parts) + RESET)
        return "\033[H" + "\n".join(out)


# ======================================================================
# DRAWING PRIMITIVES
# ======================================================================

@lru_cache(maxsize=64)
def sphere_pixels(R: int):
    """Pre-computed unit-sphere samples for a sphere of radius R rows.
    Terminal cells are ~2x taller than wide, so x spans 2R on each side."""
    pts = []
    edge = 1.0 + 0.55 / R           # slightly fat so tiny planets still look round
    for py in range(-R, R + 1):
        for px in range(-2 * R, 2 * R + 1):
            nx = px / (2 * R)
            ny = -py / R            # y up
            d = nx * nx + ny * ny
            if d > edge:
                continue
            if d > 1.0:
                s = 1.0 / math.sqrt(d)
                nx, ny, nz = nx * s, ny * s, 0.0
            else:
                nz = math.sqrt(1.0 - d)
            pts.append((px, py, nx, ny, nz))
    return pts


def draw_sphere(cv: Canvas, cx: int, cy: int, R: int, tex: Callable,
                spin: float, L: Tuple[float, float, float], depth: float,
                ambient: float = 0.10):
    c, s = math.cos(spin), math.sin(spin)
    lx, ly, lz = L
    for px, py, nx, ny, nz in sphere_pixels(R):
        diff = (nx * lx + ny * ly + nz * lz + 0.08) / 1.08    # soft terminator
        if diff < 0.0:
            diff = 0.0
        # sun light + a gentle viewer-facing fill so the night side is still readable
        b = ambient + (1.0 - ambient) * diff + 0.38 * nz * (1.0 - diff)
        if b > 1.0:
            b = 1.0
        rx = nx * c + nz * s
        rz = -nx * s + nz * c
        col = tex(rx, ny, rz, spin)
        # surface brightness also drives the glyph, so continents / bands read
        # clearly even without colour
        lum = (col[0] * 0.30 + col[1] * 0.59 + col[2] * 0.11) / 255.0
        idx = int(min(1.0, b * (0.50 + 0.80 * lum)) * 9.99)
        if idx < 1:
            idx = 1
        cv.plot(cx + px, cy + py, RAMP[idx], pk(col, 0.22 + 0.78 * b),
                depth + nz * R)


def draw_rings(cv: Canvas, cx: int, cy: int, R: int, depth: float,
               tilt: float = 0.30, skew: float = -0.16, bright: float = 1.0):
    """Saturn-style ring system with C/B/A rings and the Cassini division.
    Back half sits behind the globe's z-range, front half in front of it."""
    cs, sn = math.cos(skew), math.sin(skew)
    k = 1.25
    while k < 2.18:
        if 1.86 < k < 1.93:                       # Cassini division
            k += 0.04
            continue
        if k < 1.50:
            col, ch, br = (150, 130, 100), ".", 0.55      # C ring (faint)
        elif k < 1.86:
            col, ch, br = (236, 214, 170), "=", 1.0       # B ring (bright)
        else:
            col, ch, br = (204, 186, 150), "-", 0.8       # A ring
        rx = R * 2.0 * k
        n = int(TAU * rx * 1.7) + 12
        packed = pk(col, br * bright)
        for i in range(n):
            a = TAU * i / n
            ox = math.cos(a) * rx
            oy = math.sin(a) * rx * 0.5 * tilt
            x = ox * cs - oy * sn
            y = ox * sn + oy * cs
            front = math.sin(a) > 0
            z = depth + (R + 1.0 if front else -(R + 1.0))
            cv.plot(int(round(cx + x)), int(round(cy + y)), ch, packed, z)
        k += 0.04


def draw_sun(cv: Canvas, cx: int, cy: int, R: int, t: float):
    # corona first (lowest z), then the boiling photosphere
    for py in range(-2 * R, 2 * R + 1):
        for px in range(-4 * R, 4 * R + 1):
            nx = px / (2 * R)
            ny = py / R
            r = math.hypot(nx, ny)
            if r <= 1.0:
                nz = math.sqrt(1.0 - r * r)
                n = fbm(nx * 2.4 + t * 0.12, ny * 2.4 - t * 0.08, t * 0.35, 3)
                v = min(1.0, max(0.0, 0.45 * nz + 0.75 * n))
                col = ramp([(0.0, (214, 70, 8)), (0.5, (255, 164, 28)),
                            (1.0, (255, 248, 190))], v)
                ch = "=+*%#@"[min(5, int(v * 6))]
                cv.plot(cx + px, cy + py, ch, pk(col), nz * R)
            elif r < 2.1:
                ang = math.atan2(ny, nx)
                flick = noise3(ang * 2.2 + t * 0.4, r * 3.0, t * 1.3)
                inten = (2.1 - r) / 1.1
                val = flick * inten
                if val > 0.30:
                    cv.plot(cx + px, cy + py, ":" if val > 0.5 else ".",
                            pk((255, 150, 40), min(1.0, val * 1.4)), -1.0)


# ======================================================================
# COMET (real Kepler orbit - fast at perihelion, slow at aphelion)
# ======================================================================

class Comet:
    a, e, w = 0.58, 0.74, 2.2        # semi-major axis, eccentricity, perihelion angle
    n = 0.08                         # mean motion
    m0 = 1.3

    def pos(self, t: float) -> Tuple[float, float]:
        M = (self.m0 + self.n * t) % TAU
        E = M
        for _ in range(7):
            E -= (E - self.e * math.sin(E) - M) / (1 - self.e * math.cos(E))
        x = self.a * (math.cos(E) - self.e)
        y = self.a * math.sqrt(1 - self.e ** 2) * math.sin(E)
        c, s = math.cos(self.w), math.sin(self.w)
        return x * c - y * s, x * s + y * c


# ======================================================================
# INPUT
# ======================================================================

def _tokenize(data: str) -> List[str]:
    out, i = [], 0
    while i < len(data):
        if data.startswith("\x1b[", i) and i + 2 < len(data):
            out.append({"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}.get(data[i + 2], "?"))
            i += 3
        elif data[i] == "\x1b":
            out.append("ESC")
            i += 1
        else:
            out.append(data[i])
            i += 1
    return out


class Keys:
    """Non-blocking keyboard on Windows, macOS and Linux."""

    def __enter__(self):
        self.ok = sys.stdin.isatty()
        if self.ok and os.name != "nt":
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.ok and os.name != "nt":
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self) -> List[str]:
        if not self.ok:
            return []
        keys: List[str] = []
        if os.name == "nt":
            while msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    keys.append({"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(code, "?"))
                elif ch == "\x1b":
                    keys.append("ESC")
                else:
                    keys.append(ch)
        else:
            while select.select([sys.stdin], [], [], 0)[0]:
                data = os.read(self.fd, 64).decode(errors="ignore")
                if not data:
                    break
                keys.extend(_tokenize(data))
        return keys


# ======================================================================
# SIMULATION / SCENE
# ======================================================================

class Simulation:
    def __init__(self):
        self.t = 0.0                    # simulation time
        self.speed_idx = 2
        self.paused = False
        self.focus: Optional[int] = None
        self.labels = True
        self.orbits = True
        self.comet = Comet()
        rng = random.Random(7)
        self.stars = [(rng.random(), rng.random(), rng.random() * TAU,
                       rng.uniform(0.6, 3.0),
                       rng.choice([(255, 255, 255), (255, 255, 255), (170, 195, 255),
                                   (255, 220, 170)]))
                      for _ in range(170)]
        # asteroid belt (between Mars and Jupiter)
        self.belt = []
        for _ in range(340):
            o = rng.uniform(0.535, 0.585)
            self.belt.append((o, rng.random() * TAU,
                              0.32 / (2.0 + (o - 0.5) * 12) ** 0.6,
                              rng.choice([".", ".", ".", ",", ":"]),
                              rng.randint(90, 150)))

    # ---------------- input ----------------
    @property
    def speed(self):
        return SPEEDS[self.speed_idx]

    def handle(self, key: str) -> bool:
        """Returns False to quit."""
        if key in ("q", "Q"):
            return False
        if key == " ":
            self.paused = not self.paused
        elif key in ("+", "="):
            self.speed_idx = min(len(SPEEDS) - 1, self.speed_idx + 1)
        elif key in ("-", "_"):
            self.speed_idx = max(0, self.speed_idx - 1)
        elif key in ("l", "L"):
            self.labels = not self.labels
        elif key in ("o", "O"):
            self.orbits = not self.orbits
        elif key in "12345678" and key:
            self.focus = int(key) - 1
        elif key in ("0", "ESC"):
            self.focus = None
        elif key in ("RIGHT", "UP", "]", "."):
            self.focus = 0 if self.focus is None else (self.focus + 1) % len(BODIES)
        elif key in ("LEFT", "DOWN", "[", ","):
            self.focus = len(BODIES) - 1 if self.focus is None else (self.focus - 1) % len(BODIES)
        return True

    def step(self, dt: float):
        if not self.paused:
            self.t += dt * self.speed

    # ---------------- scene ----------------
    def frame(self, cols: int, rows: int) -> str:
        cv = Canvas(cols, rows)
        self.draw_stars(cv)
        if self.focus is None:
            self.draw_overview(cv)
        else:
            self.draw_focus(cv, BODIES[self.focus])
        self.draw_hud(cv)
        return cv.render()

    def draw_stars(self, cv: Canvas):
        for u, v, ph, sp, col in self.stars:
            b = math.sin(self.t * sp * 0.7 + ph)
            x, y = int(u * cv.cols), int(v * cv.rows)
            if b > 0.75:
                cv.plot(x, y, "*", pk(col), -1e9)
            elif b > 0.0:
                cv.plot(x, y, ".", pk(col, 0.55 + 0.45 * b), -1e9)

    # ---------------- system overview ----------------
    def draw_overview(self, cv: Canvas):
        cols, rows = cv.cols, cv.rows
        cx, cy = cols // 2, rows // 2
        Rmax = min(cols * 0.46, rows * 0.46 / (0.5 * SIN_E))
        unit = max(0.75, min(2.2, min(rows / 30, cols / 95)))
        t = self.t

        def project(X, Z):
            """orbital-plane offset (cells) -> screen x, y, depth"""
            return cx + X, cy + Z * 0.5 * SIN_E, Z * 0.5 * COS_E

        # --- orbit guides
        if self.orbits:
            for b in BODIES:
                Rc = b.orbit * Rmax
                n = int(TAU * Rc * 1.3) + 24
                for i in range(0, n, 2):
                    a = TAU * i / n
                    sx, sy, d = project(math.cos(a) * Rc, math.sin(a) * Rc)
                    front = 0.55 + 0.45 * math.sin(a)
                    cv.plot(int(round(sx)), int(round(sy)), ".",
                            pk((70, 80, 120), 0.45 + 0.55 * front), d - 2.0)
            # comet path
            for i in range(0, 260, 3):
                tt = (i / 260) * TAU / Comet.n
                px_, pz_ = self.comet.pos(tt - self.comet.m0 / Comet.n)
                sx, sy, d = project(px_ * Rmax, pz_ * Rmax)
                cv.plot(int(round(sx)), int(round(sy)), ".", pk((50, 70, 90)), d - 2.0)

        # --- sun
        sun_r = max(2, int(rows * 0.075))
        draw_sun(cv, cx, cy, sun_r, t)

        # --- asteroid belt
        for o, ph, om, ch, g in self.belt:
            a = ph + om * t
            sx, sy, d = project(math.cos(a) * o * Rmax, math.sin(a) * o * Rmax)
            cv.plot(int(round(sx)), int(round(sy)), ch, pk((g, g * 0.95, g * 0.88)), d)

        # --- planets
        for b in BODIES:
            a = b.phase + b.omega * t
            ca, sa = math.cos(a), math.sin(a)
            Rc = b.orbit * Rmax
            X, Z = ca * Rc, sa * Rc
            sx, sy, depth = project(X, Z)
            x, y = int(round(sx)), int(round(sy))
            R = max(1, int(b.size * unit + 0.5))

            # light: planet -> sun, expressed in view space (x right, y up, z to viewer)
            L = (-ca, SIN_E * sa, -COS_E * sa)

            if b.rings:
                draw_rings(cv, x, y, R, depth)
            draw_sphere(cv, x, y, R, b.tex, b.spin * t, L, depth)

            for m in b.moons:
                ma = m.phase + m.omega * t
                mx, my, md = project(X + math.cos(ma) * m.dist * R * 2.0,
                                     Z + math.sin(ma) * m.dist * R * 2.0)
                cv.plot(int(round(mx)), int(round(my)), "o" if m.big else ".",
                        pk(m.color), md + 0.5)

            if self.labels:
                lab = b.name
                ly = y + R + 1
                if ly < rows:
                    cv.text(x - len(lab) // 2, ly, lab, pk(b.color, 0.9))

        # --- comet
        ex, ez = self.comet.pos(t)
        X, Z = ex * Rmax, ez * Rmax
        sx, sy, d = project(X, Z)
        r = math.hypot(ex, ez)
        ux, uz = (X / (r * Rmax), Z / (r * Rmax)) if r > 1e-6 else (1, 0)
        tail = max(3.0, min(22.0, 2.4 / max(r, 0.08)))
        i = 1.0
        while i < tail:
            tx, ty, td = project(X + ux * i, Z + uz * i)
            f = 1.0 - i / tail
            cv.plot(int(round(tx)), int(round(ty)), ":" if f > 0.55 else ".",
                    pk(mix((40, 70, 110), (200, 230, 255), f)), d - 0.3)
            i += 0.8
        cv.plot(int(round(sx)), int(round(sy)), "O", pk((255, 255, 255)), d + 1.0)
        if self.labels:
            cv.text(int(round(sx)) + 2, int(round(sy)) - 1, "comet", pk((150, 200, 240)))

    # ---------------- planet focus ----------------
    def draw_focus(self, cv: Canvas, b: Body):
        cols, rows = cv.cols, cv.rows
        t = self.t
        panel_w = min(42, max(30, cols // 2 - 2))
        avail = cols - panel_w - 3
        cx, cy = avail // 2 + 1, rows // 2

        def fdist(m: Moon) -> float:          # compressed orbit radius for the close-up
            return 1.3 + 0.55 * (m.dist - 1.5)

        reach = 1.15
        if b.rings:
            reach = max(reach, 2.25)
        if b.moons:
            reach = max(reach, max(fdist(m) for m in b.moons) + 0.25)
        R = int(max(2, min(rows * 0.30, avail / (4.0 * reach))))

        L = (-0.62, 0.30, 0.72)
        Ln = math.sqrt(sum(v * v for v in L))
        L = tuple(v / Ln for v in L)

        def project(X, Z):
            return cx + X, cy + Z * 0.5 * 0.62, Z * 0.5 * 0.78

        # moon orbit guides
        if self.orbits:
            for m in b.moons:
                rc = fdist(m) * R * 2.0
                n = int(TAU * rc * 1.3) + 24
                for i in range(0, n, 2):
                    a = TAU * i / n
                    sx, sy, d = project(math.cos(a) * rc, math.sin(a) * rc)
                    cv.plot(int(round(sx)), int(round(sy)), ".", pk((60, 70, 100)), d - 5)

        if b.rings:
            draw_rings(cv, cx, cy, R, 0.0, tilt=0.42)
        draw_sphere(cv, cx, cy, R, b.tex, b.spin * t, L, 0.0)

        for m in b.moons:
            ma = m.phase + m.omega * t
            mx, my, md = project(math.cos(ma) * fdist(m) * R * 2.0,
                                 math.sin(ma) * fdist(m) * R * 2.0)
            mxi, myi = int(round(mx)), int(round(my))
            if m.big:
                draw_sphere(cv, mxi, myi, 1, tex_flat(m.color), 0.0, L, md + 0.5, 0.2)
            else:
                cv.plot(mxi, myi, "o", pk(m.color), md + 0.5)
            if self.labels:
                cv.text(mxi - len(m.name) // 2, myi + 2, m.name, pk(m.color, 0.75))

        # ----- info panel -----
        h = 17
        x0 = cols - panel_w - 1
        y0 = max(1, (rows - h) // 2)
        cv.fill(x0, y0, panel_w, h)
        edge = pk((90, 110, 160))
        cv.text(x0, y0, "+" + "-" * (panel_w - 2) + "+", edge)
        cv.text(x0, y0 + h - 1, "+" + "-" * (panel_w - 2) + "+", edge)
        for yy in range(y0 + 1, y0 + h - 1):
            cv.plot(x0, yy, "|", edge, 1e12)
            cv.plot(x0 + panel_w - 1, yy, "|", edge, 1e12)

        title = pk(b.color)
        label = pk((140, 150, 175))
        value = pk((225, 230, 240))
        idx = BODIES.index(b) + 1
        cv.text(x0 + 2, y0 + 1, b.name.upper(), title)
        tag = f"< {idx}/{len(BODIES)} >"
        cv.text(x0 + panel_w - len(tag) - 2, y0 + 1, tag, pk((110, 120, 150)))
        cv.text(x0 + 2, y0 + 2, b.kind, pk((150, 160, 185)))
        rows_ = [("Diameter", b.diameter), ("Day", b.day), ("Year", b.year),
                 ("From Sun", f"{b.au:.2f} AU"), ("Moons", b.moons_txt),
                 ("Temp", b.temp)]
        for i, (k, v) in enumerate(rows_):
            cv.text(x0 + 2, y0 + 4 + i, f"{k:<9}", label)
            cv.text(x0 + 11, y0 + 4 + i, v[:panel_w - 13], value)
        for i, line in enumerate(textwrap.wrap(b.blurb, panel_w - 4)[:5]):
            cv.text(x0 + 2, y0 + 11 + i, line, pk((180, 190, 210)))

    # ---------------- HUD ----------------
    def draw_hud(self, cv: Canvas):
        cols, rows = cv.cols, cv.rows
        years = BODIES[2].omega * self.t / TAU
        state = "PAUSED" if self.paused else f"x{self.speed:g}"
        top = f" SOLAR SYSTEM  |  speed {state}  |  {years:6.2f} Earth years "
        cv.fill(0, 0, cols, 1, 2e12)
        cv.fill(0, rows - 1, cols, 1, 2e12)
        cv.text(0, 0, top[:cols], pk((255, 210, 120)), 3e12)
        if self.focus is None:
            help_ = " [1-8] planet  [<][>] cycle  [space] pause  [+/-] speed  [l]abels  [o]rbits  [q]uit "
        else:
            help_ = " [<][>] prev/next  [0/Esc] system view  [space] pause  [+/-] speed  [l]abels  [q]uit "
        cv.text(0, rows - 1, help_[:cols], pk((120, 130, 160)), 3e12)


# ======================================================================
# MAIN LOOP
# ======================================================================

def main():
    global TRUECOLOR
    ap = argparse.ArgumentParser(description="ASCII solar system")
    ap.add_argument("--256", dest="force256", action="store_true",
                    help="force the 256-colour palette")
    ap.add_argument("--fps", type=int, default=FPS)
    args = ap.parse_args()
    if args.force256:
        TRUECOLOR = False

    if os.name == "nt":
        os.system("")                       # enable ANSI on old consoles
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    sim = Simulation()
    frame_time = 1.0 / max(1, args.fps)
    last_size = None

    sys.stdout.write(ALT_ON + HIDE_CURSOR + "\033[2J")
    try:
        with Keys() as keys:
            last = time.perf_counter()
            running = True
            while running:
                start = time.perf_counter()
                dt = min(0.1, start - last)
                last = start

                for k in keys.poll():
                    if not sim.handle(k):
                        running = False
                sim.step(dt)

                size = shutil.get_terminal_size((100, 35))
                if size != last_size:
                    sys.stdout.write("\033[2J")
                    last_size = size
                cols = max(60, size.columns - 1)
                rows = max(20, size.lines - 1)

                sys.stdout.write(sim.frame(cols, rows))
                sys.stdout.flush()

                spare = frame_time - (time.perf_counter() - start)
                if spare > 0:
                    time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(RESET + SHOW_CURSOR + ALT_OFF)
        sys.stdout.flush()
        print("\033[38;5;226m* Solar system simulation ended *\033[0m")


if __name__ == "__main__":
    main()
