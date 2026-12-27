"""Colours, fonts and icons shared by every page.

Each colour is a (light, dark) pair that customtkinter switches automatically.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont

Color = Tuple[str, str]

BACKGROUND: Color = ("#f2f4f8", "#10131a")
SIDEBAR: Color = ("#e6eaf1", "#0b0d13")
CARD: Color = ("#ffffff", "#181c26")
RAISED: Color = ("#eaeef4", "#232938")
RAISED_HOVER: Color = ("#dde3ec", "#2d3447")
SELECTED: Color = ("#b5e3d7", "#17705d")  # Readable under TEXT in both themes
ACTIVE_TAB: Color = ("#ffffff", "#232938")
BORDER: Color = ("#dbe1ea", "#252b39")
TEXT: Color = ("#1a1f2b", "#e9ebf1")
MUTED: Color = ("#5a6375", "#929bb0")
ACCENT: Color = ("#0b8f74", "#1fc9a4")
ACCENT_HOVER: Color = ("#097a63", "#19ad8d")
ON_ACCENT: Color = ("#ffffff", "#06231c")
WARNING: Color = ("#a86400", "#f2b04a")
DANGER: Color = ("#c93a3a", "#f07070")

_ASSETS = Path(__file__).resolve().parent.parent / "assets"
_ICON_PATH = _ASSETS / "icon.jpg"
WINDOW_ICON_PATH = _ASSETS / "icon.ico"
_GLYPH_FONTS = ("SegoeIcons.ttf", "segmdl2.ttf")  # Windows 11, then Windows 10
_OVERSAMPLE = 4  # Drawn large and shrunk, so icons stay sharp on scaled displays

GLYPHS = {
    "home": 0xE80F, "gestures": 0xE7C9, "practice": 0xE7FC, "cursor": 0xE962,
    "keyboard": 0xE765, "camera": 0xE722, "general": 0xE713, "phone": 0xE8EA, "lab": 0xE99A,
    "play": 0xE768, "stop": 0xE71A, "pause": 0xE769, "mini": 0xE8A7,
    "scroll": 0xE8CB, "check": 0xE73E,
}


@lru_cache(maxsize=None)
def font(size: int = 13, bold: bool = False) -> ctk.CTkFont:
    """Return a shared font.

    A discarded font calls Tk when it is cleaned up. Python may do that on the
    tracking thread, which would then freeze, so fonts are kept instead.
    """
    return ctk.CTkFont(family="Segoe UI", size=size, weight="bold" if bold else "normal")


def pick(color: Color) -> str:
    """Resolve a colour pair for plain Tk widgets, which know only one colour."""
    return color[1] if ctk.get_appearance_mode() == "Dark" else color[0]


def _draw(char: str, font_names: Tuple[str, ...], size: int, color: str) -> Image.Image:
    side = size * _OVERSAMPLE
    image = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    for name in font_names:
        try:
            typeface = ImageFont.truetype(name, int(side * 0.78))
        except OSError:
            continue
        ImageDraw.Draw(image).text(
            (side / 2, side / 2), char, font=typeface, fill=color, anchor="mm", embedded_color=True
        )
        break
    return image


@lru_cache(maxsize=None)
def glyph(name: str, size: int = 18, color: Color = TEXT) -> ctk.CTkImage:
    """Return a Windows system icon."""
    char = chr(GLYPHS[name])
    return ctk.CTkImage(
        light_image=_draw(char, _GLYPH_FONTS, size, color[0]),
        dark_image=_draw(char, _GLYPH_FONTS, size, color[1]),
        size=(size, size),
    )


@lru_cache(maxsize=None)
def emoji(char: str, size: int = 32) -> ctk.CTkImage:
    """Return a full-colour emoji, which Tk text can only draw in one colour."""
    image = _draw(char, ("seguiemj.ttf",), size, "#ffc83d")
    return ctk.CTkImage(light_image=image, dark_image=image, size=(size, size))


@lru_cache(maxsize=None)
def app_icon(size: int = 64) -> Image.Image:
    """Return the app artwork cropped to its rounded tile."""
    tile = Image.open(_ICON_PATH).convert("RGBA").crop((207, 207, 818, 818))
    mask = Image.new("L", tile.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *(n - 1 for n in tile.size)), 132, fill=255)
    tile.putalpha(mask)
    return tile.resize((size, size), Image.LANCZOS)
