"""Raster rendering of the ORIGINAL CAD linework (Pillow).

All drawing goes through an ``ImageFrame``: geometry is given in model metres and converted with
the frame's affine transform, so every pixel of every image is traceable to DXF coordinates.
Images are rendered from vector data at the resolution of each view (crops are not cut out of
a bigger raster), so a small crop keeps full detail."""
from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .coordinate_transform import ImageFrame


def rgb(hex_color: str, alpha: int | None = None):
    h = hex_color.lstrip("#")
    c = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return c if alpha is None else (*c, alpha)


_FONTS: dict[int, ImageFont.ImageFont] = {}


def font(size: int):
    size = max(8, int(size))
    if size not in _FONTS:
        try:
            _FONTS[size] = ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


class Canvas:
    def __init__(self, frame: ImageFrame, background: str = "#ffffff"):
        self.frame = frame
        self.img = Image.new("RGB", (frame.width, frame.height), rgb(background))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def px(self, pts) -> list[tuple[float, float]]:
        P = self.frame.to_px(np.asarray(pts, dtype=float).reshape(-1, 2))
        return [(float(x), float(y)) for x, y in P]

    def polyline(self, pts, color, width: int = 1, dash: float | None = None) -> None:
        P = self.px(pts)
        if len(P) < 2:
            return
        if not dash:
            self.draw.line(P, fill=color, width=max(1, int(width)), joint="curve" if width > 2 else None)
            return
        for a, b in zip(P, P[1:]):  # dashed: dash length in pixels
            L = float(np.hypot(b[0] - a[0], b[1] - a[1]))
            n = max(1, int(L / dash))
            for k in range(0, n, 2):
                t0, t1 = k / n, min(1.0, (k + 1) / n)
                self.draw.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                                (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=color, width=max(1, int(width)))

    def polygon(self, geom, fill=None, outline=None, width: int = 1) -> None:
        if geom is None or geom.is_empty:
            return
        polys = list(getattr(geom, "geoms", [geom]))
        for p in polys:
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            ext = self.px(p.exterior.coords)
            if len(ext) >= 3:
                self.draw.polygon(ext, fill=fill)
                if p.interiors and fill:
                    bg = self.img.getpixel((0, 0))
                    for ring in p.interiors:
                        r = self.px(ring.coords)
                        if len(r) >= 3:
                            self.draw.polygon(r, fill=bg)
                if outline:
                    self.draw.line(ext + ext[:1], fill=outline, width=max(1, int(width)))
                    for ring in p.interiors:
                        r = self.px(ring.coords)
                        self.draw.line(r + r[:1], fill=outline, width=max(1, int(width)))

    def text(self, xy_model, s: str, size_px: int, color, anchor: str = "lm", halo: bool = False) -> None:
        x, y = self.px([xy_model])[0]
        self.text_px((x, y), s, size_px, color, anchor, halo)

    def text_px(self, xy, s: str, size_px: int, color, anchor: str = "lm", halo: bool = False) -> None:
        f = font(size_px)
        if halo:
            self.draw.text(xy, s, fill=(255, 255, 255), font=f, anchor=anchor, stroke_width=max(2, size_px // 6),
                           stroke_fill=(255, 255, 255))
        self.draw.text(xy, s, fill=color, font=f, anchor=anchor)

    def rect_px(self, box, outline, width: int = 2, fill=None, dash: float | None = None) -> None:
        x0, y0, x1, y1 = box
        if dash:
            for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                L = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
                n = max(1, int(L / dash))
                for k in range(0, n, 2):
                    t0, t1 = k / n, min(1.0, (k + 1) / n)
                    self.draw.line([(a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                                    (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)], fill=outline, width=width)
            if fill:
                self.draw.rectangle(box, fill=fill)
        else:
            self.draw.rectangle(box, outline=outline, width=width, fill=fill)


def draw_original(cv: Canvas, prims: Iterable, color, line_px: int = 1, draw_text: bool = True,
                  highlight_raw: set | None = None, highlight_color=None) -> None:
    """Original linework. Hatches are drawn faint (outline only); texts optional."""
    mpp = cv.frame.metres_per_px
    hatch_col = tuple(min(255, c + (255 - c) * 2 // 3) for c in color[:3])
    for p in prims:
        if p.kind == "text":
            continue
        col = highlight_color if highlight_raw and p.raw_id in highlight_raw else (hatch_col if p.kind == "hatch" else color)
        cv.polyline(p.pts, col, line_px + (1 if highlight_raw and p.raw_id in highlight_raw else 0))
    if draw_text:
        for p in prims:
            if p.kind != "text" or not p.text:
                continue
            size = int(max(9, min(28, (p.height or 0.2) / mpp)))
            cv.text(p.pts[0], p.text.split("\n")[0][:40], size, color, anchor="ls")


def scale_bar(cv: Canvas, color=(0, 85, 204)) -> None:
    """1 m (or 5 m / 10 m on large views) scale bar, bottom-left."""
    mpp = cv.frame.metres_per_px
    length = next((L for L in (1, 2, 5, 10, 20, 50) if L / mpp >= 60), 50)
    x0, y = 14, cv.frame.height - 14
    cv.draw.line([(x0, y), (x0 + length / mpp, y)], fill=color, width=3)
    cv.text_px((x0, y - 6), f"{length} m", 13, color, anchor="ls", halo=True)


def draw_chunk_frame(cv: Canvas, ann, rcfg: dict) -> None:
    """Chunk views: fade everything outside the core, outline the core, draw the numbered question boxes."""
    if ann is None:
        return
    W, H = cv.frame.width, cv.frame.height
    core = getattr(ann, "core_box", None)
    if core is not None:
        x0, y0, x1, y1 = core
        P = cv.px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        a, b = min(p[0] for p in P), min(p[1] for p in P)
        c, d = max(p[0] for p in P), max(p[1] for p in P)
        fade = (255, 255, 255, 165)
        for box in ((0, 0, W, b), (0, d, W, H), (0, b, a, d), (c, b, W, d)):
            if box[2] > box[0] and box[3] > box[1]:
                cv.draw.rectangle(box, fill=fade)
        cv.rect_px((a, b, c, d), rgb(rcfg["colors"].get("core", "#203a8f")), width=2, dash=10)
    red = rgb(rcfg["colors"]["highlight"])
    boxes = []
    for label, bb in getattr(ann, "markers", None) or []:
        x0, y0, x1, y1 = bb
        P = cv.px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        a, b = min(p[0] for p in P) - 3, min(p[1] for p in P) - 3
        c, d = max(p[0] for p in P) + 3, max(p[1] for p in P) + 3
        cv.rect_px((a, b, c, d), red, width=3)
        boxes.append((label, a, b, c, d))
    # labels: the first free spot around each box (above, below, left, right), never on another label
    placed: list[tuple] = []
    lw, lh = 30, 19
    for label, a, b, c, d in boxes:
        w = 10 * len(label) + 4
        spots = [(a, b - lh - 1), (c - w, b - lh - 1), (a, d + 1), (c - w, d + 1), (a - w - 2, b), (c + 2, b),
                 (a - w - 2, d - lh), (c + 2, d - lh), (a + 2, b + 2)]
        best = None
        for x, y in spots:
            x = min(max(x, 0), W - w)
            y = min(max(y, 0), H - lh)
            r = (x, y, x + w, y + lh)
            if all(r[2] <= q[0] or r[0] >= q[2] or r[3] <= q[1] or r[1] >= q[3] for q in placed):
                best = r
                break
        if best is None:
            best = (min(max(a, 0), W - w), min(max(b - lh - 1, 0), H - lh), 0, 0)
            best = (best[0], best[1], best[0] + w, best[1] + lh)
        placed.append(best)
        cv.text_px((best[0] + 2, best[1] + 1), label, 17, red, anchor="lt", halo=True)


def render_original(view, frame: ImageFrame, rcfg: dict, highlight_raw: set | None = None, ann=None) -> Image.Image:
    cols = rcfg["colors"]
    cv = Canvas(frame, rcfg.get("background", "#ffffff"))
    draw_original(cv, view.primitives_in(frame.bounds), rgb(cols["original"]), rcfg.get("line_px", 1),
                  rcfg.get("draw_text", True), highlight_raw, rgb(cols["highlight"]))
    draw_chunk_frame(cv, ann, rcfg)
    scale_bar(cv)
    return cv.img
