"""Raster rendering of the RECONSTRUCTED Layer 2 geometry, and the comparison OVERLAY.

Element tags: every element visible in a view gets a short tag (W1 = wall, D1 = door, N1 =
window, O1 = opening, R1 = room, C1 = column, S1 = stair, H1 = hypothesis wall). The model
refers to elements by these tags, never by coordinates or invented ids; ``TagMap`` maps tags
back to element ids. (Same convention as the browser room check, ``web/validator.js``.)

Overlay legend (colours configurable in ``rendering.colors``):
  light grey = original drawing          green  = reconstructed wall (accepted)
  yellow     = uncertain (NEEDS_REVIEW)  red    = original linework not explained by the result
  blue       = doors / windows / openings magenta = geometric conflict (overlap, duplicate, hypothesis)
  orange     = room boundary             cyan   = grid with cell labels"""
from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image
from shapely.geometry import Polygon

from .cad_renderer import Canvas, draw_chunk_frame, draw_original, font, rgb, scale_bar
from .coordinate_transform import ImageFrame, grid_label

PREFIX = {"wall": "W", "door": "D", "window": "N", "opening": "O", "room": "R", "column": "C", "stair": "S",
          "hypothesis_wall": "H", "hypothesis_room": "HR"}


@dataclass
class TagMap:
    tag_of: dict[str, str] = field(default_factory=dict)
    id_of: dict[str, str] = field(default_factory=dict)

    def tag(self, e) -> str:
        if e.id in self.tag_of:
            return self.tag_of[e.id]
        p = PREFIX.get(e.category, "E")
        n = sum(1 for t in self.id_of if t[:len(p)] == p and t[len(p):].isdigit()) + 1
        t = f"{p}{n}"
        self.tag_of[e.id] = t
        self.id_of[t] = e.id
        return t

    def resolve(self, tag: str) -> str | None:
        return self.id_of.get(str(tag).strip().upper())

    def to_dict(self) -> dict:
        return dict(self.id_of)


@dataclass
class Annotations:
    """What the overlay should mark (from the deterministic discrepancy detector)."""
    missing_lines: list = field(default_factory=list)        # shapely LineStrings (model m) of unexplained linework
    conflict_ids: set = field(default_factory=set)
    uncertain_ids: set = field(default_factory=set)
    focus_box: tuple | None = None                           # model bbox framed in the crops (never painted over)
    focus_ids: set = field(default_factory=set)
    core_box: tuple | None = None                            # chunk views: the core (outside is faded context)
    markers: list = field(default_factory=list)              # chunk views: [(label "Q1", model bbox)]
    tag_ids: set | None = None                               # only these elements get tags (None: all)


def _visible(view, frame: ImageFrame):
    els = view.elements_in(frame.bounds, live_only=True)
    order = {"room": 0, "hypothesis_room": 1, "stair": 2, "column": 3, "wall": 4, "hypothesis_wall": 5,
             "opening": 6, "window": 6, "door": 6}
    return sorted(els, key=lambda e: (order.get(e.category, 9), e.id))


def _draw_elements(cv: Canvas, view, frame: ImageFrame, rcfg: dict, ann: Annotations, tags: TagMap | None,
                   alpha: int, show_rooms: bool = True) -> None:
    cols = rcfg["colors"]
    mpp = frame.metres_per_px
    line_w = max(2, int(0.04 / mpp)) if mpp < 0.02 else 2
    label_items = []
    W, H = frame.width, frame.height
    m = 12
    vp = Polygon(frame.to_model([[m, m], [W - m, m], [W - m, H - m], [m, H - m]]))

    def lpos(geom, line=True):
        """Label position: the middle of the part of the element inside the view."""
        g = geom.intersection(vp)
        if g.is_empty:
            return None
        if line:
            parts = [p for p in getattr(g, "geoms", [g]) if p.length > 0]
            if not parts:
                return None
            p = max(parts, key=lambda q: q.length).interpolate(0.5, normalized=True)
        else:
            p = g.representative_point()
        return (p.x, p.y)

    all_tags = tags
    for e in _visible(view, frame):
        tags = all_tags if (all_tags is None or ann.tag_ids is None or e.id in ann.tag_ids) else None
        conflict = e.id in ann.conflict_ids
        uncertain = e.id in ann.uncertain_ids or e.status == "NEEDS_REVIEW"
        if e.category in ("room", "hypothesis_room"):
            if not show_rooms:
                continue
            col = rgb(cols["conflict"] if e.category == "hypothesis_room" or conflict else cols["room"])
            if e.category == "hypothesis_room":       # a proposal: outline only, never hide the drawing under it
                for ring in [e.geometry.exterior] if e.geometry.geom_type == "Polygon" else [g.exterior for g in e.geometry.geoms]:
                    cv.polyline(list(ring.coords), col, 2, dash=7)
            else:
                cv.polygon(e.geometry, fill=(*col, 28), outline=col, width=2)
            pos = lpos(e.geometry, line=False) if tags is not None else None
            if pos:
                label_items.append((pos, tags.tag(e), col, 1.25))
        elif e.category == "wall":
            col = rgb(cols["conflict"] if conflict else cols["review"] if uncertain else cols["reconstructed"])
            cv.polygon(e.geometry, fill=(*col, alpha), outline=col, width=1)
            if e.data.get("kind") == "centerline" or not e.data.get("thickness"):
                cv.polyline(list(e.axis.coords), col, line_w)
            pos = lpos(e.axis) if tags is not None else None
            if pos:
                label_items.append((pos, tags.tag(e), col, 1.0))
        elif e.category == "hypothesis_wall":
            col = rgb(cols["conflict"])
            cv.polyline(list(e.axis.coords), col, line_w + 1, dash=8)
            pos = lpos(e.axis) if tags is not None else None
            if pos:
                label_items.append((pos, tags.tag(e), col, 1.0))
        elif e.category in ("door", "window", "opening"):
            col = rgb(cols["conflict"] if conflict else cols["opening"])
            cv.polygon(e.geometry, fill=(*col, min(255, alpha + 80)), outline=col, width=1)
            cv.polyline(list(e.axis.coords), col, line_w + 2)
            pos = lpos(e.axis) if tags is not None else None
            if pos:
                label_items.append((pos, tags.tag(e), col, 1.0))
        elif e.category in ("column", "stair"):
            col = rgb(cols["conflict"] if conflict else cols["review"] if uncertain else cols["reconstructed"])
            cv.polygon(e.geometry, fill=(*col, alpha // 2), outline=col, width=1)
            pos = lpos(e.geometry, line=False) if tags is not None else None
            if pos:
                label_items.append((pos, tags.tag(e), col, 1.0))
    # tags last, with a white halo, nudged so they do not stack on each other
    placed: list[tuple[float, float, float, float]] = []      # centre x, y, half width, half height
    base = 15 if frame.width >= 900 else 12
    for xy, t, col, k in label_items:
        x, y = cv.px([xy])[0]
        size = int(base * k)
        hw, hh = 0.32 * size * len(t) + 3, 0.6 * size

        def free(cx, cy):
            return all(abs(cx - a) > hw + w_ or abs(cy - b) > hh + h_ for a, b, w_, h_ in placed)
        for dx, dy in ((0, 0), (0, -1.3), (0, 1.3), (1, 0), (-1, 0), (0, -2.6), (0, 2.6), (1, -1.3), (-1, 1.3)):
            cx, cy = x + dx * 2 * hw, y + dy * size
            if free(cx, cy):
                x, y = cx, cy
                break
        placed.append((x, y, hw, hh))
        cv.text_px((x, y), t, size, col, anchor="mm", halo=True)


def _draw_focus(cv: Canvas, ann: Annotations, rcfg: dict) -> None:
    if ann.focus_box is None:
        return
    x0, y0, x1, y1 = ann.focus_box
    P = cv.px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    xs, ys = [p[0] for p in P], [p[1] for p in P]
    box = (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)
    cv.rect_px(box, rgb(rcfg["colors"]["highlight"]), width=2, dash=9)


def draw_grid(cv: Canvas, n: int, color) -> None:
    if not n:
        return
    W, H = cv.frame.width, cv.frame.height
    for k in range(1, n):
        x, y = W * k / n, H * k / n
        cv.draw.line([(x, 0), (x, H)], fill=(*color, 110), width=1)
        cv.draw.line([(0, y), (W, y)], fill=(*color, 110), width=1)
    size = 13 if W >= 900 else 11
    for r in range(n):
        for c in range(n):
            cv.text_px((W * c / n + 4, H * r / n + 3), grid_label(c, r), size, color, anchor="lt", halo=True)


def draw_legend(cv: Canvas, rcfg: dict) -> None:
    cols = rcfg["colors"]
    items = [("original drawing", cols["original_on_overlay"]), ("reconstructed wall", cols["reconstructed"]),
             ("uncertain (review)", cols["review"]), ("unexplained original lines", cols["missing"]),
             ("door / window / opening", cols["opening"]), ("conflict / hypothesis", cols["conflict"]),
             ("room boundary", cols["room"])]
    f = font(13)
    w = 12 + max(int(f.getlength(t)) for t, _ in items) + 34
    h = 10 + 18 * len(items)
    x0, y0 = cv.frame.width - w - 10, cv.frame.height - h - 10
    cv.draw.rectangle((x0, y0, x0 + w, y0 + h), fill=(255, 255, 255, 230), outline=(80, 80, 80))
    for k, (t, c) in enumerate(items):
        y = y0 + 8 + 18 * k
        cv.draw.rectangle((x0 + 8, y + 2, x0 + 28, y + 12), fill=rgb(c))
        cv.draw.text((x0 + 34, y), t, fill=(30, 30, 30), font=f)


def render_reconstructed(view, frame: ImageFrame, rcfg: dict, ann: Annotations | None = None,
                         tags: TagMap | None = None, grid: int = 0) -> Image.Image:
    ann = ann or Annotations()
    cv = Canvas(frame, rcfg.get("background", "#ffffff"))
    draw_grid(cv, grid, rgb(rcfg["colors"]["grid"]))            # under the elements: tags stay readable
    _draw_elements(cv, view, frame, rcfg, ann, tags, alpha=150)
    _draw_focus(cv, ann, rcfg)
    draw_chunk_frame(cv, ann, rcfg)
    scale_bar(cv)
    return cv.img


def render_overlay(view, frame: ImageFrame, rcfg: dict, ann: Annotations | None = None, tags: TagMap | None = None,
                   grid: int = 0, legend: bool = False) -> Image.Image:
    ann = ann or Annotations()
    cols = rcfg["colors"]
    cv = Canvas(frame, rcfg.get("background", "#ffffff"))
    draw_original(cv, view.primitives_in(frame.bounds), rgb(cols["original_on_overlay"]), rcfg.get("line_px", 1),
                  rcfg.get("draw_text", True))
    draw_grid(cv, grid, rgb(cols["grid"]))
    _draw_elements(cv, view, frame, rcfg, ann, tags, alpha=70)
    red = rgb(cols["missing"])
    w = max(2, rcfg.get("line_px", 1) + 2)
    for ln in ann.missing_lines:
        cv.polyline(list(ln.coords), red, w)
    _draw_focus(cv, ann, rcfg)
    draw_chunk_frame(cv, ann, rcfg)
    if legend:
        draw_legend(cv, rcfg)
    scale_bar(cv)
    return cv.img
