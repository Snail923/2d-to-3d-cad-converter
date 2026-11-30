"""Traceable coordinate frames.

    dxf_world (drawing units)  --Layer 1 Transform-->  model (metres)  --ImageFrame-->  pixels

* ``model = (dxf - offset) * scale``  (``Drawing.transform``, exported as ``source.transform``)
* image pixels: origin top-left, x right, **y down** (raster convention), so the model y axis
  is inverted; an optional rotation (degrees, counter-clockwise in the model) is supported.
* crops are frames of their own (rendered directly from vector geometry at their own
  resolution); ``crop_to_parent`` gives the exact crop-pixel -> full-image-pixel mapping.

Everything is a 3x3 affine matrix, so chains compose and invert exactly. Every proposed
correction is converted to ``dxf_world`` through these objects, never from raw pixel values."""
from __future__ import annotations

import math
import string
from dataclasses import dataclass, field

import numpy as np


class Affine2D:
    __slots__ = ("m",)

    def __init__(self, m=None):
        self.m = np.eye(3) if m is None else np.asarray(m, dtype=float)

    @classmethod
    def translation(cls, tx: float, ty: float) -> "Affine2D":
        return cls([[1, 0, tx], [0, 1, ty], [0, 0, 1]])

    @classmethod
    def scaling(cls, sx: float, sy: float | None = None) -> "Affine2D":
        return cls([[sx, 0, 0], [0, sx if sy is None else sy, 0], [0, 0, 1]])

    @classmethod
    def rotation(cls, deg: float) -> "Affine2D":
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return cls([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def then(self, other: "Affine2D") -> "Affine2D":
        """Apply ``self`` first, then ``other``."""
        return Affine2D(other.m @ self.m)

    def inverse(self) -> "Affine2D":
        return Affine2D(np.linalg.inv(self.m))

    def apply(self, pts) -> np.ndarray:
        P = np.asarray(pts, dtype=float)
        single = P.ndim == 1
        P = np.atleast_2d(P)
        out = P @ self.m[:2, :2].T + self.m[:2, 2]
        return out[0] if single else out

    def scale_factor(self) -> float:
        return float(math.sqrt(abs(np.linalg.det(self.m[:2, :2]))))

    def to_list(self) -> list[list[float]]:
        return [[round(float(v), 9) for v in row] for row in self.m]


def dxf_to_model(scale_to_m: float, offset) -> Affine2D:
    """Layer 1 normalisation as an affine transform."""
    return Affine2D.translation(-offset[0], -offset[1]).then(Affine2D.scaling(scale_to_m))


def grid_label(col: int, row: int) -> str:
    letters = string.ascii_uppercase
    name = letters[col] if col < 26 else letters[col // 26 - 1] + letters[col % 26]
    return f"{name}{row + 1}"


def parse_grid_label(label: str) -> tuple[int, int]:
    label = label.strip().upper()
    i = 0
    while i < len(label) and label[i].isalpha():
        i += 1
    letters, digits = label[:i], label[i:]
    if not letters or not digits.isdigit():
        raise ValueError(f"not a grid cell label: {label!r}")
    col = 0
    for ch in letters:
        col = col * 26 + (ord(ch) - 64)
    return col - 1, int(digits) - 1


@dataclass
class ImageFrame:
    """A raster view of the model: ``width`` x ``height`` pixels covering ``bounds`` (model m)."""
    name: str
    bounds: tuple[float, float, float, float]       # model metres (minx, miny, maxx, maxy) of the view
    width: int
    height: int
    model_to_px: Affine2D
    dxf_to_model_tf: Affine2D
    rotation_deg: float = 0.0
    grid_cells: int = 0
    parent: "ImageFrame | None" = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, name: str, bounds, long_side_px: int, dxf_tf: Affine2D, rotation_deg: float = 0.0,
            grid_cells: int = 0, parent: "ImageFrame | None" = None) -> "ImageFrame":
        minx, miny, maxx, maxy = bounds
        w_m, h_m = max(maxx - minx, 1e-6), max(maxy - miny, 1e-6)
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        if rotation_deg:
            a = math.radians(rotation_deg)
            w_m, h_m = (abs(w_m * math.cos(a)) + abs(h_m * math.sin(a)), abs(w_m * math.sin(a)) + abs(h_m * math.cos(a)))
        s = long_side_px / max(w_m, h_m)
        W, H = max(1, round(w_m * s)), max(1, round(h_m * s))
        tf = (Affine2D.translation(-cx, -cy).then(Affine2D.rotation(rotation_deg))
              .then(Affine2D.scaling(s, -s)).then(Affine2D.translation(W / 2, H / 2)))
        return cls(name, tuple(map(float, bounds)), W, H, tf, dxf_tf, rotation_deg, grid_cells, parent)

    @classmethod
    def oriented(cls, name: str, center, length_m: float, width_m: float, angle_deg: float, long_side_px: int,
                 dxf_tf: Affine2D, grid_cells: int = 0, parent: "ImageFrame | None" = None) -> "ImageFrame":
        """A ``length_m`` x ``width_m`` view centred on ``center`` whose x axis runs along ``angle_deg``
        (model, counter-clockwise from +x): a wall at that angle is drawn horizontally."""
        s = long_side_px / max(length_m, width_m)
        W, H = max(1, round(length_m * s)), max(1, round(width_m * s))
        tf = (Affine2D.translation(-center[0], -center[1]).then(Affine2D.rotation(-angle_deg))
              .then(Affine2D.scaling(s, -s)).then(Affine2D.translation(W / 2, H / 2)))
        f = cls(name, (0.0, 0.0, 0.0, 0.0), W, H, tf, dxf_tf, -angle_deg, grid_cells, parent)
        P = f.to_model([[0, 0], [W, 0], [W, H], [0, H]])
        f.bounds = (float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max()))
        return f

    # ---- conversions -------------------------------------------------------------
    @property
    def metres_per_px(self) -> float:
        return 1.0 / self.model_to_px.scale_factor()

    def to_px(self, pts_model) -> np.ndarray:
        return self.model_to_px.apply(pts_model)

    def to_model(self, pts_px) -> np.ndarray:
        return self.model_to_px.inverse().apply(pts_px)

    def to_dxf(self, pts_px) -> np.ndarray:
        return self.dxf_to_model_tf.inverse().apply(self.to_model(pts_px))

    def model_to_dxf(self, pts_model) -> np.ndarray:
        return self.dxf_to_model_tf.inverse().apply(pts_model)

    def dxf_to_px(self, pts_dxf) -> np.ndarray:
        return self.to_px(self.dxf_to_model_tf.apply(pts_dxf))

    def normalized_to_model(self, u: float, v: float) -> np.ndarray:
        """(0,0) = top-left, (1,1) = bottom-right of the image."""
        return self.to_model([u * self.width, v * self.height])

    def crop_to_parent(self) -> Affine2D:
        """Crop pixel -> parent image pixel."""
        if self.parent is None:
            return Affine2D()
        return self.model_to_px.inverse().then(self.parent.model_to_px)

    # ---- grid --------------------------------------------------------------------
    def cell_px_box(self, label: str) -> tuple[float, float, float, float]:
        if not self.grid_cells:
            raise ValueError(f"frame {self.name} has no grid")
        col, row = parse_grid_label(label)
        n = self.grid_cells
        if not (0 <= col < n and 0 <= row < n):
            raise ValueError(f"cell {label} outside the {n}x{n} grid")
        cw, ch = self.width / n, self.height / n
        return (col * cw, row * ch, (col + 1) * cw, (row + 1) * ch)

    def px_box_to_model_bbox(self, box) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = box
        P = self.to_model([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return (float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max()))

    def cell_model_bbox(self, label: str) -> tuple[float, float, float, float]:
        return self.px_box_to_model_bbox(self.cell_px_box(label))

    def cells_model_bbox(self, labels) -> tuple[float, float, float, float] | None:
        boxes = [self.cell_model_bbox(lb) for lb in labels]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))

    def grid_labels(self) -> list[str]:
        return [grid_label(c, r) for r in range(self.grid_cells) for c in range(self.grid_cells)]

    def to_dict(self) -> dict:
        return {"name": self.name, "bounds_model_m": [round(v, 4) for v in self.bounds], "width_px": self.width,
                "height_px": self.height, "metres_per_px": round(self.metres_per_px, 6),
                "rotation_deg": self.rotation_deg, "grid_cells": self.grid_cells,
                "model_to_px": self.model_to_px.to_list(), "dxf_to_model": self.dxf_to_model_tf.to_list(),
                "parent": self.parent.name if self.parent else None,
                "crop_to_parent_px": self.crop_to_parent().to_list() if self.parent else None}


def square_bounds(bounds, margin: float, min_size: float, max_size: float | None = None):
    """Expand ``bounds`` by ``margin`` and to at least ``min_size`` (centred)."""
    x0, y0, x1, y1 = bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(x1 - x0 + 2 * margin, min_size)
    h = max(y1 - y0 + 2 * margin, min_size)
    if max_size:
        w, h = min(w, max_size), min(h, max_size)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
