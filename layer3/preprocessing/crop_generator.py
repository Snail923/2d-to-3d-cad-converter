"""Views the vision model inspects, from the whole floor down to one wall tile.

A ``CropSpec`` says WHAT to show (an area, an orientation, the elements in focus); a ``CropSet``
is the rendered result: three images of exactly the same frame (original CAD, reconstructed
geometry, overlay), the tag map of the elements drawn and the frame's full transform metadata.

* overview  - the whole floor, labelled grid (A1..H8) + legend
* room      - one room with a margin, its neighbours partly visible, grid A1..D4
* wall tile - an oriented strip along one wall (the wall is horizontal), ``wall_tile_length_m``
              long, consecutive tiles overlapping by ``wall_tile_overlap`` so nothing at a tile
              border is missed; every wall is covered over its full length
* candidate - a square around a suspicious region / opening, the region framed (not painted)"""
from __future__ import annotations

import hashlib
import io
import math
import os
from dataclasses import dataclass, field

from PIL import ImageDraw

from .cad_renderer import Canvas, render_original, rgb
from .coordinate_transform import ImageFrame, square_bounds
from .geometry_renderer import Annotations, TagMap, draw_grid, render_overlay, render_reconstructed


@dataclass
class CropSpec:
    id: str
    kind: str                         # overview | room | wall_tile | candidate
    bounds: tuple | None = None       # axis-aligned views
    center: tuple | None = None       # oriented views
    length_m: float = 0.0
    width_m: float = 0.0
    angle_deg: float = 0.0
    focus_box: tuple | None = None
    focus_ids: list = field(default_factory=list)
    region_ids: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class CropSet:
    spec: CropSpec
    frame: ImageFrame
    tags: TagMap
    images: dict                       # name -> PIL image
    paths: dict = field(default_factory=dict)
    digest: str = ""

    def to_dict(self) -> dict:
        return {"id": self.spec.id, "kind": self.spec.kind, "frame": self.frame.to_dict(), "tags": self.tags.to_dict(),
                "images": dict(self.paths), "focus_ids": list(self.spec.focus_ids),
                "region_ids": list(self.spec.region_ids), "digest": self.digest, "meta": self.spec.meta}


class CropGenerator:
    def __init__(self, view, cfg, annotations: Annotations, out_dir: str | None = None):
        self.v = view
        self.cfg = cfg
        self.rc = cfg["rendering"]
        self.ann = annotations
        self.out_dir = out_dir
        self.overview_frame: ImageFrame | None = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------ specs
    def overview_spec(self) -> CropSpec:
        return CropSpec("overview", "overview", bounds=self.v.bounds)

    def room_spec(self, room) -> CropSpec:
        rc = self.rc
        b = square_bounds(room.geometry.bounds, rc["crop_margin_m"], rc["min_crop_m"], rc["max_crop_m"] * 1.6)
        return CropSpec(f"room_{room.id}", "room", bounds=b, focus_ids=[room.id], meta={"room_id": room.id})

    def wall_tile_specs(self, wall) -> list[CropSpec]:
        rc = self.rc
        L = rc["wall_tile_length_m"]
        step = L * (1 - rc["wall_tile_overlap"])
        width = max(rc["wall_tile_width_m"], 4 * (wall.data.get("thickness") or 0.1))
        axis = wall.axis
        length = axis.length
        (x0, y0), (x1, y1) = axis.coords[0], axis.coords[-1]
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        n = 1 if length <= L else int(math.ceil((length - L) / step)) + 1
        out = []
        for k in range(n):
            # tiles of length L, the last one aligned with the wall end; short walls get one tile around them
            s = 0.0 if n == 1 else min(k * step, length - L)
            mid = (s + min(L, length) / 2) if n > 1 else length / 2
            c = axis.interpolate(mid)
            tl = max(L, length + 2 * 0.6) if n == 1 else L
            out.append(CropSpec(f"wall_{wall.id}_t{k + 1:02d}", "wall_tile", center=(c.x, c.y), length_m=tl,
                                width_m=width, angle_deg=ang, focus_ids=[wall.id],
                                meta={"wall_id": wall.id, "tile": k + 1, "tiles": n,
                                      "interval_m": [round(max(0.0, s if n > 1 else 0.0), 3),
                                                     round(min(length, (s + L) if n > 1 else length), 3)]}))
        return out

    def building_extent(self, regions=()) -> tuple:
        """Bounds of what is worth inspecting: live building elements and the geometric regions (not title blocks)."""
        bbs = [e.bbox() for e in self.v.elements.values() if e.live and e.category in
               ("wall", "door", "window", "opening", "room", "column", "stair", "hypothesis_wall")]
        bbs += [r.bbox for r in regions]
        if not bbs:
            return self.v.bounds
        return (min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs))

    def chunk_specs(self, regions=()) -> list[CropSpec]:
        """Square chunks covering the building: a core of ``size_m`` plus ``overlap_m`` of faded context."""
        c = self.cfg["chunks"]
        size, ov = float(c["size_m"]), float(c["overlap_m"])
        x0, y0, x1, y1 = self.building_extent(regions)
        nx, ny = max(1, math.ceil((x1 - x0) / size)), max(1, math.ceil((y1 - y0) / size))
        # centre the grid on the building so the outer chunks are not mostly empty
        x0 -= (nx * size - (x1 - x0)) / 2
        y0 -= (ny * size - (y1 - y0)) / 2
        out = []
        for j in range(ny - 1, -1, -1):              # top row first (reading order on screen)
            for i in range(nx):
                core = (x0 + i * size, y0 + j * size, x0 + (i + 1) * size, y0 + (j + 1) * size)
                k = len(out) + 1
                out.append(CropSpec(f"chunk_{k:03d}", "chunk",
                                    bounds=(core[0] - ov, core[1] - ov, core[2] + ov, core[3] + ov),
                                    meta={"core": [round(v, 4) for v in core], "index": k, "row": ny - 1 - j, "col": i,
                                          "grid": [nx, ny], "markers": []}))
        return out

    def candidate_spec(self, cid: str, bbox, focus_ids=(), region_ids=(), min_size: float | None = None) -> CropSpec:
        rc = self.rc
        b = square_bounds(bbox, rc["crop_margin_m"], min_size or rc["min_crop_m"], rc["max_crop_m"])
        return CropSpec(cid, "candidate", bounds=b, focus_box=tuple(bbox), focus_ids=list(focus_ids),
                        region_ids=list(region_ids))

    # ------------------------------------------------------------------ render
    def frame_of(self, spec: CropSpec) -> ImageFrame:
        rc = self.rc
        v = self.v
        if spec.kind == "overview":
            f = ImageFrame.fit("overview", spec.bounds, rc["overview_px"], v.dxf_tf, grid_cells=rc["grid_cells"])
            self.overview_frame = f
            return f
        if spec.kind == "chunk":
            return ImageFrame.fit(spec.id, spec.bounds, int(self.cfg["chunks"]["px"]), v.dxf_tf,
                                  grid_cells=int(self.cfg["chunks"].get("grid_cells", 3)), parent=self.overview_frame)
        if spec.kind == "wall_tile":
            return ImageFrame.oriented(spec.id, spec.center, spec.length_m, spec.width_m, spec.angle_deg, rc["crop_px"],
                                       v.dxf_tf, grid_cells=0, parent=self.overview_frame)
        return ImageFrame.fit(spec.id, spec.bounds, rc["crop_px"], v.dxf_tf, grid_cells=rc["crop_grid_cells"],
                              parent=self.overview_frame)

    def render(self, spec: CropSpec) -> CropSet:
        f = self.frame_of(spec)
        a = self.ann
        ann = Annotations(missing_lines=a.missing_lines, conflict_ids=a.conflict_ids, uncertain_ids=a.uncertain_ids,
                          focus_box=spec.focus_box, focus_ids=set(spec.focus_ids))
        if spec.kind == "chunk":
            ann.core_box = tuple(spec.meta["core"])
            ann.markers = [(lb, tuple(bb)) for lb, bb in spec.meta.get("markers", [])]
            ann.tag_ids = set(spec.meta.get("tag_ids") or [])
        tags = TagMap()
        # focus elements get the first tags (W1 = the wall inspected, R1 = the room, ...)
        for eid in spec.focus_ids:
            e = self.v.elements.get(eid)
            if e is not None:
                tags.tag(e)
        grid = f.grid_cells
        hl = set()
        for eid in spec.focus_ids:
            e = self.v.elements.get(eid)
            if e is not None and spec.kind == "candidate":
                hl.update(e.source_raw_ids)
        imgs = {"original": render_original(self.v, f, self.rc, ann=ann if spec.kind == "chunk" else None),
                "reconstructed": render_reconstructed(self.v, f, self.rc, ann, tags, grid),
                "overlay": render_overlay(self.v, f, self.rc, ann, tags, grid, legend=spec.kind == "overview")}
        if grid:  # the reference keeps the grid too, so cells mean the same place in all three
            cv = Canvas(f)
            cv.img = imgs["original"]
            cv.draw = ImageDraw.Draw(cv.img, "RGBA")
            draw_grid(cv, grid, rgb(self.rc["colors"]["grid"]))
        cs = CropSet(spec, f, tags, imgs)
        h = hashlib.sha256()
        for k in ("original", "reconstructed", "overlay"):
            buf = io.BytesIO()
            imgs[k].save(buf, format="PNG")
            data = buf.getvalue()
            h.update(data)
            if self.out_dir:
                p = os.path.join(self.out_dir, f"{spec.id}.{k}.png")
                with open(p, "wb") as fh:
                    fh.write(data)
                cs.paths[k] = p
        cs.digest = h.hexdigest()[:20]
        return cs
