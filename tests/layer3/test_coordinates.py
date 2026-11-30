"""DXF world <-> model <-> image <-> crop transforms (Y inversion, offsets, scale, rotation)."""
import math

import numpy as np
import pytest

from layer3.preprocessing.coordinate_transform import (Affine2D, ImageFrame, dxf_to_model, grid_label,
                                                       parse_grid_label, square_bounds)

DXF = dxf_to_model(0.001, (100000.0, 200000.0))      # drawing in mm at survey coordinates


def test_dxf_to_model_matches_layer1_formula():
    p = np.array([101500.0, 203000.0])
    assert np.allclose(DXF.apply(p), (p - [100000, 200000]) * 0.001)
    assert np.allclose(DXF.inverse().apply(DXF.apply(p)), p)


def test_image_y_axis_is_inverted_and_origin_top_left():
    f = ImageFrame.fit("v", (0, 0, 10, 5), 1000, DXF)
    assert (f.width, f.height) == (1000, 500)
    assert np.allclose(f.to_px([0, 5]), [0, 0])            # model top-left -> pixel (0, 0)
    assert np.allclose(f.to_px([10, 0]), [1000, 500])       # model bottom-right -> last pixel
    assert f.to_px([0, 4])[1] > f.to_px([0, 5])[1]           # larger y in the model = higher in the image
    assert f.metres_per_px == pytest.approx(0.01)


def test_round_trips_and_dxf_from_pixels():
    f = ImageFrame.fit("v", (1.0, 2.0, 9.0, 7.5), 777, DXF)
    pts = np.array([[1.3, 2.2], [8.9, 7.1], [5, 5]])
    assert np.allclose(f.to_model(f.to_px(pts)), pts)
    dxf = f.to_dxf(f.to_px(pts))
    assert np.allclose(dxf, DXF.inverse().apply(pts))
    assert np.allclose(f.dxf_to_px(dxf), f.to_px(pts))


def test_crop_to_parent_and_crop_to_dxf():
    full = ImageFrame.fit("full", (0, 0, 20, 10), 2000, DXF)
    crop = ImageFrame.fit("crop", (4, 3, 8, 7), 800, DXF, grid_cells=4, parent=full)
    p_model = np.array([5.5, 4.25])
    pc = crop.to_px(p_model)
    assert np.allclose(crop.crop_to_parent().apply(pc), full.to_px(p_model))
    assert np.allclose(crop.to_dxf(pc), DXF.inverse().apply(p_model))
    assert crop.to_dict()["crop_to_parent_px"] is not None


def test_oriented_frame_runs_the_wall_horizontally():
    a, b = np.array([2.0, 1.0]), np.array([2.0 + 3 * math.cos(0.7), 1.0 + 3 * math.sin(0.7)])
    mid = (a + b) / 2
    f = ImageFrame.oriented("tile", mid, 4.0, 2.0, math.degrees(0.7), 800, DXF)
    pa, pb = f.to_px(a), f.to_px(b)
    assert pa[1] == pytest.approx(pb[1]) == pytest.approx(f.height / 2)
    assert pb[0] > pa[0]
    assert np.allclose(f.to_model([pa, pb]), [a, b])


def test_rotation_preserves_round_trip():
    f = ImageFrame.fit("r", (0, 0, 6, 3), 600, DXF, rotation_deg=30)
    pts = np.array([[0.5, 0.5], [5.5, 2.5]])
    assert np.allclose(f.to_model(f.to_px(pts)), pts)


def test_resolution_independence():
    lo = ImageFrame.fit("lo", (0, 0, 10, 10), 200, DXF)
    hi = ImageFrame.fit("hi", (0, 0, 10, 10), 4000, DXF)
    p = np.array([3.21, 7.65])
    assert np.allclose(lo.to_model(lo.to_px(p)), hi.to_model(hi.to_px(p)))


def test_grid_cells():
    assert grid_label(0, 0) == "A1" and grid_label(7, 7) == "H8" and parse_grid_label("c4") == (2, 3)
    with pytest.raises(ValueError):
        parse_grid_label("4C")
    f = ImageFrame.fit("g", (0, 0, 8, 8), 800, DXF, grid_cells=8)
    assert f.cell_model_bbox("A1") == pytest.approx((0, 7, 1, 8))       # top-left cell = top of the model
    assert f.cell_model_bbox("H8") == pytest.approx((7, 0, 8, 1))
    assert f.cells_model_bbox(["A1", "B2"]) == pytest.approx((0, 6, 2, 8))
    with pytest.raises(ValueError):
        f.cell_px_box("I1")


def test_affine_composition_order_and_square_bounds():
    t = Affine2D.translation(1, 0).then(Affine2D.scaling(2))
    assert np.allclose(t.apply([1, 1]), [4, 2])
    assert square_bounds((0, 0, 1, 1), 0.5, 3.0) == pytest.approx((-1.0, -1.0, 2.0, 2.0))
