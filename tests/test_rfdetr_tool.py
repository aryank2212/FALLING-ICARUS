"""The detector wrapper, with a stand-in for the rfdetr package (weights are not available in CI)."""

import sys
import types

import numpy as np
import pytest
from PIL import Image

import skywatch.perception.rfdetr_tool as rt

NAMES = {1: "person", 5: "airplane", 16: "bird"}


@pytest.fixture
def fake(monkeypatch):
    """rfdetr as released since 1.9: class names live in rfdetr.assets, and rfdetr.util raises."""
    calls = []

    class Model:
        def __init__(self, **kw):
            calls.append(kw)

        def predict(self, im, threshold):
            a = np.asarray(im)
            ys, xs = np.nonzero(a[:, :, 0] > 200)      # "aircraft" are bright pixels
            full = a.shape[1] > 384 or a.shape[0] > 384
            found = len(xs) and not (full and xs.max() - xs.min() < 20)   # small things are lost in the whole view
            box = [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]] if found else []
            return types.SimpleNamespace(xyxy=np.array(box + [[0, 0, 5, 5]]), class_id=np.array([5] * len(box) + [1]),
                                         confidence=np.array([0.8] * len(box) + [0.9]))
    pkg, assets = types.ModuleType("rfdetr"), types.ModuleType("rfdetr.assets")
    names = types.ModuleType("rfdetr.assets.coco_classes")
    names.COCO_CLASSES = NAMES
    pkg.RFDETRNano, pkg.__path__, assets.__path__ = Model, [], []
    for k, m in (("rfdetr", pkg), ("rfdetr.assets", assets), ("rfdetr.assets.coco_classes", names)):
        monkeypatch.setitem(sys.modules, k, m)
    monkeypatch.delenv("SKYWATCH_RFDETR", raising=False)
    rt._model.cache_clear()
    yield calls
    rt._model.cache_clear()


def _sky(w, h, *boxes):
    a = np.zeros((h, w, 3), np.uint8)
    for x0, y0, x1, y1 in boxes:
        a[y0:y1, x0:x1] = 255
    return Image.fromarray(a)


def test_works_with_current_package_layout_and_hides_people(fake):
    d = rt.detect(_sky(320, 200, (50, 60, 90, 70)))
    assert [(x.label, x.box_xyxy) for x in d] == [("aircraft", (50, 60, 90, 70))] and d[0].model == "rf-detr-nano"


def test_small_aircraft_needs_tiles_and_is_reported_once(fake):
    im = _sky(1280, 720, (640, 300, 652, 304))
    assert rt.detect(im, tiled=False) == []
    assert [x.box_xyxy for x in rt.detect(im)] == [(640, 300, 652, 304)]


def test_large_aircraft_across_tiles_is_one_box(fake):
    assert [x.box_xyxy for x in rt.detect(_sky(1280, 720, (100, 200, 1100, 500)))] == [(100, 200, 1100, 500)]


@pytest.mark.parametrize("w,h", [(640, 360), (1280, 720), (1920, 1080), (3840, 2160), (720, 1280)])
def test_tiles_cover_the_picture_within_the_limit(w, h):
    seen = np.zeros((h, w), bool)
    t = rt.tiles(w, h)
    for x0, y0, x1, y1 in t:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        seen[y0:y1, x0:x1] = True
    assert seen.all() and len(t) <= rt.MAX_TILES
    assert rt.tiles(400, 300) == []


def test_reasons_are_told_apart(fake, monkeypatch):
    monkeypatch.setenv("SKYWATCH_RFDETR", "2xlarge")
    with pytest.raises(RuntimeError, match="must be one of"):
        rt._model()
    monkeypatch.setenv("SKYWATCH_RFDETR", "small")
    with pytest.raises(RuntimeError, match="no 'small' model"):
        rt._model()
    monkeypatch.setenv("SKYWATCH_RFDETR", "nano")
    monkeypatch.setenv("SKYWATCH_RFDETR_WEIGHTS", "/x/y.pth")
    rt._model()
    assert fake[-1] == {"pretrain_weights": "/x/y.pth"}
    rt._model.cache_clear()
    monkeypatch.delitem(sys.modules, "rfdetr.assets.coco_classes")
    with pytest.raises(RuntimeError, match="not supported"):
        rt._model()
    rt._model.cache_clear()
    monkeypatch.setitem(sys.modules, "rfdetr", None)
    with pytest.raises(RuntimeError, match="not installed"):
        rt._model()
