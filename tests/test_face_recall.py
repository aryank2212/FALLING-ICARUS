import numpy as np
from PIL import Image

import skywatch.imaging.clean as cl


def test_mirrored_pass_maps_boxes_back(monkeypatch):
    im = Image.new("RGB", (1000, 600))
    calls = []

    def fake(arr, tile):
        calls.append(arr.shape)
        # the detector only "sees" a profile in the mirrored image, at x 100..160
        return [(100, 50, 160, 120)] if len(calls) == 2 else []
    monkeypatch.setattr(cl, "_detect_tiles", fake)
    assert cl.detect_faces(im) == [(840, 50, 900, 120)]            # mapped back to the original
    assert len(calls) == 2                                           # no upscale pass for large images
    calls.clear()
    assert cl.detect_faces(im, flip=False) == [] and len(calls) == 1


def test_small_images_get_an_upscaled_pass(monkeypatch):
    im = Image.new("RGB", (400, 300))
    seen = []

    def fake(arr, tile):
        seen.append(arr.shape[:2])
        return [(200, 100, 220, 124)] if arr.shape[0] == 600 else []
    monkeypatch.setattr(cl, "_detect_tiles", fake)
    assert cl.detect_faces(im) == [(100, 50, 110, 62)]
    assert (600, 800) in seen


def test_union_then_merge_dedups(monkeypatch):
    monkeypatch.setattr(cl, "_detect_tiles", lambda arr, tile: [(10, 10, 50, 50)])
    im = Image.new("RGB", (900, 900))
    boxes = cl.detect_faces(im)            # original (10..50) and mirrored (850..890) are different places
    assert sorted(boxes) == [(10, 10, 50, 50), (850, 10, 890, 50)]


def test_people_regions_heads_vs_full(monkeypatch):
    monkeypatch.setattr(cl, "detect_faces", lambda im: [])
    monkeypatch.setattr(cl, "_people_boxes", lambda arr: [(100, 60, 164, 188, 1.2), (5, 5, 20, 40, 0.1)])
    im = Image.fromarray((np.random.default_rng(0).random((400, 400, 3)) * 255).astype(np.uint8))
    assert cl.detect_people(im) == [(100, 60, 164, 102)]                 # low-score box dropped
    assert cl.detect_people(im, heads_only=False) == [(100, 60, 164, 188)]
    r = cl.privacy_clean(im, [], people="heads")
    assert r.faces_blurred == 1
    a, b = np.asarray(im), np.asarray(r.image)
    assert not np.array_equal(a[60:102, 100:164], b[60:102, 100:164])   # head region changed
    assert np.array_equal(a[250:, 250:], b[250:, 250:])                   # elsewhere untouched


def test_people_backend_missing_is_explicit(monkeypatch):
    import cv2
    if hasattr(cv2, "HOGDescriptor"):
        monkeypatch.delattr(cv2, "HOGDescriptor")
    from skywatch.perception import rfdetr_tool

    def missing():
        raise RuntimeError("RF-DETR not installed")
    monkeypatch.setattr(rfdetr_tool, "_model", missing)
    import pytest
    with pytest.raises(cl.PeopleDetectorUnavailable):
        cl.detect_people(Image.new("RGB", (320, 240)))
