import numpy as np
from PIL import Image

import skywatch.imaging.clean as cl


def test_mirrored_pass_maps_boxes_back(monkeypatch):
    im = Image.new("RGB", (1000, 600))
    calls, mirrored = [], True

    def fake(arr, tile, score):
        calls.append(arr.shape)
        # the detector only "sees" a profile in the mirrored image, at x 100..160
        return [(100, 50, 160, 120)] if mirrored and len(calls) == 2 else []
    monkeypatch.setattr(cl, "_detect_tiles", fake)
    assert cl.detect_faces(im) == [(840, 50, 900, 120)]            # mapped back to the original
    assert calls == [(600, 1000, 3)] * 2 + [(300, 500, 3)] * 2      # full and half size, no upscale pass for large images
    calls.clear()
    mirrored = False
    assert cl.detect_faces(im, flip=False) == [] and len(calls) == 2


def test_small_images_get_an_upscaled_pass(monkeypatch):
    im = Image.new("RGB", (400, 300))
    seen = []

    def fake(arr, tile, score):
        seen.append(arr.shape[:2])
        return [(200, 100, 220, 124)] if arr.shape[0] == 600 else []
    monkeypatch.setattr(cl, "_detect_tiles", fake)
    assert cl.detect_faces(im, flip=False) == [(100, 50, 110, 62)]
    assert (600, 800) in seen


def test_union_then_merge_dedups(monkeypatch):
    monkeypatch.setattr(cl, "_detect_tiles", lambda arr, tile, score: [(10, 10, 50, 50)])
    im = Image.new("RGB", (600, 900))
    assert sorted(cl.detect_faces(im))[0][:2] == (10, 10) and len(cl.detect_faces(im, flip=False)) < 3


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


def test_merged_box_covers_both_detections_of_a_face():
    assert cl._merge([(0, 0, 100, 100), (30, 10, 120, 100)]) == [(0, 0, 120, 100)]     # the second one used to be dropped
    assert cl._merge([(0, 0, 100, 100), (40, 40, 50, 50)]) == [(0, 0, 100, 100)]


def test_scores_follow_the_scale(monkeypatch):
    seen = {}
    monkeypatch.setattr(cl, "_detect_tiles", lambda arr, tile, score: seen.setdefault(arr.shape[1], score) and [])
    cl.detect_faces(Image.new("RGB", (700, 500)))
    assert seen == {700: 0.4, 350: 0.5, 1400: 0.5}
