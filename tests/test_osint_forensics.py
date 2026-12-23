import io

import numpy as np
import pytest
from PIL import Image

from skywatch.osint.forensics import analyze_forensics, ijg_table, jpeg_quality


def _texture(seed=0, size=(320, 240)):
    rng = np.random.default_rng(seed)
    base = rng.normal(128, 25, (size[1] // 8, size[0] // 8, 3))
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize(size, Image.BICUBIC)
    noise = rng.normal(0, 4, (size[1], size[0], 3))
    return Image.fromarray(np.clip(np.asarray(im, float) + noise, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("q", [50, 75, 90, 95])
def test_jpeg_quality_estimate(tmp_path, q):
    p = tmp_path / f"q{q}.jpg"
    _texture().save(p, "JPEG", quality=q)
    est, standard, mismatch = jpeg_quality(p)
    assert est == q and standard and mismatch < 0.5


def test_ijg_table_endpoints():
    assert ijg_table(50)[0] == 16 and ijg_table(100).max() == 1


def test_ela_finds_spliced_region(tmp_path):
    # Realistic splice: background previously compressed at low quality (q=60), a fresh
    # uncompressed patch pasted in, and the composite saved at high quality (q=95).
    bg = Image.open(io.BytesIO(_jpeg_bytes(_texture(1), 60))).convert("RGB")
    bg.paste(_texture(2, (96, 96)), (192, 96))  # patch spans x 0.6-0.9, y 0.4-0.8
    p = tmp_path / "splice.jpg"
    bg.save(p, "JPEG", quality=95)
    f = analyze_forensics(p)
    assert f.jpeg_quality_estimate == 95 and f.ela["resave_quality"] == 90
    assert f.ela["pattern"] == "localized", f.ela
    x0, y0, x1, y1 = f.ela["outlier_bbox_norm"]
    assert x0 >= 0.55 and y0 >= 0.35 and x1 <= 0.95 and y1 <= 0.85, f.ela  # flagged area sits on the patch
    assert (x1 - x0) * (y1 - y0) >= 0.5 * 0.3 * 0.4  # and covers a good part of it


def test_ela_quiet_on_untouched_image(tmp_path):
    p = tmp_path / "clean.jpg"
    Image.open(io.BytesIO(_jpeg_bytes(_texture(3), 60))).convert("RGB").save(p, "JPEG", quality=95)
    e = analyze_forensics(p).ela
    assert e["outlier_bbox_norm"] is None and e["pattern"] != "localized"


def test_sharp_detail_over_smooth_background_is_not_a_region(tmp_path):
    # Like a macro photo: a lattice of in-focus ribbons over an out-of-focus (smooth) background,
    # matching the profile of a real untouched photo that fooled the first version (about 40% of
    # blocks flagged, one big connected cluster). ELA lights up content, not a splice.
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([60 + 40 * xx / w, 70 + 30 * yy / h, 50 + 20 * np.ones((h, w))], axis=-1)
    rng = np.random.default_rng(7)
    for cx in range(-200, 520, 140):
        for slope in (0.6, -0.6):
            band = np.abs((xx - cx) - slope * (yy - h / 2)) < 6
            img[band] = rng.normal(180, 50, (int(band.sum()), 3))
    p = tmp_path / "macro.jpg"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p, "JPEG", quality=93)
    e = analyze_forensics(p).ela
    assert e["outlier_block_fraction"] > 0.2, e  # the detail really is flagged...
    assert e["pattern"] == "diffuse" and e["outlier_bbox_norm"] is None, e  # ...but never reported as a region


def _jpeg_bytes(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def test_analyze_writes_artifacts(tmp_path):
    p = tmp_path / "a.jpg"
    _texture().save(p, "JPEG", quality=80)
    f = analyze_forensics(p, tmp_path / "out")
    assert f.jpeg_quality_estimate == 80 and set(f.artifacts) == {"ela", "noise"}
    assert all(Image.open(v).size == (320, 240) for v in f.artifacts.values())
    png = tmp_path / "a.png"
    _texture().save(png)
    assert analyze_forensics(png).jpeg_quality_estimate is None


def test_tiny_images_give_finite_results_without_warnings(tmp_path):
    import math
    import warnings
    for size in ((20, 12), (8, 8), (1, 1)):
        p = tmp_path / f"tiny{size[0]}x{size[1]}.jpg"
        _texture(5, (64, 64)).resize(size).save(p, "JPEG", quality=90)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # "mean of empty slice" would raise here
            f = analyze_forensics(p)
        assert all(math.isfinite(v) for v in (f.ela["mean_error"], f.noise["median_residual"]))
        assert f.noise["block"] <= min(size)
