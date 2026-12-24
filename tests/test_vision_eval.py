"""The evaluation itself, on made-up labels and pictures (no download)."""

import numpy as np
from PIL import Image

from skywatch.eval import camera_bench
from skywatch.eval import vision_eval as v
from skywatch.perception.rfdetr_tool import Detection

HEAD = "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"


def test_select_leaves_out_unusable_photos_and_odd_ids(tmp_path):
    a, b, c = "a" * 16, "b" * 16, "c" * 16
    rows = [f"{a},x,/m/0cmf2,1,0.4,0.6,0.4,0.5,0,0,0,0,0", f"{b},x,/m/0cmf2,1,0.4,0.6,0.4,0.5,0,0,1,0,0",
            f"{c},x,/m/other,1,0,1,0,1,0,0,0,0,0", "../../etc/passwd,x,/m/0cmf2,1,0,1,0,1,0,0,0,0,0"]
    (tmp_path / "l.csv").write_text(HEAD + "\n".join(rows) + "\n")
    chosen, boxes = v.select(tmp_path / "l.csv")
    assert chosen["airplane"] == [a] and chosen["none"] == [c] and chosen["face"] == []
    assert boxes[a] == [("airplane", 0.4, 0.4, 0.6, 0.5)]


def test_covered_counts_the_padding_and_the_extra_blur():
    im = Image.new("RGB", (100, 100))
    n, extra = v._covered(im, [(10, 10, 30, 30)], [(0.10, 0.10, 0.30, 0.30), (0.7, 0.7, 0.9, 0.9)])
    assert n == 1 and abs(extra - (30 * 30 - 20 * 20) / 10_000) < 1e-9


def test_detection_and_distance_scores(tmp_path):
    a = np.full((400, 600, 3), 200, np.uint8)
    a[180:220, 250:350] = 20
    Image.fromarray(a).save(tmp_path / "p.jpg", quality=95)
    chosen = {"airplane": ["p"], "helicopter": [], "bird": [], "none": ["p"]}
    boxes = {"p": [("airplane", 250 / 600, 0.45, 350 / 600, 0.55)]}

    def dark(im, tiled=True):
        ys, xs = np.nonzero(np.asarray(im.convert("L")) < 110)
        ok = len(xs) and (tiled or xs.max() - xs.min() > 20)
        return [Detection("aircraft", "airplane", 0.9, (xs.min(), ys.min(), xs.max(), ys.max()), "t")] if ok else []
    d = v.eval_detect(tmp_path, chosen, boxes, dark)
    assert d["airplane"]["called_aircraft"] == 1.0 and d["none"]["called_aircraft"] == 1.0 and d["bird"]["photos"] == 0
    e = v.eval_distance(tmp_path, chosen, boxes, dark)
    assert e["aircraft"] == 1 and e["found_by_width_px"][36] == {"tiled": 1.0, "whole_frame": 1.0}
    assert e["found_by_width_px"][16] == {"tiled": 1.0, "whole_frame": 0.0}


def test_simulated_cameras_do_no_harm():
    r = camera_bench.run([101])
    base = r["sound only"]["adsb_right"]
    assert set(r) == set(camera_bench.CASES) and r["aimed"]["source_in_view"] > 3 * r["fixed"]["source_in_view"]
    assert all(n["adsb_right"] >= base - 4 for n in r.values())
