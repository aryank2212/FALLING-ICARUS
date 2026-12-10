import io
import shutil
import struct
import subprocess

import pytest
from PIL import Image

from skywatch.osint.metadata import analyze_metadata, filename_clues
from skywatch.osint.unfurl import unfurl

XMP = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       b'<rdf:Description xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
       b'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" '
       b'xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#" photoshop:City="Berlin" photoshop:Country="Germany" '
       b'xmp:CreatorTool="Adobe Photoshop 25.0"><dc:creator><rdf:Seq><rdf:li>Jane Doe</rdf:li></rdf:Seq></dc:creator>'
       b'<xmpMM:History><rdf:Seq><rdf:li stEvt:action="saved" stEvt:when="2024-05-12T18:00:00+02:00" stEvt:softwareAgent="Adobe Photoshop 25.0"/>'
       b'</rdf:Seq></xmpMM:History></rdf:Description></rdf:RDF></x:xmpmeta>')


def _iim(rec, ds, val):
    v = val.encode()
    return bytes([0x1C, rec, ds]) + struct.pack(">H", len(v)) + v


def crafted_jpeg(path):
    ex = Image.Exif()
    ex[0x010F], ex[0x0110], ex[0x0131], ex[0x013B], ex[0x0132] = "Apple", "iPhone 14 Pro", "Adobe Photoshop 25.0", "Jane Doe", "2024:05:12 18:00:00"
    sub = ex.get_ifd(0x8769)
    sub[0x9003], sub[0x9011], sub[0xA431] = "2024:05:12 10:30:00", "+02:00", "SN123456"
    gps = ex.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = "N", (52.0, 30.0, 52.0), "E", (13.0, 22.0, 6.0)
    gps[16], gps[17], gps[7], gps[29], gps[31] = "T", 245.5, (8.0, 30.0, 1.0), "2024:05:12", 6.0
    buf = io.BytesIO()
    Image.new("RGB", (320, 200), (120, 140, 160)).save(buf, "JPEG", exif=ex, xmp=XMP, quality=90)
    raw = buf.getvalue()
    data = _iim(2, 90, "Berlin") + _iim(2, 101, "Germany") + _iim(2, 100, "DEU") + _iim(2, 80, "Jane Doe") + \
        _iim(2, 55, "20240512") + _iim(2, 60, "103000+0200") + _iim(2, 120, "Crowds near the Brandenburg Gate")
    res = b"8BIM" + struct.pack(">H", 0x0404) + b"\x00\x00" + struct.pack(">I", len(data)) + data + (b"\x00" if len(data) % 2 else b"")
    seg = b"Photoshop 3.0\x00" + res
    raw = raw[:2] + b"\xff\xed" + struct.pack(">H", len(seg) + 2) + seg + raw[2:]
    path.write_bytes(raw)
    return path


def test_deep_metadata_exif_gps_xmp_iptc_and_privacy(tmp_path):
    md = analyze_metadata(crafted_jpeg(tmp_path / "x.jpg"), "IMG_20240512_103000.jpg")
    assert md.device == {"Make": "Apple", "Model": "iPhone 14 Pro"}
    assert abs(md.gps["lat"] - 52.5144) < 1e-3 and md.gps["img_direction_deg"] == 245.5 and md.gps["h_positioning_error_m"] == 6.0
    assert md.gps["utc"].startswith("2024-05-12T08:30:01")
    assert md.utc_offset_minutes == 120 and md.utc_offset_source == "EXIF OffsetTimeOriginal"
    assert md.location_fields["IPTC City"] == "Berlin" and md.location_fields["XMP City"] == "Berlin"
    # personal fields are reported as present, never with their values
    assert {"EXIF Artist", "EXIF BodySerialNumber", "IPTC By-line", "XMP creator"} <= set(md.withheld)
    blob = str(md.to_dict())
    assert "Jane Doe" not in blob and "SN123456" not in blob
    assert md.edit_history and md.edit_history[0]["softwareAgent"] == "Adobe Photoshop 25.0"
    assert any("edited with" in f["detail"] for f in md.findings)
    utc = {t["source"]: t["utc"] for t in md.times}
    assert utc["EXIF DateTimeOriginal"].startswith("2024-05-12T08:30:00") and utc["IPTC DateCreated"].startswith("2024-05-12T08:30:00")


def test_xmp_with_entities_is_not_parsed(tmp_path):
    evil = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><x:xmpmeta xmlns:x="adobe:ns:meta/">&a;</x:xmpmeta>'
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", xmp=evil)
    p = tmp_path / "e.jpg"
    p.write_bytes(buf.getvalue())
    md = analyze_metadata(p)
    assert "not parsed" in md.xmp.get("error", "")


def test_filename_clues():
    assert filename_clues("PXL_20240512_083000123.jpg")["time"] == "2024-05-12T08:30:00+00:00"
    wa = filename_clues("IMG-20240512-WA0003.jpg")
    assert wa["time"].startswith("2024-05-12") and "messaging apps" in wa["note"]
    assert filename_clues("FB_IMG_1715500000000.jpg")["time"].startswith("2024-05-12T07:46:40")
    assert "time" not in filename_clues("holiday.jpg")


def test_unfurl_nested_base64_timestamps_and_tracking():
    import base64
    b = base64.urlsafe_b64encode(b"https://evil.example/login?x=1").decode().rstrip("=")
    u = ("https://l.facebook.com/l.php?u=https%3A%2F%2Fnews.example.com%2Fstory%3Fid%3D1715500000&igsh=abc"
         f"&fbclid=IwAR1&next={b}&ts=1715500000123&utm_source=x")
    r = unfurl(u)
    assert "https://news.example.com/story?id=1715500000" in r.nested_urls and "https://evil.example/login?x=1" in r.nested_urls
    kinds = {t["kind"] for t in r.timestamps}
    assert {"unix seconds", "unix milliseconds"} <= kinds
    assert [s["param"] for s in r.sharer_ids] == ["igsh"]
    assert {t["param"] for t in r.tracking} == {"fbclid", "utm_source"}
    assert "fbclid" not in r.clean_url and "igsh" not in r.clean_url and "utm_source" not in r.clean_url
    uuid1 = unfurl("https://x.example/a/6650f0b7c2a1b2c3d4e5f6a7/b")
    assert any("ObjectId" in t["kind"] and t["utc"].startswith("2024-05-24") for t in uuid1.timestamps)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_video_metadata_location_creation_time_and_keyframes(tmp_path):
    from skywatch.osint.video import analyze_video, is_video
    p = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=10",
                    "-f", "lavfi", "-i", "color=c=red:duration=1.5:size=320x240:rate=10",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
                    "-metadata", "location=+52.5163+013.3777/", "-metadata", "creation_time=2024-05-12T08:30:00Z",
                    "-metadata", "artist=Jane Doe", "-movflags", "use_metadata_tags", str(p)], check=True, timeout=60)
    assert is_video(p.read_bytes()[:16])
    r = analyze_video(p, tmp_path / "frames")
    assert r.location == {"lat": 52.5163, "lon": 13.3777} and r.creation_time_utc.startswith("2024-05-12T08:30:00")
    assert len(r.keyframes) >= 2 and "Jane Doe" not in str(r.to_dict())
