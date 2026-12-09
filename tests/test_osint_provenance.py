import io
import struct
import zlib

from PIL import Image, PngImagePlugin

from skywatch.osint.provenance import analyze_provenance


def _jpeg(tmp_path, extra_segments=b""):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buf, "JPEG")
    b = buf.getvalue()
    p = tmp_path / "x.jpg"
    p.write_bytes(b[:2] + extra_segments + b[2:])  # insert right after SOI
    return p


def _seg(marker, payload):
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def test_plain_jpeg_has_no_signals(tmp_path):
    p = analyze_provenance(_jpeg(tmp_path))
    assert p.format == "jpeg" and not p.c2pa_present and not p.generator_fingerprints
    assert any("absence proves nothing" in n for n in p.notes)


def test_jpeg_c2pa_jumbf_detected_not_validated(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "c2pa", None)  # simulate the optional library being absent
    jumbf = b"JP\x00\x01\x00\x00\x00\x01" + b"\x00\x00\x00\x20jumb\x00\x00\x00\x18jumdc2pa"
    p = analyze_provenance(_jpeg(tmp_path, _seg(0xEB, jumbf)))
    assert p.c2pa_present and p.c2pa_validated is None
    assert any("NOT cryptographically validated" in n for n in p.notes)


def test_jpeg_xmp_ai_source_type(tmp_path):
    xmp = (b'http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta><rdf:Description '
           b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" '
           b'xmp:CreatorTool="Adobe Firefly"/></x:xmpmeta>')
    p = analyze_provenance(_jpeg(tmp_path, _seg(0xE1, xmp)))
    assert p.digital_source_type == "trainedAlgorithmicMedia" and "generative AI" in p.digital_source_meaning
    assert "Adobe Firefly" in p.software and any("Firefly" in g for g in p.generator_fingerprints)


def test_png_stable_diffusion_and_comfyui_and_cabx(tmp_path):
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a castle, Steps: 30, Sampler: Euler a, CFG scale: 7")
    info.add_text("workflow", '{"nodes": []}', zip=True)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "PNG", pnginfo=info)
    b = buf.getvalue()
    cabx = struct.pack(">I", 4) + b"caBX" + b"c2pa" + struct.pack(">I", zlib.crc32(b"caBXc2pa"))
    i = b.find(b"IEND") - 4
    path = tmp_path / "x.png"
    path.write_bytes(b[:i] + cabx + b[i:])
    p = analyze_provenance(path)
    assert p.format == "png" and p.c2pa_present
    assert any("Stable Diffusion" in g for g in p.generator_fingerprints)
    assert any("ComfyUI 'workflow'" in g for g in p.generator_fingerprints)


def test_unknown_format(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"hello")
    assert analyze_provenance(f).format == "unknown"


def test_classify_c2pa_status():
    from skywatch.osint.provenance import classify_status
    assert classify_status([]) == (True, True)
    assert classify_status(["signingCredential.untrusted"]) == (True, False)       # valid test signature
    assert classify_status(["assertion.dataHash.mismatch"]) == (False, False)        # tampered
    assert classify_status(["signingCredential.revoked", "x.untrusted"]) == (False, False)
