import argparse

import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.commands import register_all


def test_cli_plugins_register_and_run(capsys):
    sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
    assert "version" in register_all(sub)
    assert main(["version"]) == 0 and capsys.readouterr().out.startswith("skywatch ")


def test_duplicate_cli_command_fails_loudly():
    sub = argparse.ArgumentParser().add_subparsers(dest="cmd")
    register_all(sub)
    with pytest.raises(argparse.ArgumentError):
        register_all(sub)  # registering the same commands twice must not silently shadow


def test_route_plugins_and_extension_listing(tmp_path, monkeypatch):
    from skywatch.dashboard import app as app_mod
    from skywatch.sim.synthetic import generate
    static = tmp_path / "static"
    (static / "ext").mkdir(parents=True)
    (static / "ext" / "b-two.js").write_text("// two")
    (static / "ext" / "a-one.js").write_text("// one")
    (static / "ext" / "notes.md").write_text("not a script")
    for f in ("index.html", "node.html"):
        (static / f).write_text((app_mod.STATIC / f).read_text())
    monkeypatch.setattr(app_mod, "STATIC", static)
    c = TestClient(app_mod.create_app(generate(seed=7), data_dir=tmp_path / "data", brain_kind="scripted"))
    assert c.get("/api/version").json()["version"]
    assert c.get("/api/ui/extensions").json() == ["/static/ext/a-one.js", "/static/ext/b-two.js"]  # sorted, .js only
    assert c.get("/static/ext/a-one.js").text == "// one"
    assert c.get("/static/../app.py").status_code == 404
