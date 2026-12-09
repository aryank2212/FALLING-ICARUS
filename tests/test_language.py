import pytest
from fastapi.testclient import TestClient

from skywatch.cli import main
from skywatch.osint.language import detect

CASES = [
    ("The quick brown fox jumps over the lazy dog and this is a test of the system", "en"),
    ("Der Hund ist nicht mit dem Ball auf der Straße, und die Katze auch nicht", "de"),
    ("Le chat est sur la table et le chien dans le jardin avec les enfants", "fr"),
    ("El perro está en la casa y no quiere salir para jugar con los niños", "es"),
    ("Witamy w Polsce, to jest bardzo ładne miasto i nie ma deszczu", "pl"),
    ("Привіт, як справи? Це тест і все добре, але не сьогодні", "uk"),
    ("Привет, как дела? Это тест, и всё хорошо, но не сегодня", "ru"),
    ("سلام دوست من، چطوری؟ این یک آزمایش است", "fa"),
    ("مرحبا بكم في المدينة القديمة", "ar"),
    ("東京の天気は晴れです", "ja"),
    ("北京天气很好", "zh"),
    ("안녕하세요 반갑습니다", "ko"),
    ("ร้านอาหารไทย", "th"),
    ("Καλημέρα από την Αθήνα", "el"),
    ("שלום עולם", "he"),
]


@pytest.mark.parametrize("text,lang", CASES)
def test_detect_top_language(text, lang):
    r = detect(text)
    assert r["languages"][0]["lang"] == lang, r
    assert r["languages"][0]["evidence"]


def test_scripts_and_empty():
    r = detect("Hello Привет")
    assert set(r["scripts"]) == {"Latin", "Cyrillic"}
    assert detect("")["confidence"] == "none" and detect("1234 !!")["languages"] == []
    assert detect("ร้านอาหารไทย")["confidence"] == "high"
    assert detect("Pharmacy")["confidence"] == "low"   # one Latin word is never confident


def test_cli_and_api(capsys, tmp_path):
    assert main(["lang", "Привіт", "як", "справи"]) == 0
    assert "Ukrainian" in capsys.readouterr().out
    from skywatch.dashboard.app import create_app
    from skywatch.sim.synthetic import generate
    c = TestClient(create_app(generate(seed=7), data_dir=tmp_path, brain_kind="scripted"))
    assert c.post("/api/desk/language", json={"text": "שלום עולם"}).json()["languages"][0]["lang"] == "he"
    assert c.post("/api/desk/language", json={"text": ""}).status_code == 422
