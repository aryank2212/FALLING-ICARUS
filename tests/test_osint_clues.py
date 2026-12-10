from skywatch.osint.clues import country_scores, decode_plus_code, extract, name_candidates, prose_names


def kinds(cs):
    return {(c.kind, c.value) for c in cs.clues}


def test_phone_prefixes_and_nanp_caribbean():
    cs = extract([("ocr:M1", "Call +49 30 1234567 or 0091 98765 43210, Kingston office +1 876 555 0101")])
    k = kinds(cs)
    assert ("phone_prefix", "+49") in k and ("phone_prefix", "+91") in k
    jm = [c for c in cs.clues if c.kind == "phone_prefix" and c.value == "+1"]
    assert jm and jm[0].countries == {"JM": 1.0}          # area code 876 is Jamaica, not US/Canada


def test_cctlds_generic_tlds_ignored_and_uk_maps_to_gb():
    cs = extract([("ocr:M1", "www.baeckerei.de  shop.example.co.uk  cool.io  info@firma.at")])
    cc = {c.value: c.countries for c in cs.clues if c.kind == "cctld"}
    assert cc[".de"] == {"DE": 1.0} and cc[".uk"] == {"GB": 1.0} and cc[".at"] == {"AT": 1.0}
    assert ".io" not in cc


def test_coordinates_dms_decimal_and_plus_codes():
    cs = extract([("caption", "Seen at 52°30'52\"N 13°22'06\"E, also 48.8584, 2.2945 and 8FVC9G8F+6X")])
    pts = [(c.lat, c.lon) for c in cs.clues if c.lat is not None]
    near = lambda la, lo: any(abs(a - la) < 0.002 and abs(b - lo) < 0.002 for a, b in pts)  # noqa: E731
    assert near(52.5144, 13.3683) and near(48.8584, 2.2945)
    assert any(c.kind == "plus_code" for c in cs.clues)
    lat, lon, r = decode_plus_code("8FVC9G8F+6X")
    assert abs(lat - 47.3656) < 0.001 and abs(lon - 8.5249) < 0.001 and r < 20


def test_postcodes_currency_letters_and_streets():
    cs = extract([("ocr:M1", "Sadar Bazaar, Delhi 110006  ₹ 250"), ("ocr:M2", "SW1A 1AA London"), ("ocr:M3", "Wilhelmstraße 4  Bäckerei")])
    k = kinds(cs)
    assert ("currency", "₹") in k and ("postcode", "SW1A 1AA") in k
    assert ("letters", "German ß") in k                   # lower(), not casefold(): ß must survive
    assert any(c.kind == "street_word" and c.countries.get("IN") for c in cs.clues)


def test_country_scores_rank_the_consistent_country_first():
    cs = extract([("ocr:M1", "Wilhelmstraße 42\nBäckerei Müller Tel +49 30 1234567\nwww.mueller-backwaren.de")])
    top = country_scores(cs.clues)
    assert top[0]["country"] == "DE" and top[0]["share"] > 0.6 and top[0]["evidence"]


def test_name_candidates_strip_house_numbers_phones_and_keep_non_latin():
    names = name_candidates([("Wilhelmstraße 42", 96.0, "ocr:M1"), ("Bäckerei Müller Tel +49 30 1234567", 95.0, "ocr:M1"),
                             ("चाँदनी चौक मेट्रो स्टेशन", 93.0, "ocr:M2"), ("OPEN", 99.0, "ocr:M1")])
    q = [n["query"] for n in names]
    assert "Wilhelmstraße" in q and "Bäckerei Müller" in q and "चाँदनी चौक मेट्रो स्टेशन" in q
    assert "OPEN" not in q and not any("+49" in x or "42" in x for x in q)
    assert names[0]["street"] is True


def test_prose_names_skip_sentence_starts_and_split_hashtags():
    n = prose_names("Spotted this over the Tiergarten in Berlin! #NewYorkCity #rain")
    assert "Tiergarten" in n and "Berlin" in n and "New York City" in n and "Spotted" not in n


def test_language_clue_needs_confidence():
    weak = extract([("caption", "e la")])        # too short to say anything
    assert not [c for c in weak.clues if c.kind == "language"]
    strong = extract([("caption", "Улица Тверская, Москва, Россия")])
    assert any(c.kind == "language" and "RU" in c.countries for c in strong.clues)
