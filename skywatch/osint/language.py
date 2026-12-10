"""Offline script and language hints for captions and OCR'd signs (no network, no models).

A caption in Ukrainian or a shop sign in Thai is a cheap, strong cue about *where* a photo
could have been taken. This module returns:

* ``scripts``: share of letters per Unicode script (Latin, Cyrillic, Arabic, Han, ...)
* ``languages``: ranked language guesses with a score in [0, 1] and the evidence used
  (distinctive letters or common function words), so an analyst can see *why*

It is a hint generator, not a classifier with guarantees: short text, names and mixed-language
signs are ambiguous, and the result says so (``confidence: low``). It never guesses a
person's nationality or identity; it describes text.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Unicode name prefix -> script label
_SCRIPT_PREFIX = {
    "LATIN": "Latin", "CYRILLIC": "Cyrillic", "GREEK": "Greek", "ARABIC": "Arabic", "HEBREW": "Hebrew",
    "CJK": "Han", "HIRAGANA": "Hiragana", "KATAKANA": "Katakana", "HANGUL": "Hangul",
    "DEVANAGARI": "Devanagari", "BENGALI": "Bengali", "GURMUKHI": "Gurmukhi", "GUJARATI": "Gujarati",
    "TAMIL": "Tamil", "TELUGU": "Telugu", "KANNADA": "Kannada", "MALAYALAM": "Malayalam",
    "THAI": "Thai", "LAO": "Lao", "KHMER": "Khmer", "MYANMAR": "Myanmar", "GEORGIAN": "Georgian",
    "ARMENIAN": "Armenian", "ETHIOPIC": "Ethiopic", "SINHALA": "Sinhala", "TIBETAN": "Tibetan",
}

# scripts that (nearly) pin down one language
_SCRIPT_LANG = {
    "Greek": "el", "Hebrew": "he", "Hangul": "ko", "Thai": "th", "Lao": "lo", "Khmer": "km",
    "Myanmar": "my", "Georgian": "ka", "Armenian": "hy", "Bengali": "bn", "Gurmukhi": "pa",
    "Gujarati": "gu", "Tamil": "ta", "Telugu": "te", "Kannada": "kn", "Malayalam": "ml",
    "Sinhala": "si", "Tibetan": "bo", "Ethiopic": "am",
}

LANG_NAMES = {
    "en": "English", "de": "German", "fr": "French", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish", "pl": "Polish",
    "cs": "Czech", "sk": "Slovak", "hu": "Hungarian", "ro": "Romanian", "tr": "Turkish", "id": "Indonesian/Malay",
    "vi": "Vietnamese", "hr": "Croatian/Bosnian/Serbian (Latin)", "lt": "Lithuanian", "lv": "Latvian", "et": "Estonian",
    "ru": "Russian", "uk": "Ukrainian", "be": "Belarusian", "bg": "Bulgarian", "sr": "Serbian (Cyrillic)",
    "mk": "Macedonian", "kk": "Kazakh", "mn": "Mongolian", "ar": "Arabic", "fa": "Persian", "ur": "Urdu",
    "ps": "Pashto", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "hi": "Hindi/Marathi/Nepali (Devanagari)",
    "el": "Greek", "he": "Hebrew", "th": "Thai", "lo": "Lao", "km": "Khmer", "my": "Burmese", "ka": "Georgian",
    "hy": "Armenian", "bn": "Bengali", "pa": "Punjabi", "gu": "Gujarati", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "ml": "Malayalam", "si": "Sinhala", "bo": "Tibetan", "am": "Amharic/Tigrinya",
}

# distinctive letters (a single occurrence is strong evidence)
_MARKERS: dict[str, str] = {
    "uk": "іїєґ", "be": "ўі", "sr": "ђјљњћџ", "mk": "ѓќѕјљњ", "kk": "әғқңөұүһі", "mn": "өү",
    "bg": "ъ", "ru": "ыэъё",
    "fa": "پچژگک", "ur": "ٹڈڑںےھ", "ps": "ټډړږښګڼ",
    "de": "ßäöü", "fr": "çœèêëàâîïûù", "es": "ñ¿¡áéíóú", "pt": "ãõçâêô", "it": "àèìòù",
    "pl": "ąćęłńśźż", "cs": "ěřůčšž", "sk": "ľĺŕôäčšž", "hu": "őűöüáé", "ro": "ășțâî", "tr": "ğışçöü",
    "sv": "åäö", "da": "æøå", "no": "æøå", "fi": "äö", "vi": "ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ",
    "hr": "čćđšž", "lt": "ąčęėįšųūž", "lv": "āčēģīķļņšūž", "et": "õäöü", "nl": "ĳ",
}

# common function words (lower case)
_WORDS: dict[str, set[str]] = {
    "en": set("the and of to in is it that for on with as was are this be at by not you from".split()),
    "de": set("der die das und ist nicht ein eine zu mit auf für von den im sich auch".split()),
    "fr": set("le la les et est un une des du pour dans que qui pas sur au avec ce".split()),
    "es": set("el la los las y es un una de del que en por para con no se su al".split()),
    "it": set("il la lo gli le e è un una di che per non con del della sono si".split()),
    "pt": set("o a os as e é um uma de do da que em para com não no na se".split()),
    "nl": set("de het een en is van dat niet op te zijn met voor in ook".split()),
    "sv": set("och är en ett att det som på för med inte av till den".split()),
    "da": set("og er en et at det som på for med ikke af til den jeg".split()),
    "no": set("og er en et at det som på for med ikke av til den jeg".split()),
    "fi": set("ja on ei se että oli ovat mutta kun tai myös hän".split()),
    "pl": set("i w nie na jest się z że do to jak ale od".split()),
    "cs": set("a je v se na že to s z do jsou jak ale".split()),
    "hu": set("a az és egy hogy nem is van meg de ez".split()),
    "ro": set("și în de la cu nu este un o că pe din".split()),
    "tr": set("ve bir bu da de için ile ne çok var değil".split()),
    "id": set("dan yang di ini itu dengan untuk tidak ada dari ke".split()),
    "vi": set("và của là có không được trong những một cho này".split()),
    "ru": set("и в не на что с он я как это по но из".split()),
    "uk": set("і в не на що з він я як це та але до".split()),
    "bg": set("и в не на че с той аз как това за но от".split()),
}

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    first = name.split(" ")[0]
    return _SCRIPT_PREFIX.get(first, "Other")


def detect(text: str, top: int = 3) -> dict:
    text = unicodedata.normalize("NFC", text or "")[:20_000]
    scripts = Counter(s for s in map(_script, text) if s)
    n = sum(scripts.values())
    out: dict = {"letters": n, "scripts": {k: round(v / n, 3) for k, v in scripts.most_common()} if n else {},
                 "languages": [], "confidence": "none"}
    if not n:
        return out
    low = text.lower()
    words = _WORD_RE.findall(low)
    letters = Counter(c for c in low if c.isalpha())
    score: dict[str, float] = {}
    why: dict[str, list[str]] = {}

    def add(lang: str, s: float, reason: str) -> None:
        score[lang] = score.get(lang, 0.0) + s
        why.setdefault(lang, []).append(reason)

    main = scripts.most_common(1)[0][0]
    # scripts that point at one language
    for s, share in scripts.items():
        if s in _SCRIPT_LANG and share >= 0.2:
            add(_SCRIPT_LANG[s], 3 * share, f"{s} script")
    if scripts.get("Hiragana") or scripts.get("Katakana"):
        add("ja", 3.0, "kana")
    elif scripts.get("Han", 0) >= 0.2:
        add("zh", 3 * scripts["Han"], "Han characters without kana")
    if scripts.get("Devanagari", 0) >= 0.2:
        add("hi", 3 * scripts["Devanagari"], "Devanagari script")
    if main == "Arabic":
        add("ar", 1.0, "Arabic script")
    if main == "Cyrillic":
        add("ru", 0.5, "Cyrillic script (Russian is the most common)")
    # distinctive letters
    for lang, chars in _MARKERS.items():
        hits = [c for c in chars if letters.get(c)]
        if hits:
            add(lang, 1.0 + 0.3 * len(hits), "letters " + "".join(hits))
    # function words (Latin/Cyrillic languages)
    if words:
        wc = Counter(words)
        for lang, vocab in _WORDS.items():
            hits = [w for w in vocab if w in wc]
            if hits:
                frac = sum(wc[w] for w in hits) / len(words)
                add(lang, 4 * frac + 0.2 * len(hits), "words " + ", ".join(sorted(hits)[:6]))
    if main == "Latin" and not score:
        add("en", 0.1, "Latin script, nothing more specific")
    if not score:
        return out
    total = sum(score.values())
    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:top]
    out["languages"] = [{"lang": k, "name": LANG_NAMES.get(k, k), "score": round(v / total, 3),
                         "evidence": why[k]} for k, v in ranked]
    lead = ranked[0][1] / total
    margin = lead - (ranked[1][1] / total if len(ranked) > 1 else 0)
    if margin >= 0.9 and ranked[0][0] in {*_SCRIPT_LANG.values(), "ja", "zh"}:
        # the script alone settles it (Thai, Hangul, kana, ...); length matters much less
        out["confidence"] = "high" if n >= 8 else "medium" if n >= 2 else "low"
    else:
        out["confidence"] = "high" if n >= 40 and margin >= 0.3 else "medium" if n >= 15 and margin >= 0.15 else "low"
    return out
