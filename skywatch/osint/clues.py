"""Location clues in text: OCR'd signs, captions, page text, file names (#57). Offline, no network.

Each clue says which countries it points to and how strongly, and why:

* international phone prefixes (+49, 0091) printed on signs -> country (numbering plan only;
  numbers are never looked up and never leave this function)
* web/e-mail domains -> country-code TLD (.de, .co.uk; generic-use TLDs like .io/.tv are ignored)
* coordinates: decimal, degrees-minutes-seconds, and Open Location Codes (plus codes)
* postcode formats (UK, NL, CA, US, JP, BR, PL, PT, IN PIN...) -> country, plus a geocoding query
* currency signs (₹, €, £, ₽ ...), speed units (mph), street-type words (Straße, Marg, ulitsa, 路)
* the language and script of the text (osint/language.py)
* candidate place / business names worth searching in a gazetteer

Priors are combined additively per country (``country_scores``). A clue is a lead: a Hindi
sign can be in London, and a ``.de`` web address on a van can be anywhere.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from .language import detect as detect_language

# ---------------------------------------------------------------- reference data
COUNTRY_NAMES = {
    "AD": "Andorra", "AE": "United Arab Emirates", "AF": "Afghanistan", "AG": "Antigua and Barbuda", "AL": "Albania",
    "AM": "Armenia", "AO": "Angola", "AR": "Argentina", "AT": "Austria", "AU": "Australia", "AZ": "Azerbaijan",
    "BA": "Bosnia and Herzegovina", "BB": "Barbados", "BD": "Bangladesh", "BE": "Belgium", "BF": "Burkina Faso",
    "BG": "Bulgaria", "BH": "Bahrain", "BI": "Burundi", "BJ": "Benin", "BN": "Brunei", "BO": "Bolivia", "BR": "Brazil",
    "BS": "Bahamas", "BT": "Bhutan", "BW": "Botswana", "BY": "Belarus", "BZ": "Belize", "CA": "Canada",
    "CD": "DR Congo", "CF": "Central African Republic", "CG": "Congo", "CH": "Switzerland", "CI": "Côte d'Ivoire",
    "CL": "Chile", "CM": "Cameroon", "CN": "China", "CO": "Colombia", "CR": "Costa Rica", "CU": "Cuba",
    "CV": "Cabo Verde", "CY": "Cyprus", "CZ": "Czechia", "DE": "Germany", "DJ": "Djibouti", "DK": "Denmark",
    "DM": "Dominica", "DO": "Dominican Republic", "DZ": "Algeria", "EC": "Ecuador", "EE": "Estonia", "EG": "Egypt",
    "ER": "Eritrea", "ES": "Spain", "ET": "Ethiopia", "FI": "Finland", "FJ": "Fiji", "FR": "France", "GA": "Gabon",
    "GB": "United Kingdom", "GD": "Grenada", "GE": "Georgia", "GH": "Ghana", "GM": "Gambia", "GN": "Guinea",
    "GQ": "Equatorial Guinea", "GR": "Greece", "GT": "Guatemala", "GW": "Guinea-Bissau", "GY": "Guyana",
    "HK": "Hong Kong", "HN": "Honduras", "HR": "Croatia", "HT": "Haiti", "HU": "Hungary", "ID": "Indonesia",
    "IE": "Ireland", "IL": "Israel", "IN": "India", "IQ": "Iraq", "IR": "Iran", "IS": "Iceland", "IT": "Italy",
    "JM": "Jamaica", "JO": "Jordan", "JP": "Japan", "KE": "Kenya", "KG": "Kyrgyzstan", "KH": "Cambodia",
    "KM": "Comoros", "KN": "Saint Kitts and Nevis", "KP": "North Korea", "KR": "South Korea", "KW": "Kuwait",
    "KZ": "Kazakhstan", "LA": "Laos", "LB": "Lebanon", "LC": "Saint Lucia", "LI": "Liechtenstein", "LK": "Sri Lanka",
    "LR": "Liberia", "LS": "Lesotho", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "LY": "Libya",
    "MA": "Morocco", "MC": "Monaco", "MD": "Moldova", "ME": "Montenegro", "MG": "Madagascar", "MK": "North Macedonia",
    "ML": "Mali", "MM": "Myanmar", "MN": "Mongolia", "MO": "Macao", "MR": "Mauritania", "MT": "Malta",
    "MU": "Mauritius", "MV": "Maldives", "MW": "Malawi", "MX": "Mexico", "MY": "Malaysia", "MZ": "Mozambique",
    "NA": "Namibia", "NE": "Niger", "NG": "Nigeria", "NI": "Nicaragua", "NL": "Netherlands", "NO": "Norway",
    "NP": "Nepal", "NZ": "New Zealand", "OM": "Oman", "PA": "Panama", "PE": "Peru", "PG": "Papua New Guinea",
    "PH": "Philippines", "PK": "Pakistan", "PL": "Poland", "PR": "Puerto Rico", "PS": "Palestine", "PT": "Portugal",
    "PY": "Paraguay", "QA": "Qatar", "RO": "Romania", "RS": "Serbia", "RU": "Russia", "RW": "Rwanda",
    "SA": "Saudi Arabia", "SB": "Solomon Islands", "SC": "Seychelles", "SD": "Sudan", "SE": "Sweden", "SG": "Singapore",
    "SI": "Slovenia", "SK": "Slovakia", "SL": "Sierra Leone", "SM": "San Marino", "SN": "Senegal", "SO": "Somalia",
    "SR": "Suriname", "SS": "South Sudan", "SV": "El Salvador", "SY": "Syria", "SZ": "Eswatini", "TD": "Chad",
    "TG": "Togo", "TH": "Thailand", "TJ": "Tajikistan", "TL": "Timor-Leste", "TM": "Turkmenistan", "TN": "Tunisia",
    "TO": "Tonga", "TR": "Türkiye", "TT": "Trinidad and Tobago", "TW": "Taiwan", "TZ": "Tanzania", "UA": "Ukraine",
    "UG": "Uganda", "US": "United States", "UY": "Uruguay", "UZ": "Uzbekistan", "VA": "Vatican City",
    "VC": "Saint Vincent and the Grenadines", "VE": "Venezuela", "VN": "Vietnam", "VU": "Vanuatu", "WS": "Samoa",
    "XK": "Kosovo", "YE": "Yemen", "ZA": "South Africa", "ZM": "Zambia", "ZW": "Zimbabwe", "GL": "Greenland",
    "FO": "Faroe Islands", "GI": "Gibraltar", "AW": "Aruba", "CW": "Curaçao", "RE": "Réunion", "NC": "New Caledonia",
    "PF": "French Polynesia", "GP": "Guadeloupe", "MQ": "Martinique", "GF": "French Guiana", "BM": "Bermuda",
    "KY": "Cayman Islands", "GU": "Guam", "MP": "Northern Mariana Islands", "AS": "American Samoa", "VI": "US Virgin Islands",
    "VG": "British Virgin Islands", "TC": "Turks and Caicos", "AI": "Anguilla", "MS": "Montserrat", "SX": "Sint Maarten",
    "IM": "Isle of Man", "JE": "Jersey", "GG": "Guernsey", "FK": "Falkland Islands", "BQ": "Caribbean Netherlands",
    "PM": "Saint Pierre and Miquelon", "SH": "Saint Helena", "ST": "São Tomé and Príncipe", "NR": "Nauru",
    "KI": "Kiribati", "TV": "Tuvalu", "MH": "Marshall Islands", "FM": "Micronesia", "PW": "Palau", "CK": "Cook Islands",
    "NU": "Niue", "TK": "Tokelau", "WF": "Wallis and Futuna", "NF": "Norfolk Island", "IO": "British Indian Ocean Territory",
    "YT": "Mayotte",
}

CALLING_CODES: dict[str, list[str]] = {
    "1": ["US", "CA"], "7": ["RU", "KZ"], "20": ["EG"], "27": ["ZA"], "30": ["GR"], "31": ["NL"], "32": ["BE"],
    "33": ["FR"], "34": ["ES"], "36": ["HU"], "39": ["IT"], "40": ["RO"], "41": ["CH"], "43": ["AT"], "44": ["GB"],
    "45": ["DK"], "46": ["SE"], "47": ["NO"], "48": ["PL"], "49": ["DE"], "51": ["PE"], "52": ["MX"], "53": ["CU"],
    "54": ["AR"], "55": ["BR"], "56": ["CL"], "57": ["CO"], "58": ["VE"], "60": ["MY"], "61": ["AU"], "62": ["ID"],
    "63": ["PH"], "64": ["NZ"], "65": ["SG"], "66": ["TH"], "81": ["JP"], "82": ["KR"], "84": ["VN"], "86": ["CN"],
    "90": ["TR"], "91": ["IN"], "92": ["PK"], "93": ["AF"], "94": ["LK"], "95": ["MM"], "98": ["IR"],
    "211": ["SS"], "212": ["MA"], "213": ["DZ"], "216": ["TN"], "218": ["LY"], "220": ["GM"], "221": ["SN"],
    "222": ["MR"], "223": ["ML"], "224": ["GN"], "225": ["CI"], "226": ["BF"], "227": ["NE"], "228": ["TG"],
    "229": ["BJ"], "230": ["MU"], "231": ["LR"], "232": ["SL"], "233": ["GH"], "234": ["NG"], "235": ["TD"],
    "236": ["CF"], "237": ["CM"], "238": ["CV"], "239": ["ST"], "240": ["GQ"], "241": ["GA"], "242": ["CG"],
    "243": ["CD"], "244": ["AO"], "245": ["GW"], "246": ["IO"], "248": ["SC"], "249": ["SD"], "250": ["RW"],
    "251": ["ET"], "252": ["SO"], "253": ["DJ"], "254": ["KE"], "255": ["TZ"], "256": ["UG"], "257": ["BI"],
    "258": ["MZ"], "260": ["ZM"], "261": ["MG"], "262": ["RE", "YT"], "263": ["ZW"], "264": ["NA"], "265": ["MW"],
    "266": ["LS"], "267": ["BW"], "268": ["SZ"], "269": ["KM"], "290": ["SH"], "291": ["ER"], "297": ["AW"],
    "298": ["FO"], "299": ["GL"], "350": ["GI"], "351": ["PT"], "352": ["LU"], "353": ["IE"], "354": ["IS"],
    "355": ["AL"], "356": ["MT"], "357": ["CY"], "358": ["FI"], "359": ["BG"], "370": ["LT"], "371": ["LV"],
    "372": ["EE"], "373": ["MD"], "374": ["AM"], "375": ["BY"], "376": ["AD"], "377": ["MC"], "378": ["SM"],
    "379": ["VA"], "380": ["UA"], "381": ["RS"], "382": ["ME"], "383": ["XK"], "385": ["HR"], "386": ["SI"],
    "387": ["BA"], "389": ["MK"], "420": ["CZ"], "421": ["SK"], "423": ["LI"], "500": ["FK"], "501": ["BZ"],
    "502": ["GT"], "503": ["SV"], "504": ["HN"], "505": ["NI"], "506": ["CR"], "507": ["PA"], "508": ["PM"],
    "509": ["HT"], "590": ["GP"], "591": ["BO"], "592": ["GY"], "593": ["EC"], "594": ["GF"], "595": ["PY"],
    "596": ["MQ"], "597": ["SR"], "598": ["UY"], "599": ["CW", "BQ"], "670": ["TL"], "672": ["NF"], "673": ["BN"],
    "674": ["NR"], "675": ["PG"], "676": ["TO"], "677": ["SB"], "678": ["VU"], "679": ["FJ"], "680": ["PW"],
    "681": ["WF"], "682": ["CK"], "683": ["NU"], "685": ["WS"], "686": ["KI"], "687": ["NC"], "688": ["TV"],
    "689": ["PF"], "690": ["TK"], "691": ["FM"], "692": ["MH"], "850": ["KP"], "852": ["HK"], "853": ["MO"],
    "855": ["KH"], "856": ["LA"], "880": ["BD"], "886": ["TW"], "960": ["MV"], "961": ["LB"], "962": ["JO"],
    "963": ["SY"], "964": ["IQ"], "965": ["KW"], "966": ["SA"], "967": ["YE"], "968": ["OM"], "970": ["PS"],
    "971": ["AE"], "972": ["IL"], "973": ["BH"], "974": ["QA"], "975": ["BT"], "976": ["MN"], "977": ["NP"],
    "992": ["TJ"], "993": ["TM"], "994": ["AZ"], "995": ["GE"], "996": ["KG"], "998": ["UZ"],
}
# North American Numbering Plan: +1 area codes outside the US/Canada
NANP_AREA = {"242": "BS", "246": "BB", "264": "AI", "268": "AG", "284": "VG", "340": "VI", "345": "KY", "441": "BM",
             "473": "GD", "649": "TC", "658": "JM", "664": "MS", "670": "MP", "671": "GU", "684": "AS", "721": "SX",
             "758": "LC", "767": "DM", "784": "VC", "787": "PR", "939": "PR", "809": "DO", "829": "DO", "849": "DO",
             "868": "TT", "869": "KN", "876": "JM"}

# ccTLDs widely used as generic brands; they say nothing about place
GENERIC_CCTLDS = {"io", "co", "ai", "tv", "me", "fm", "ly", "gg", "to", "cc", "ws", "nu", "tk", "ml", "ga", "cf", "gq",
                  "sh", "ac", "im", "vc", "la", "is", "it", "so", "gl", "st", "am", "ms"}  # .it/.is mostly genuine but collide with English words
TLD_COUNTRY_FIX = {"uk": "GB", "su": "RU", "eu": None}
# brand domains that use a ccTLD as a pun ("linktr.ee", "youtu.be"): no country information
BRAND_DOMAINS = {"linktr.ee", "youtu.be", "goo.gl", "instagr.am", "spoti.fi", "lnkd.in", "flic.kr", "del.icio.us", "notion.so",
                 "cutt.ly", "bit.ly", "ow.ly", "is.gd", "v.gd", "t.ly", "x.co", "t.co", "wa.me", "t.me", "fb.me", "wp.me",
                 "amzn.to", "redd.it", "discord.gg", "twitch.tv", "about.me", "apple.co", "pin.it", "tiny.cc", "trib.al",
                 "dlvr.it", "buff.ly", "mailchi.mp", "rebrand.ly", "shor.by", "msft.it", "ibm.co", "nyti.ms", "wapo.st",
                 "reut.rs", "bbc.in", "cnn.it", "on.ft.com", "lin.ee", "page.link", "app.link", "onelink.me"}

LANG_COUNTRIES: dict[str, dict[str, float]] = {
    "hi": {"IN": 1.0, "NP": 0.35}, "bn": {"BD": 0.8, "IN": 0.6}, "pa": {"IN": 0.9, "PK": 0.3}, "gu": {"IN": 1.0},
    "ta": {"IN": 0.8, "LK": 0.5, "SG": 0.25, "MY": 0.2}, "te": {"IN": 1.0}, "kn": {"IN": 1.0}, "ml": {"IN": 1.0},
    "ur": {"PK": 0.9, "IN": 0.4}, "si": {"LK": 1.0}, "ne": {"NP": 1.0},
    "ru": {"RU": 0.8, "BY": 0.25, "KZ": 0.25, "UA": 0.15, "KG": 0.15}, "uk": {"UA": 1.0}, "be": {"BY": 1.0},
    "bg": {"BG": 1.0}, "sr": {"RS": 0.8, "BA": 0.3, "ME": 0.2}, "mk": {"MK": 1.0}, "kk": {"KZ": 1.0}, "mn": {"MN": 1.0},
    "ar": {"SA": 0.2, "EG": 0.2, "AE": 0.15, "IQ": 0.12, "MA": 0.12, "DZ": 0.12, "JO": 0.1, "SY": 0.1, "LB": 0.1,
           "TN": 0.1, "KW": 0.08, "QA": 0.08, "OM": 0.08, "BH": 0.06, "YE": 0.08, "LY": 0.08, "SD": 0.08, "PS": 0.08},
    "fa": {"IR": 0.9, "AF": 0.35}, "ps": {"AF": 0.9, "PK": 0.3}, "he": {"IL": 1.0},
    "zh": {"CN": 0.7, "TW": 0.3, "HK": 0.25, "SG": 0.15, "MO": 0.1, "MY": 0.08}, "ja": {"JP": 1.0}, "ko": {"KR": 1.0, "KP": 0.05},
    "th": {"TH": 1.0}, "lo": {"LA": 1.0}, "km": {"KH": 1.0}, "my": {"MM": 1.0}, "vi": {"VN": 1.0},
    "ka": {"GE": 1.0}, "hy": {"AM": 1.0}, "el": {"GR": 0.85, "CY": 0.3}, "bo": {"CN": 0.6, "IN": 0.3, "NP": 0.2},
    "am": {"ET": 0.9, "ER": 0.3}, "tr": {"TR": 0.9, "CY": 0.1}, "id": {"ID": 0.75, "MY": 0.45, "BN": 0.1},
    "de": {"DE": 0.75, "AT": 0.35, "CH": 0.3, "LI": 0.05, "LU": 0.05}, "fr": {"FR": 0.6, "BE": 0.2, "CH": 0.15, "CA": 0.15,
           "LU": 0.05, "MA": 0.05, "SN": 0.05, "CI": 0.05, "TN": 0.05, "DZ": 0.05},
    "es": {"ES": 0.35, "MX": 0.3, "AR": 0.15, "CO": 0.15, "CL": 0.1, "PE": 0.1, "US": 0.08, "VE": 0.07, "EC": 0.05},
    "pt": {"BR": 0.6, "PT": 0.4, "AO": 0.05, "MZ": 0.05}, "it": {"IT": 0.9, "CH": 0.15, "SM": 0.05}, "nl": {"NL": 0.7, "BE": 0.4, "SR": 0.05},
    "sv": {"SE": 0.9, "FI": 0.1}, "da": {"DK": 1.0}, "no": {"NO": 1.0}, "fi": {"FI": 1.0}, "pl": {"PL": 1.0},
    "cs": {"CZ": 1.0}, "sk": {"SK": 1.0}, "hu": {"HU": 1.0}, "ro": {"RO": 0.85, "MD": 0.25}, "hr": {"HR": 0.6, "BA": 0.3, "RS": 0.2, "ME": 0.1},
    "lt": {"LT": 1.0}, "lv": {"LV": 1.0}, "et": {"EE": 1.0},
}

CURRENCY: list[tuple[str, dict[str, float]]] = [
    ("₹", {"IN": 1.0}), ("₽", {"RU": 1.0}), ("₴", {"UA": 1.0}), ("₺", {"TR": 1.0}), ("₪", {"IL": 1.0}), ("฿", {"TH": 1.0}),
    ("₫", {"VN": 1.0}), ("₩", {"KR": 1.0}), ("₱", {"PH": 1.0}), ("₦", {"NG": 1.0}), ("₸", {"KZ": 1.0}), ("₾", {"GE": 1.0}),
    ("₼", {"AZ": 1.0}), ("৳", {"BD": 1.0}), ("₭", {"LA": 1.0}), ("៛", {"KH": 1.0}), ("₮", {"MN": 1.0}),
    ("R$", {"BR": 1.0}), ("zł", {"PL": 1.0}), ("Kč", {"CZ": 1.0}), ("Ft", {"HU": 0.5}), ("lei", {"RO": 0.4, "MD": 0.2}),
    ("£", {"GB": 0.8, "GI": 0.05, "IM": 0.05, "JE": 0.05, "GG": 0.05, "EG": 0.05}),
    ("€", {"DE": 0.15, "FR": 0.15, "IT": 0.12, "ES": 0.12, "NL": 0.08, "BE": 0.06, "AT": 0.06, "PT": 0.05, "IE": 0.05,
           "GR": 0.05, "FI": 0.04, "SK": 0.03, "SI": 0.02, "LT": 0.02, "LV": 0.02, "EE": 0.02, "HR": 0.03, "CY": 0.01,
           "MT": 0.01, "LU": 0.01}),
    ("¥", {"JP": 0.6, "CN": 0.4}), ("円", {"JP": 1.0}), ("元", {"CN": 0.7, "TW": 0.2, "HK": 0.1}), ("₨", {"PK": 0.4, "LK": 0.3, "NP": 0.2, "IN": 0.1}),
    ("Rs.", {"IN": 0.5, "PK": 0.25, "LK": 0.15, "NP": 0.1}), ("AED", {"AE": 1.0}), ("SAR", {"SA": 1.0}), ("QAR", {"QA": 1.0}),
    ("CHF", {"CH": 0.9, "LI": 0.1}), ("SEK", {"SE": 1.0}), ("NOK", {"NO": 1.0}), ("DKK", {"DK": 1.0}), ("HK$", {"HK": 1.0}),
    ("S$", {"SG": 1.0}), ("A$", {"AU": 1.0}), ("C$", {"CA": 1.0}), ("NZ$", {"NZ": 1.0}), ("RM", {"MY": 0.6}),
]

ENGLISH_ROAD = {"US": 0.25, "GB": 0.2, "IN": 0.15, "CA": 0.08, "AU": 0.08, "IE": 0.04, "NZ": 0.04, "ZA": 0.04,
                "SG": 0.03, "PH": 0.03, "NG": 0.03, "KE": 0.02, "PK": 0.03, "MY": 0.02, "HK": 0.02}
STREET_WORDS: list[tuple[str, dict[str, float]]] = [
    (r"stra(ß|ss)e|str\.|gasse|platz|allee|chaussee|damm\b|ufer\b|brücke\b", {"DE": 0.7, "AT": 0.3, "CH": 0.25}),
    (r"\brue\b|\bboulevard\b|\bimpasse\b|\bchemin\b|\bplace\b", {"FR": 0.6, "BE": 0.2, "CH": 0.1, "CA": 0.1, "LU": 0.05}),
    (r"\bcalle\b|\bcarrera\b|\bavenida\b|\bplaza\b|\bpaseo\b", {"ES": 0.35, "MX": 0.25, "CO": 0.15, "AR": 0.1, "CL": 0.08, "PE": 0.07}),
    (r"\brua\b|\btravessa\b|\blargo\b", {"BR": 0.55, "PT": 0.45}),
    (r"\bvia\b|\bviale\b|\bpiazza\b|\bcorso\b|\bvicolo\b", {"IT": 0.85, "CH": 0.15}),
    (r"\bulica\b|\bul\.\s|\baleja\b", {"PL": 0.6, "HR": 0.15, "SI": 0.1, "CZ": 0.05}),
    (r"\butca\b|\bútja\b", {"HU": 1.0}), (r"gatan\b|vägen\b|\bväg\b|\btorget\b", {"SE": 1.0}),
    (r"\bgate\b|veien\b|\bvei\b", {"NO": 0.6}), (r"\bvej\b|gade\b", {"DK": 1.0}), (r"katu\b|\btie\b", {"FI": 0.8}),
    (r"straat\b|\blaan\b|gracht\b|\bplein\b|\bsteeg\b", {"NL": 0.7, "BE": 0.35}),
    (r"\bmarg\b|\bnagar\b|\bchowk\b|\bbazaar?\b|\bgali\b|\bvihar\b|\bganj\b|\bpuram\b|\bsadak\b|\benclave\b", {"IN": 1.0, "NP": 0.15, "PK": 0.1}),
    (r"\bjalan\b|\bjl\.|\bgang\b", {"ID": 0.65, "MY": 0.4}), (r"\bsoi\b|\bthanon\b", {"TH": 1.0}),
    (r"\bđường\b|\bphố\b|\bngõ\b", {"VN": 1.0}), (r"sokak|sokağı|caddesi|\bcad\.|bulvarı|mahallesi", {"TR": 1.0}),
    (r"улица|\bул\.|проспект|переулок|\bпер\.|площадь|шоссе|бульвар", {"RU": 0.7, "BY": 0.15, "KZ": 0.1, "UA": 0.05}),
    (r"вулиця|\bвул\.|провулок|майдан", {"UA": 1.0}), (r"οδός|λεωφόρος|πλατεία", {"GR": 0.85, "CY": 0.3}),
    (r"רחוב|שדרות|שד'", {"IL": 1.0}), (r"شارع", {"EG": 0.2, "SA": 0.2, "AE": 0.15, "JO": 0.1, "IQ": 0.1, "LB": 0.08, "SY": 0.08}),
    (r"خیابان|کوچه|بلوار", {"IR": 1.0}), (r"通り|丁目|番地", {"JP": 1.0}), (r"대로|[가-힣]+로\b|[가-힣]+길\b", {"KR": 1.0}),
    (r"[一-鿿]+(路|街|大道)", {"CN": 0.6, "TW": 0.3, "HK": 0.15}),
    (r"\b(road|rd|street|st|avenue|ave|lane|ln|drive|dr|boulevard|blvd|highway|hwy|crescent|close|terrace)\b\.?", ENGLISH_ROAD),
]
STREET_ANY = re.compile("|".join(f"(?:{p})" for p, _ in STREET_WORDS), re.I)

# letters used by (nearly) one language: strong even in a two-word sign
LETTERS: list[tuple[str, dict[str, float], str]] = [
    ("ß", {"DE": 0.75, "AT": 0.25}, "German ß"), ("ł", {"PL": 1.0}, "Polish ł"), ("őű", {"HU": 1.0}, "Hungarian ő/ű"),
    ("șț", {"RO": 0.85, "MD": 0.15}, "Romanian ș/ț"), ("ğı", {"TR": 0.95, "AZ": 0.05}, "Turkish ğ/ı"),
    ("ěřů", {"CZ": 1.0}, "Czech ě/ř/ů"), ("ľĺŕ", {"SK": 1.0}, "Slovak ľ/ĺ/ŕ"), ("ėųį", {"LT": 1.0}, "Lithuanian ė/ų/į"),
    ("ģķļņ", {"LV": 1.0}, "Latvian ģ/ķ/ļ/ņ"), ("ãõ", {"BR": 0.55, "PT": 0.4, "EE": 0.05}, "Portuguese ã/õ"),
    ("ñ", {"ES": 0.35, "MX": 0.3, "AR": 0.12, "CO": 0.12, "CL": 0.06, "PE": 0.05}, "Spanish ñ"), ("øæ", {"NO": 0.5, "DK": 0.5}, "Danish/Norwegian ø/æ"),
    ("ơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ", {"VN": 1.0}, "Vietnamese tone marks"),
    ("їєґ", {"UA": 1.0}, "Ukrainian ї/є/ґ"), ("ў", {"BY": 1.0}, "Belarusian ў"), ("ђћџ", {"RS": 0.75, "BA": 0.15, "ME": 0.1}, "Serbian ђ/ћ/џ"),
    ("ѓќѕ", {"MK": 1.0}, "Macedonian ѓ/ќ/ѕ"), ("әғқңөұһ", {"KZ": 1.0}, "Kazakh letters"),
]

# words common on signs that are useless as gazetteer queries
STOP = set("""open closed sale exit entrance entry push pull stop welcome parking no smoking toilet toilets wc
restroom private keep out danger caution warning police taxi bus hotel restaurant cafe coffee bar shop store
market pharmacy bank atm free new hot cold menu today special offer only one way speed limit slow school
the and for with from this that you your our all are not was www com http https tel phone call mob email
road street station metro open24 hours mon tue wed thu fri sat sun am pm km mph kmh service centre center
""".split())

# ---------------------------------------------------------------- clue model


@dataclass
class Clue:
    kind: str
    value: str
    countries: dict[str, float]
    detail: str
    origin: str
    lat: float | None = None
    lon: float | None = None
    query: str | None = None          # a gazetteer query worth running
    weight: float = 1.0               # strength of the clue before country shares

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, {}, "")}


@dataclass
class ClueSet:
    clues: list[Clue] = field(default_factory=list)
    languages: list[dict[str, Any]] = field(default_factory=list)
    names: list[dict[str, Any]] = field(default_factory=list)   # gazetteer candidates, best first

    def to_dict(self) -> dict[str, Any]:
        return {"clues": [c.to_dict() for c in self.clues], "languages": self.languages, "names": self.names,
                "country_scores": country_scores(self.clues)}


# ---------------------------------------------------------------- extractors
PHONE = re.compile(r"(?<![\w+])(?:\+|00)\s?(\d[\d\s().\-/]{6,18}\d)")


def _phone_country(digits: str) -> tuple[str, list[str]] | None:
    for n in (3, 2, 1):
        cc = digits[:n]
        if cc in CALLING_CODES:
            if cc == "1" and digits[1:4] in NANP_AREA:
                return cc, [NANP_AREA[digits[1:4]]]
            if cc == "7" and digits[1:2] in ("6", "7"):
                return cc, ["KZ"]
            return cc, CALLING_CODES[cc]
    return None


def phones(text: str, origin: str) -> list[Clue]:
    out = []
    for m in PHONE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if not 8 <= len(digits) <= 15:
            continue
        hit = _phone_country(digits)
        if not hit:
            continue
        cc, cs = hit
        out.append(Clue("phone_prefix", f"+{cc}", {c: 1.0 / len(cs) for c in cs},
                        f"international dialling code +{cc} ({', '.join(COUNTRY_NAMES.get(c, c) for c in cs)}) in a printed number",
                        origin, weight=3.0))
    return out


DOMAIN = re.compile(r"(?<![@\w.-])((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+([a-z]{2,24}))(?![\w-])", re.I)
EMAIL = re.compile(r"[\w.+-]+@((?:[a-z0-9-]+\.)+([a-z]{2,24}))", re.I)
SECOND_LEVEL_CC = {"co", "com", "org", "net", "gov", "ac", "edu", "or", "ne", "go", "gob", "nic", "res", "mil"}


def domains(text: str, origin: str) -> list[Clue]:
    out = []
    seen = set()
    hosts = [(m.group(1).lower(), m.group(2).lower()) for m in EMAIL.finditer(text)]
    hosts += [(m.group(1).lower(), m.group(2).lower()) for m in DOMAIN.finditer(text)]
    for host, tld in hosts:
        if host in seen or host.replace(".", "").isdigit():
            continue
        seen.add(host)
        if len(tld) != 2 or tld in GENERIC_CCTLDS:
            if len(tld) > 2:
                out.append(Clue("domain", host, {}, f"web domain {host} (generic TLD: no country)", origin, weight=0.0,
                                query=None))
            continue
        if any(host == b or host.endswith("." + b) for b in BRAND_DOMAINS):
            continue
        cc = TLD_COUNTRY_FIX.get(tld, tld.upper())
        if not cc or cc not in COUNTRY_NAMES:
            continue
        out.append(Clue("cctld", f".{tld}", {cc: 1.0}, f"country-code domain {host} ({COUNTRY_NAMES[cc]})", origin, weight=1.2))
    return out


DEC = re.compile(r"(?<![\d.])(-?\d{1,2}\.\d{3,8})\s*°?\s*([NS])?\s*[,;/ ]\s*(-?\d{1,3}\.\d{3,8})\s*°?\s*([EW])?(?![\d.])", re.I)
DMS = re.compile(r"(\d{1,3})\s*[°º]\s*(\d{1,2})\s*['′]\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*(?:\"|″|''))?\s*([NS])[\s,;]+"
                 r"(\d{1,3})\s*[°º]\s*(\d{1,2})\s*['′]\s*(?:(\d{1,2}(?:[.,]\d+)?)\s*(?:\"|″|''))?\s*([EW])", re.I)
OLC_ALPHABET = "23456789CFGHJMPQRVWX"
PLUS = re.compile(r"\b([23456789CFGHJMPQRVWX]{8}\+[23456789CFGHJMPQRVWX]{2,3})\b")


def decode_plus_code(code: str) -> tuple[float, float, float] | None:
    """Full Open Location Code -> (lat, lon, approx radius m). Short codes need a locality and return None."""
    c = code.upper().replace("+", "")
    if len(c) < 10 or any(ch not in OLC_ALPHABET for ch in c):
        return None
    lat, lon = -90.0, -180.0
    res = 20.0
    for i in range(0, 10, 2):
        lat += OLC_ALPHABET.index(c[i]) * res
        lon += OLC_ALPHABET.index(c[i + 1]) * res
        if i < 8:
            res /= 20
    lat_size = lon_size = res
    if len(c) > 10:  # grid refinement digit: 4 x 5 cells
        d = OLC_ALPHABET.index(c[10])
        lat_size, lon_size = res / 5, res / 4
        lat += (d // 4) * lat_size
        lon += (d % 4) * lon_size
    clat, clon = lat + lat_size / 2, lon + lon_size / 2
    if not (-90 <= clat <= 90 and -180 <= clon <= 180):
        return None
    return round(clat, 6), round(clon, 6), round(lat_size * 111_000 / 2, 1)


def coordinates(text: str, origin: str) -> list[Clue]:
    out = []
    for m in DMS.finditer(text):
        def dd(d: str, mi: str, s: str | None, hemi: str) -> float:
            v = float(d) + float(mi) / 60 + float((s or "0").replace(",", ".")) / 3600
            return -v if hemi.upper() in "SW" else v
        la, lo = dd(m[1], m[2], m[3], m[4]), dd(m[5], m[6], m[7], m[8])
        if abs(la) <= 90 and abs(lo) <= 180:
            out.append(Clue("coordinates", m.group(0)[:60], {}, "coordinates written in the text (DMS)", origin,
                            round(la, 6), round(lo, 6), weight=4.0))
    for m in DEC.finditer(text):
        la, lo = float(m[1]), float(m[3])
        if m[2] and m[2].upper() == "S":
            la = -abs(la)
        if m[4] and m[4].upper() == "W":
            lo = -abs(lo)
        if abs(la) <= 90 and abs(lo) <= 180 and not (abs(la) < 1 and abs(lo) < 1):
            out.append(Clue("coordinates", m.group(0)[:60], {}, "decimal coordinates written in the text", origin,
                            round(la, 6), round(lo, 6), weight=4.0))
    for m in PLUS.finditer(text):
        d = decode_plus_code(m[1])
        if d:
            out.append(Clue("plus_code", m[1], {}, f"Open Location Code (plus code), cell ~{d[2]:.0f} m", origin, d[0], d[1], weight=4.0))
    return out


US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK "
                "OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())
POSTCODES: list[tuple[str, re.Pattern[str], dict[str, float], float]] = [
    ("UK postcode", re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?\s?\d[ABD-HJLNP-UW-Z]{2})\b"), {"GB": 1.0}, 2.5),
    ("Dutch postcode", re.compile(r"\b([1-9]\d{3}\s?(?!SA|SD|SS)[A-Z]{2})\b"), {"NL": 1.0}, 1.5),
    ("Canadian postcode", re.compile(r"\b([ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z]\s?\d[ABCEGHJ-NPRSTV-Z]\d)\b"), {"CA": 1.0}, 2.5),
    ("US state + ZIP", re.compile(r"\b((?:" + "|".join(sorted(US_STATES)) + r")\s+\d{5}(?:-\d{4})?)\b"), {"US": 1.0}, 2.5),
    ("Japanese postcode", re.compile(r"(〒\s?\d{3}-\d{4})"), {"JP": 1.0}, 3.0),
    ("Brazilian CEP", re.compile(r"\b(\d{5}-\d{3})\b"), {"BR": 1.0}, 1.5),
    ("Polish postcode", re.compile(r"\b(\d{2}-\d{3})\s+[A-ZŁŚŻŹ][a-ząćęłńóśźż]+"), {"PL": 1.0}, 1.5),
    ("Portuguese postcode", re.compile(r"\b(\d{4}-\d{3})\b"), {"PT": 1.0}, 1.5),
    ("Indian PIN", re.compile(r"(?:PIN|Pin|pin)\s*(?:code|Code)?\s*[:\-]?\s*([1-9]\d{2}\s?\d{3})\b|\b[A-Z][a-z]+[\s,\-]+([1-9]\d{2}\s?\d{3})\b"),
     {"IN": 0.7, "RU": 0.15, "KZ": 0.05, "BY": 0.05, "SG": 0.05}, 1.2),
]


def postcodes(text: str, origin: str) -> list[Clue]:
    out = []
    for label, pat, cs, w in POSTCODES:
        for m in pat.finditer(text):
            code = next((g for g in m.groups() if g), m.group(0))
            out.append(Clue("postcode", code.strip(), dict(cs), f"{label} format", origin, query=code.strip(), weight=w))
    return out


def currency(text: str, origin: str) -> list[Clue]:
    out = []
    for sym, cs in CURRENCY:
        pat = re.escape(sym) if not sym.isalpha() else rf"(?<![A-Za-z]){re.escape(sym)}(?![A-Za-z])"
        if re.search(pat, text):
            out.append(Clue("currency", sym, dict(cs), f"currency sign {sym}", origin, weight=1.5))
    if re.search(r"\bmph\b", text, re.I):
        out.append(Clue("units", "mph", {"US": 0.6, "GB": 0.35, "LR": 0.03, "MM": 0.02}, "speeds in mph", origin, weight=1.0))
    return out


def letters(text: str, origin: str) -> list[Clue]:
    low = text.lower()   # not casefold(): it turns ß into "ss"
    return [Clue("letters", label, dict(cs), f"distinctive letters: {label}", origin, weight=1.5)
            for chars, cs, label in LETTERS if any(ch in low for ch in chars)]


def streets(text: str, origin: str) -> list[Clue]:
    out = []
    for pat, cs in STREET_WORDS:
        m = re.search(pat, text, re.I)
        if m:
            out.append(Clue("street_word", m.group(0).strip(), dict(cs), f"street-type word '{m.group(0).strip()}'", origin,
                            weight=0.6 if cs is ENGLISH_ROAD else 1.2))
    return out


def _is_letter(ch: str) -> bool:
    return ch.isalpha() or unicodedata.category(ch).startswith("M")


def _words(line: str) -> list[str]:
    toks = re.split(r"[\s,;:!?()\[\]{}|/\\\"“”«»]+", line)
    return [t.strip(".-'’") for t in toks if sum(_is_letter(ch) for ch in t) >= 2]


def _name_score(line: str, conf: float) -> float:
    words = _words(line)
    if not words:
        return 0.0
    useful = [w for w in words if w.casefold().strip(".") not in STOP and sum(_is_letter(ch) for ch in w) >= 3]
    if not useful:
        return 0.0
    s = min(len("".join(useful)), 30) / 10 + conf / 100
    if STREET_ANY.search(line):
        s += 1.5
    if any(w[:1].isupper() for w in useful) or not line.isascii():
        s += 0.5
    if re.search(r"\d", line) and STREET_ANY.search(line):
        s += 0.3  # "Wilhelmstraße 42"
    if re.search(r"https?://|www\.|@|\+\d", line):
        s -= 2.0
    return round(s, 3)


PROPER = re.compile(r"(?<![\w#@])([A-ZÀ-ÖØ-ÞĀ-Ž][\w'’-]+(?:\s+(?:(?:de|del|la|le|les|von|van|der|den|di|da|du|of|on|am|im|upon|sur|al|el)\s+)?[A-ZÀ-ÖØ-ÞĀ-Ž][\w'’-]+){0,3})")


def prose_names(text: str) -> list[str]:
    """Capitalised phrases and hashtags from captions/page text (sentence-initial single words are skipped)."""
    out = []
    for m in PROPER.finditer(text):
        phrase = m.group(1)
        before = text[:m.start()].rstrip()
        sentence_start = not before or before[-1] in ".!?\n"
        if sentence_start and " " not in phrase:
            continue
        if phrase.casefold() in STOP or phrase in ("I", "I'm"):
            continue
        out.append(phrase)
    for tag in re.findall(r"#([^\W\d_][\w]{3,40})", text):
        out.append(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", tag))   # #NewYorkCity -> New York City
    return list(dict.fromkeys(out))[:15]


def name_candidates(lines: list[tuple[str, float, str]], limit: int = 10) -> list[dict[str, Any]]:
    """(text, conf, origin) lines -> gazetteer queries, best first. House numbers are removed
    (we search streets and places, never a specific address)."""
    seen: dict[str, dict[str, Any]] = {}
    for text, conf, origin in lines:
        t = re.sub(r"\s+", " ", text).strip(" -|:;,.")
        q = re.sub(r"(?<=\D)\s+\d{1,4}[a-zA-Z]?\b", "", t).strip()   # drop house numbers after a street name
        q = re.sub(r"(?:\+|00)\s?\d[\d\s().\-/]{6,18}\d", "", q).strip(" ,-")
        q = re.sub(r"\b(?:tel|ph|phone|mob|fax)\b\.?:?", "", q, flags=re.I).strip(" ,-")
        q = re.sub(r"[₹₽€£$¥₩₺₴₪฿₫₱₦]\s?[\d.,]*|\b\d[\d.,]*\b", " ", q)          # prices, bare numbers, postcodes
        q = re.sub(r"\b(?:shop|unit|flat|no|plot|house|h\.?no)\.?\b", " ", q, flags=re.I)
        q = re.sub(r"\s*,\s*(?=,|$)|^\s*,", "", re.sub(r"\s+", " ", q)).strip(" ,-")
        if len(q) < 4:
            continue
        sc = _name_score(q, conf)
        if sc <= 1.0:
            continue
        k = q.casefold()
        if k not in seen or seen[k]["score"] < sc:
            seen[k] = {"query": q[:80], "score": sc, "street": bool(STREET_ANY.search(q)), "origin": origin}
    return sorted(seen.values(), key=lambda d: -d["score"])[:limit]


def extract(texts: list[tuple[str, str]], ocr_lines: list[tuple[str, float, str]] | None = None) -> ClueSet:
    """``texts`` are (origin, text) pairs (captions, page text, OCR text...). ``ocr_lines`` adds
    per-line confidence for ranking gazetteer names."""
    cs = ClueSet()
    for origin, text in texts:
        if not text or not text.strip():
            continue
        for fn in (phones, domains, coordinates, postcodes, currency, streets, letters):
            cs.clues.extend(fn(text, origin))
        lang = detect_language(text)
        for lg in lang.get("languages", [])[:2]:
            code, score = lg["lang"], float(lg["score"])
            strong = score >= 0.6 or (score >= 0.4 and lang.get("confidence") != "low")
            if code in LANG_COUNTRIES and strong:
                cs.clues.append(Clue("language", code, dict(LANG_COUNTRIES[code]),
                                     f"text in {lg.get('name', code)} (score {score:.2f}; {', '.join(lg.get('evidence', [])[:2])})",
                                     origin, weight=round(2.0 * score, 2)))
        if lang.get("languages"):
            cs.languages.append({"origin": origin, **{k: lang[k] for k in ("scripts", "languages", "confidence") if k in lang}})
    lines = list(ocr_lines or [])
    covered = {o for _, _, o in lines}
    for origin, text in texts:
        if origin in covered:
            continue
        if origin.startswith("ocr"):   # OCR text without per-line confidence
            lines += [(ln, 75.0, origin) for ln in text.splitlines() if 3 <= len(ln.strip()) <= 80]
        else:                          # prose: proper nouns and hashtags, not whole sentences
            lines += [(n, 70.0, origin) for n in prose_names(text)]
    cs.names = name_candidates(lines)
    # one clue of a kind and value per origin is enough
    uniq: dict[tuple[str, str, str], Clue] = {}
    for c in cs.clues:
        uniq.setdefault((c.kind, c.value.casefold(), c.origin), c)
    cs.clues = list(uniq.values())
    return cs


def country_scores(clues: list[Clue], top: int = 8) -> list[dict[str, Any]]:
    """Additive evidence per country. ``share`` is relative among countries with any support,
    so it is a ranking aid, not a probability that the photo is in that country."""
    acc: dict[str, float] = defaultdict(float)
    why: dict[str, list[str]] = defaultdict(list)
    seen_kind: dict[tuple[str, str], int] = defaultdict(int)
    for c in clues:
        if not c.countries or c.weight <= 0:
            continue
        # repeated evidence of the same kind counts less each time (one sign often repeats a number)
        k = (c.kind, c.value.casefold())
        seen_kind[k] += 1
        damp = 1.0 / math.sqrt(seen_kind[k])
        total = sum(c.countries.values()) or 1.0
        for cc, share in c.countries.items():
            v = c.weight * damp * share / max(total, 1.0)
            acc[cc] += v
            if share / total >= 0.2:
                why[cc].append(c.detail[:90])
    if not acc:
        return []
    s = sum(acc.values())
    ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:top]
    return [{"country": cc, "name": COUNTRY_NAMES.get(cc, cc), "score": round(v, 3), "share": round(v / s, 3),
             "evidence": list(dict.fromkeys(why[cc]))[:4]} for cc, v in ranked]
