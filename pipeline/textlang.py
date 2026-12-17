"""Rule-based language label for display and ordering (no model): script, then Marathi-only vs Hindi-only function
words for Devanagari, and a few Hindi function words for Roman-script Hindi. Agreement with the caller's state on
KCC Devanagari answers: >99% (lang_census.py)."""
import re

MR = re.compile(r"(?:^|\s)(?:आहे|आहेत|करावी|करावे|करावा|घ्यावी|द्यावी|फवारणी|मध्ये|साठी|किंवा|प्रति\s?एकर|हेक्टरी|ची|चे|च्या|ला|व|नाही|पाण्यात|कसे|काय)(?=\s|$|[.,।?])")
HI = re.compile(r"(?:^|\s)(?:है|हैं|करें|करे|का|की|के|में|लिए|और|नहीं|प्रति\s?एकड़|छिड़काव|दें|पानी|कैसे|क्या)(?=\s|$|[.,।?])")
ROMAN_HI = re.compile(r"\b(?:ki|ke|ka|mein|me|hai|hain|kya|kaise|kese|kare|karen|karna|kab|kitna|liye|lie|nahi|nhi|aur|dawa|fasal|kheti|jankari|batao|upay|rog|keet|khad|beej|chahiye|raha|rahi|lagi|laga)\b", re.I)
NAMES = {"en": "English", "hi": "हिन्दी", "mr": "मराठी", "te": "తెలుగు", "hi_roman": "Hindi (Roman)", "other": "Other"}


def lang_of(text: str, state: str | None = None) -> str:
    t = text or ""
    tel = len(re.findall(r"[ఀ-౿]", t))
    dev = len(re.findall(r"[ऀ-ॿ]", t))
    lat = len(re.findall(r"[A-Za-z]", t))
    oth = len(re.findall(r"[ঀ-௿ಀ-෿]", t))
    top = max(tel, dev, lat, oth)
    if top == 0:
        return "other"
    if top == tel:
        return "te"
    if top == dev:
        m, h = len(MR.findall(t)), len(HI.findall(t))
        if m != h:
            return "mr" if m > h else "hi"
        return "mr" if state == "MAHARASHTRA" else "hi"
    if top == lat:
        return "hi_roman" if len(ROMAN_HI.findall(t)) >= 2 else "en"
    return "other"


def script_of(text: str) -> str:
    """Dominant script: latin / devanagari / telugu / other (character ranges only)."""
    t = text or ""
    n = dict(telugu=len(re.findall(r"[\u0C00-\u0C7F]", t)), devanagari=len(re.findall(r"[\u0900-\u097F]", t)),
             latin=len(re.findall(r"[A-Za-z]", t)))
    best = max(n, key=n.get)
    return best if n[best] else "other"
