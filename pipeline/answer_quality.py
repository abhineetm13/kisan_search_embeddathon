"""Rule-based check whether a call-centre answer carries usable advice (no model).

An answer is NOT informative when, after removing phone numbers, masked numbers, URLs and greetings, fewer than
25 letters remain (e.g. "[mobile number removed]", "contact KVK 9876...", "ok sir"). Helpline numbers inside a longer
answer are kept: they are useful. Personal mobile numbers were already masked when cleaning (clean_kcc.py).
"""
import re

_STRIP = re.compile(r"\[mobile number removed\]|https?://\S+|www\.\S+|\+?\d[\d\s\-/()]{5,}\d|\b\d+\b", re.I)
_GREET = re.compile(r"\b(?:sir|madam|ji|thank(?:s| you)|ok(?:ay)?|hello|namaste|नमस्ते|धन्यवाद|जी)\b", re.I)
_LETTERS = re.compile(r"[^\W\d_]", re.U)


def informative(text: str, min_letters: int = 25) -> bool:
    t = _GREET.sub(" ", _STRIP.sub(" ", text or ""))
    return len(_LETTERS.findall(t)) >= min_letters
