"""EVALUATION ONLY: decide whether a text names a crop, with the crop-name lexicon built by crop_lexicon.py.
The search itself does not use any word list; this judge is used to (a) label the crop of Vikaspedia FAQ evaluation
queries and (b) check whether reference passages mention the query's crop (lenient metric ref_crop@panel)."""
import json
import re

SPLIT = re.compile(r"[\s,.;:!?()\[\]{}\"'/|\\\-–—•@%+*=<>#&_~`^$]+")


class CropDetector:
    def __init__(self, lexicon_path):
        lex = json.load(open(lexicon_path, encoding="utf-8"))
        self.single, self.multi, self.names = {}, [], {}
        for crop, d in lex.items():
            self.names[crop] = d["names"]
            for n in d["names"]:
                if " " in n:
                    self.multi.append((n, crop))
                else:
                    self.single.setdefault(n, set()).add(crop)

    def detect(self, text: str) -> set:
        t = text.lower()
        found = set()
        for w in SPLIT.split(t):
            found |= self.single.get(w, set())
        padded = f" {re.sub(r'\s+', ' ', SPLIT.sub(' ', t))} "
        for n, crop in self.multi:
            if f" {n} " in padded:
                found.add(crop)
        return found
