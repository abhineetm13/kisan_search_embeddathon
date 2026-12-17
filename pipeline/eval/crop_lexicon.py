"""Build a crop-name lexicon (no model): crop label -> names farmers and advisers use, in any script.

Two sources:
  1. Mined from the cleaned KCC data: words that occur mostly under one crop label (in questions and in answers).
     A word is kept for crop c if it appears in >= MIN_N questions and P(c | word) >= MIN_P.
  2. A small hand-written table of common Hindi / Roman / Marathi / Telugu crop names (CURATED below), as a safety net.

Output: crop_lexicon.json  {crop_label: [names...]}  used by search.py to detect the crop in a query.
Usage: python pipeline/eval/crop_lexicon.py INDEX_DIR OUT_JSON
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MIN_N, MIN_P, TOP = 25, 0.7, 25

# Hand-written: English key (matched against KCC crop labels) -> names. Sources: common usage; checked against KCC text.
CURATED = {
    "wheat": "wheat गेहूं गेहूँ गेंहू गेहु गेहूं gehu gehun gehoon gahu गहू గోధుమ",
    "paddy": "paddy rice धान चावल dhan dhaan chawal भात भाताच्या వరి",
    "cotton": "cotton कपास kapas कापूस कपाशी kapus పత్తి",
    "maize": "maize corn मक्का makka maka मका मक्की makki మొక్కజొన్న",
    "soybean": "soybean soyabean soyabin सोयाबीन सोयाबिन సోయాబీన్ సోయా",
    "mustard": "mustard सरसों सरसो sarson sarso sarsho राई मोहरी ఆవాలు",
    "bengal gram": "chickpea chana chane चना चने हरभरा हरबरा harbhara శనగ",
    "pigeon pea": "arhar tur toor tuar अरहर तुअर तूर तुर कंदी కంది",
    "groundnut": "groundnut peanut मूंगफली मूँगफली mungfali moongfali भुईमूग భూశనగ వేరుశనగ వేరుశెనగ",
    "sugarcane": "sugarcane गन्ना गन्ने ganna ganne ऊस చెరకు చెఱకు",
    "potato": "potato आलू aloo alu aalu बटाटा బంగాళాదుంప",
    "onion": "onion प्याज प्याज़ pyaj pyaz kanda कांदा కాంద ఉల్లి",
    "tomato": "tomato टमाटर tamatar tamatar टोमॅटो टोमॅटोवर టమాట టమాటా",
    "brinjal": "brinjal eggplant बैंगन baingan baigan वांगी वांगे వంకాయ",
    "chillies": "chilli chili मिर्च मिर्ची mirch mirchi मिरची మిరప మిరపకాయ",
    "bhindi": "okra bhindi भिंडी भेंडी bhendi బెండ బెండకాయ",
    "mango": "mango आम aam आंबा amba మామిడి",
    "banana": "banana केला केले kela केळी keli అరటి",
    "green gram": "moong mung मूंग मूँग मूग పెసర పెసలు",
    "black gram": "urad urd udad उड़द उड़द उर्द उडीद మినుము మినుములు",
    "bajra": "bajra bajara बाजरा बाजरी సజ్జ",
    "jowar": "sorghum jowar jwar ज्वार ज्वारी జొన్న",
    "cumin": "cumin jeera jira जीरा जीरे జీలకర్ర",
    "garlic": "garlic lahsun lehsun लहसुन लसूण వెల్లుల్లి",
    "cauliflower": "cauliflower फूलगोभी phoolgobhi gobhi फुलकोबी కాలీఫ్లవర్",
    "cabbage": "cabbage पत्तागोभी pattagobhi बंदकोबी कोबी క్యాబేజీ",
    "pea": "matar मटर वाटाणा బఠానీ",
    "coconut": "coconut नारियल nariyal नारळ కొబ్బరి",
    "turmeric": "turmeric हल्दी haldi हळद పసుపు",
    "bottle gourd": "lauki लौकी ghiya दुधी భోపాల సొరకాయ",
    "cucumber": "cucumber खीरा kheera khira काकडी దోసకాయ",
    "watermelon": "watermelon तरबूज tarbooj tarbuj कलिंगड పుచ్చకాయ",
    "pomegranate": "pomegranate अनार anar डाळिंब దానిమ్మ",
    "guava": "guava अमरूद amrud peru पेरू జామ",
    "papaya": "papaya पपीता papita पपई బొప్పాయి",
    "orange": "orange santra संतरा संत्रा నారింజ",
    "sesame": "sesame तिल til तीळ నువ్వులు",
    "barley": "barley जौ jau",
    "lentil": "lentil masoor मसूर",
    "mentha": "mentha मेंथा पुदीना pudina",
    "grapes": "grapes अंगूर angoor द्राक्ष ద్రాక్ష",
    "apple": "apple सेब seb",
}

SPLIT = re.compile(r"[\s,.;:!?()\[\]{}\"'/|\\\-–—•@%+*=<>#&_~`^$]+")
STOP = set("the and for with crop crops control management information about plant plants disease diseases pest pests insect "
           "attack spray dose variety varieties fertilizer seed seeds sowing time query farmer field yield growth leaf leaves "
           "fruit fruits root roots flower flowers water acre hectare litre liter per gram ml kg "
           # generic words that the mining would otherwise tie to one crop ("direct seeded rice", "false smut", "neck blast")
           "direct seeded false neck timely gandhi vegetable vegetables noble cane bean nut fodder grain early late".split())


def tokens(t):
    return {w for w in SPLIT.split(t.lower()) if len(w) >= 3 and not w.isdigit() and w not in STOP}


q = pd.read_parquet(D / "questions.parquet", columns=["text_clean", "crop", "top_aid", "n_calls"])
a = pd.read_parquet(D / "answers.parquet", columns=["aid", "text_clean"]).set_index("aid").text_clean
q["a_text"] = q.top_aid.map(a)
q = q[~q.crop.isin(["", "Others", "0"])]
labels = q.crop.value_counts()
labels = labels[labels >= 50].index.tolist()
q = q[q.crop.isin(labels)]
print("crop labels", len(labels), "questions", len(q), flush=True)

def stats(texts_by_crop):
    n_tok, n_tok_crop = Counter(), defaultdict(Counter)
    for crop, t in texts_by_crop:
        for w in tokens(t):
            n_tok[w] += 1
            n_tok_crop[crop][w] += 1
    return n_tok, n_tok_crop


nq, nqc = stats(zip(q.crop, q.text_clean))                      # question words only: used to detect the crop
na, nac = stats(zip(q.crop, q.a_text.fillna("").str[:300]))     # answer words: kept as related terms, not for detection

QUERY_MIN_N, QUERY_MIN_P = 50, 0.85
lex = {}
for crop in labels:
    label_names = {p.strip() for p in re.split(r"[()/,]", crop.lower()) if len(p.strip()) >= 3 and p.strip() not in STOP and p.strip() != "gram"}
    mined_q = sorted(((w, c) for w, c in nqc[crop].items() if c >= QUERY_MIN_N and c / nq[w] >= QUERY_MIN_P and len(w) >= 4),
                     key=lambda x: -x[1])[:TOP]
    mined_a = sorted(((w, c) for w, c in nac[crop].items() if c >= MIN_N and c / na[w] >= MIN_P),
                     key=lambda x: -x[1])[:TOP]
    lex[crop] = {"names": set(label_names) | {w for w, _ in mined_q}, "pinned": set(label_names), "related": {w for w, _ in mined_a}}

for key, names in CURATED.items():
    # exact match to the label's main name or one of its bracketed names, so "pea" does not hit "... Chick Pea ..."
    hits = [c for c in labels if key in {p.strip() for p in re.split(r"[()/,]", c.lower())}]
    for c in hits:
        lex[c]["names"] |= set(names.split())
        lex[c]["pinned"] |= set(names.split())
    if not hits:
        print("curated key with no KCC label:", key)

# a mined name claimed by several crops goes to the crop with most questions; label and hand-written names stay put
owner = {}
for crop, d in lex.items():
    for w in d["names"] - d["pinned"]:
        if w not in owner or nqc[crop][w] > owner[w][1]:
            owner[w] = (crop, nqc[crop][w])
pinned_any = set().union(*(d["pinned"] for d in lex.values()))
out = {}
for c, d in lex.items():
    names = sorted(w for w in d["names"] if w in d["pinned"] or (owner.get(w, (c,))[0] == c and w not in pinned_any))
    if names:
        out[c] = {"names": names, "related": sorted(d["related"] - set(names))}
json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
print("crops", len(out), "| detection names", sum(len(v["names"]) for v in out.values()))
for c in ["Wheat", "Paddy (Dhan)", "Cotton (Kapas)", "Mustard", "Bengal Gram (Gram/Chick Pea/Kabuli/Chana)", "Chillies", "Mentha", "Pea (Vegetable)"]:
    print(c, out.get(c, {}).get("names", [])[:45])
