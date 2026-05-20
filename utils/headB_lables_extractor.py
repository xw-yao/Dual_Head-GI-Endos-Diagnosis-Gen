# utils/headB_lables_extractor.py

import pandas as pd, json, re
from pathlib import Path

# Load full dataset
full_path = "/mnt/data/dataset_preprocessed.csv"
df = pd.read_csv(full_path)

NEG_WORDS = ["未见", "无", "阴性", "未发现", "未提示", "否认"]

SEGMENTS = {
    "EGD": ["食管", "贲门", "胃底", "胃体", "胃角", "胃窦", "幽门", "十二指肠球部", "十二指肠降部"],
    "Colonoscopy": ["回盲部", "盲肠", "升结肠", "肝曲", "横结肠", "脾曲", "降结肠", "乙状结肠", "直肠", "回肠末端", "阑尾窝"]
}
LESIONS = ["息肉", "溃疡", "糜烂", "隆起", "裂痕", "出血", "病变", "肿物", "狭窄", "憩室", "血管畸形", "疤痕"]
LESION_ALIASES = {
    "瘢痕": "疤痕",
    "血管扩张": "血管畸形",
    "出血点": "出血",
    "瘤样突起": "肿物"
}
ACTIONS = ["活检", "切除", "冷切", "热切", "圈套", "止血", "喷洒止血剂", "钛夹", "夹闭", "扩张", "异物取出", "EMR", "ESD", "注射"]
ORIENTATION = ["前壁", "后壁", "大弯", "小弯", "近端", "远端"]
VALID_EXPANSION_CONTEXT = ["扩张术", "球囊扩张", "进行扩张", "行扩张", "扩张治疗"]

def split_sentences(text):
    return re.split(r"[。；;\n]", "" if pd.isna(text) else str(text))

def is_negated(sentence, term, window=14):
    idx = sentence.find(term)
    if idx < 0:
        return False
    prefix = sentence[max(0, idx-window):idx]
    return any(w in prefix for w in NEG_WORDS)

def normalize_roman(text):
    return (str(text).replace("Ⅰ", "I").replace("Ⅱ", "II").replace("Ⅲ", "III")
            .replace("Ⅳ", "IV").replace("Ⅴ", "V").replace("Ⅵ", "VI"))

def bucket_from_unit(vals, unit):
    maxv = max(vals)
    if unit == "cm":
        if maxv < 0.5: return "<5mm"
        if maxv < 1.0: return "5-9mm"
        if maxv <= 2.0: return "1-2cm"
        return ">2cm"
    else:
        if maxv < 5: return "<5mm"
        if maxv < 10: return "5-9mm"
        if maxv <= 20: return "1-2cm"
        return ">2cm"

def detect_size_bucket(sentence):
    marker_match = re.search(r'(大小约?|直径最大|直径约?|长约|约)\s*([^，。,；;。]*)', sentence)
    search_texts = []
    if marker_match:
        search_texts.append(marker_match.group(2))
    search_texts.append(sentence)

    for text in search_texts:
        for unit in ["cm", "mm"]:
            matches = list(re.finditer(r'(\d+(?:\.\d+)?)\s*(?:[x×X＊*]\s*(\d+(?:\.\d+)?))?\s*' + unit, text, re.I))
            for m in matches:
                prefix = text[max(0, m.start()-8):m.start()]
                if any(x in prefix for x in ["距肛门", "距肛缘", "进镜", "循腔进镜", "到达"]):
                    continue
                vals = [float(m.group(1))]
                if m.group(2):
                    vals.append(float(m.group(2)))
                return bucket_from_unit(vals, unit)
    return None

def extract_actions(sentence):
    actions = set()

    if ("圈套器冷切除" in sentence) or ("冷圈套切除" in sentence):
        actions.update(["圈套", "冷切", "切除"])
    if ("圈套器热切除" in sentence) or ("热圈套切除" in sentence):
        actions.update(["圈套", "热切", "切除"])

    if "圈套" in sentence and not is_negated(sentence, "圈套"):
        actions.add("圈套")

    for act in ACTIONS:
        if act not in sentence:
            continue

        if act == "扩张":
            if any(ctx in sentence for ctx in VALID_EXPANSION_CONTEXT):
                actions.add(act)
            continue

        if not is_negated(sentence, act):
            actions.add(act)

    return actions

def parse_kudo_values(raw):
    raw = normalize_roman(raw).upper().replace(" ", "")
    vals = []

    for token, canon in [
        ("IIIL", "III L"),
        ("IIIS", "III S"),
        ("IV", "IV"),
        ("II", "II"),
        ("V", "V"),
        ("I", "I")
    ]:
        if token in raw:
            vals.append(canon)
            raw = raw.replace(token, "")

    return vals

def extract_colonoscopy_polyp_specific(text):
    t = normalize_roman(text)
    spec = {}

    paris = []
    for m in re.finditer(r'0[\-－]?\s*(Ip|IP|Is|IS|IIa|IIb|IIB|IIc|III)', t, re.I):
        val = {
            "ip":"0-Ip",
            "is":"0-Is",
            "iia":"0-IIa",
            "iib":"0-IIb",
            "iic":"0-IIc",
            "iii":"0-III"
        }.get(m.group(1).lower())

        if val:
            paris.append(val)

    if paris:
        spec["Paris"] = sorted(set(paris))

    nice = [
        m.group(1)
        for m in re.finditer(r'NICE分型为?(\d)\s*型?', t, re.I)
        if m.group(1) in ["1","2","3"]
    ]
    if nice:
        spec["NICE"] = sorted(set(nice))

    jnet = []
    for m in re.finditer(r'JNET分型为?([123](?:A|B)?)\s*型?', t, re.I):
        v = m.group(1).upper()
        if v in ["1","2A","2B","3"]:
            jnet.append(v)

    if jnet:
        spec["JNET"] = sorted(set(jnet))

    kudo = []

    for m in re.finditer(r'(?:工藤)?\s*pit pattern分型为?\s*([^，,；;。]+?)型', t, re.I):
        kudo.extend(parse_kudo_values(m.group(1)))

    for m in re.finditer(r'(?:工藤|Kudo)分型为?\s*([^，,；;。]+?)型', t, re.I):
        kudo.extend(parse_kudo_values(m.group(1)))

    if kudo:
        spec["pit_pattern"] = sorted(set(kudo))

    return spec

def extract_labels(text, exam_type):
    text = "" if pd.isna(text) else str(text)

    out = {
        "exam_type_id": exam_type
    }

    segs = sorted([
        s for s in SEGMENTS.get(exam_type, [])
        if s in text
    ])
    if segs:
        out["segments"] = segs

    oris = sorted([
        o for o in ORIENTATION
        if o in text
    ])
    if oris:
        out["orientation"] = oris

    lesions = []
    actions = set()

    for sent in split_sentences(text):
        sent = sent.strip()
        if not sent:
            continue

        actions.update(extract_actions(sent))

        norm = sent
        for alias, canon in LESION_ALIASES.items():
            norm = norm.replace(alias, canon)

        for lesion in LESIONS:
            if lesion in norm and not is_negated(norm, lesion):
                item = {
                    "type": [lesion]
                }

                bucket = detect_size_bucket(norm)
                if bucket:
                    item["size_bucket"] = bucket

                if item not in lesions:
                    lesions.append(item)

    if lesions:
        out["lesions"] = lesions

    if actions:
        out["actions"] = sorted(actions)

    if exam_type == "Colonoscopy":

        quality = {}

        patterns = {
            "bbps_right": r"右侧结肠（?(\d)）?分",
            "bbps_transverse": r"横结肠（?(\d)）?分",
            "bbps_left": r"左侧结肠（?(\d)）?分",
            "bbps_total": r"总分（?(\d+)）?分",
            "withdrawal_time_min": r"退镜时间[:：]?(\d+)分钟"
        }

        for k, p in patterns.items():
            m = re.search(p, text)
            if m:
                quality[k] = int(m.group(1))

        if quality:
            out["colonoscopy_quality"] = quality

        spec = extract_colonoscopy_polyp_specific(text)

        if spec:
            out["colonoscopy_polyp_specific"] = spec

    return out

# Detect columns
finding_col = next(c for c in df.columns if "镜下" in c)
exam_col = next(c for c in df.columns if "exam_type" in c)

# Generate full v2.2 labels
new_labels = []

for _, row in df.iterrows():
    labels = extract_labels(row[finding_col], row[exam_col])
    new_labels.append(json.dumps(labels, ensure_ascii=False))

# Insert after original headB_labels
if "headB_labels" in df.columns:
    idx = df.columns.get_loc("headB_labels")
    df.insert(idx + 1, "headB_labels_v2_2", new_labels)
else:
    df["headB_labels_v2_2"] = new_labels

# Save UTF-8 BOM version
out_path = "/mnt/data/dataset_preprocessed_with_headB_labels_v2_2_utf8bom.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")

print("Done.")
print(f"Rows processed: {len(df)}")
print(f"Saved to:\n{out_path}")
