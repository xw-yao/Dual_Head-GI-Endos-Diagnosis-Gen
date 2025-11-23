# utils/corruption_detect.py
# use for ckpts corruption debug

import re, torch

PROBE_EXAMPLES = [
    {
        "text": "贲门黏膜轻度充血水肿，胃窦见散在糜烂，十二指肠球部未见明显异常。"
    },
    {
        "text": "食管黏膜光滑，胃体轻度水肿，胃角可见糜烂灶，幽门开放良好。"
    },
    {
        "text": "结肠黏膜未见明显异常，直肠见Ⅰ型痔。"
    },
]

def tiny_generate(model, tok, text, max_new=120):
    prompt = f"请根据以下“镜下所见”生成【诊断】和【建议】。\n\n镜下所见：{text}"
    inp = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=1.0,
        )
    raw = out[0]

    # ---- ensure it's a flat list[int] ----
    if hasattr(raw, "tolist"):
        ids = raw.tolist()
    else:
        # raw could be a list of ids or list of list
        ids = list(raw)

    # If nested (e.g., [[id,...]]), flatten the first level:
    if isinstance(ids[0], list):
        ids = ids[0]

    return tok.decode(ids, skip_special_tokens=True)

def looks_corrupted(s):
    # Too many repeated punctuation
    if re.search(r"[。；：,;:]{8,}", s):
        return True
    
    # Contains weird multi-language sequences
    if re.search(r"[а-яА-Я๐-๙]+", s):  # Cyrillic or Thai
        return True
    
    # Mostly non-Chinese characters
    chinese_ratio = sum(1 for c in s if '\u4e00' <= c <= '\u9fff') / max(1, len(s))
    if chinese_ratio < 0.2:  
        return True
    
    return False
