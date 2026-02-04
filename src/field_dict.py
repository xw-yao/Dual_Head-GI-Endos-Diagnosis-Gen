# src/field_dict.py

# ---- Core FIELD_DICT ----
FIELD_DICT = {
    # ===== Global / Core =====
    "exam_type": {
        "canon": ["EGD", "Colonoscopy"],
        "map": {
            "BBPS": "Colonoscopy", "波士顿肠道准备评分": "Colonoscopy", "退镜观察": "Colonoscopy",
            "回盲部": "Colonoscopy", "盲肠": "Colonoscopy", "升结肠": "Colonoscopy",
            "横结肠": "Colonoscopy", "降结肠": "Colonoscopy", "乙状结肠": "Colonoscopy",
            "直肠": "Colonoscopy", "阑尾窝": "Colonoscopy", "回肠末端": "Colonoscopy",
            "食道": "EGD", "贲门": "EGD", "胃底": "EGD", "胃体": "EGD",
            "胃角": "EGD", "胃窦": "EGD", "幽门": "EGD", "十二指肠": "EGD", "齿状线": "EGD",
        }
    },

    # -------- Core vocab (shared) --------
    "segments": {
        "EGD": ["食管", "贲门", "胃底", "胃体", "胃角", "胃窦", "幽门", "十二指肠球部", "十二指肠降部"],
        "Colonoscopy": ["回盲部", "盲肠", "升结肠", "肝曲", "横结肠", "脾曲", "降结肠", "乙状结肠", "直肠", "回肠末端", "阑尾窝"]
    },

    "orientation": {
        "canon": ["前壁", "后壁", "大弯", "小弯", "近端", "远端"],
        "aliases": {"大弯侧": "大弯", "小弯侧": "小弯"}
    },

    "lesion_type": {
        "canon": ["息肉", "溃疡", "糜烂", "隆起", "裂痕", "出血", "病变", "肿物", "狭窄", "憩室", "血管畸形", "疤痕"],
        "aliases": {"瘤样突起": "肿物", "出血点": "出血", "血管扩张": "血管畸形", "瘢痕": "疤痕"}
    },

    "actions": {
        "canon": ["活检", "切除", "冷切", "热切", "圈套", "止血", "喷洒止血剂", "钛夹", "夹闭", "扩张", "异物取出", "EMR", "ESD", "注射"],
        "aliases": {
            "圈套器冷切除": "冷切", "圈套器热切除": "热切", "冷圈套切除": "冷切", "热圈套切除": "热切", "置入钛夹": "钛夹"
        }
    },

    "classifications": {
        "Paris": ["0-Ip", "0-Is", "0-IIa", "0-IIb", "0-IIc", "0-III", "None"],
        "NICE": ["1", "2", "3", "None"],
        "JNET": ["1", "2A", "2B", "3", "None"],
        "Kudo": ["I", "II", "III L", "III S", "IV", "V", "None"]
    },

    "size": {"units": ["mm", "cm"], "buckets": ["<5mm", "5-9mm", "1-2cm", ">2cm"], "map": {}},
    "count": {"canon": ["单发", "多发"]},

    # ===== Conditional Extensions =====
    "colonoscopy_quality": {
        "bbps_components": ["右侧结肠", "横结肠", "左侧结肠"],  # 0–3 each
        "bbps_total_range": [0, 9],
        "withdrawal_time_min": [0, 60]
    },
    "colonoscopy_polyp_specific": {
        "segment_aliases": {"肝曲": "横结肠", "脾曲": "横结肠"},
        "morphology": {
            "Paris": ["0-Ip", "0-Is", "0-IIa", "0-IIb", "0-IIc", "0-III", "None"],
            "pit_pattern": ["I", "II", "III L", "III S", "IV", "V", "None"]
        },
        "optical": {
            "NICE": ["1", "2", "3", "None"],
            "JNET": ["1", "2A", "2B", "3", "None"]
        }
    },

    "egd_specific": {
        "esophagitis_grade": ["A", "B", "C", "D", "None"],
        "z_line": ["规则", "不规则", "未描述"],
        "hiatal_hernia": ["有", "无", "未描述"],
        "gastric_gastritis": ["糜烂性", "萎缩性", "出血性", "胆汁反流性", "未描述"],
        "duodenal_ulcer_phase": ["A", "H", "S", "未描述"]
    },

    # ===== Slot typing (for Head-B) =====
    "slot_types": {
        "segment": "multi_label",
        "orientation": "categorical",
        "lesion_type": "multi_label",
        "size_bucket": "categorical",
        "count": "categorical",
        "actions": "multi_label",
        "bbps_right": "ordinal_0_3",
        "bbps_transverse": "ordinal_0_3",
        "bbps_left": "ordinal_0_3",
        "bbps_total": "range_0_9",
        "withdrawal_time_min": "float_min0",
        "esophagitis_grade": "categorical",
        "z_line": "categorical",
        "hiatal_hernia": "categorical",
        "gastric_gastritis": "categorical",
        "duodenal_ulcer_phase": "categorical",
    }
}

ALLOWED_EXAM_TYPES = ["EGD", "Colonoscopy"]

# ---- Tiny utilities (used by schema/parsing) ----
def canonicalize(value: str, vocab_key: str) -> str:
    """Apply alias maps if present (e.g., orientation/lesion_type/actions)."""
    entry = FIELD_DICT.get(vocab_key, {})
    aliases = entry.get("aliases", {})
    return aliases.get(value, value)

def classes_for_slot(slot_name: str, exam_type: str | None = None) -> list[str]:
    st = FIELD_DICT["slot_types"][slot_name]
    if slot_name == "segment":
        assert exam_type in ALLOWED_EXAM_TYPES
        return FIELD_DICT["segments"][exam_type]
    if slot_name == "orientation":
        return FIELD_DICT["orientation"]["canon"]
    if slot_name == "size_bucket":
        return FIELD_DICT["size"]["buckets"]
    if slot_name == "count":
        return FIELD_DICT["count"]["canon"]
    if slot_name in ("esophagitis_grade", "z_line", "hiatal_hernia", "gastric_gastritis", "duodenal_ulcer_phase"):
        return FIELD_DICT["egd_specific"][slot_name]
    # multi-label sets:
    if slot_name == "lesion_type":
        return FIELD_DICT["lesion_type"]["canon"]
    if slot_name == "actions":
        return FIELD_DICT["actions"]["canon"]
    if slot_name in ("bbps_right", "bbps_transverse", "bbps_left"):
        return ["0", "1", "2", "3"]
    if slot_name == "bbps_total":
        return [str(i) for i in range(10)]  # 0..9
    # ordinals/ranges/floats return empty; handled specially
    return []
