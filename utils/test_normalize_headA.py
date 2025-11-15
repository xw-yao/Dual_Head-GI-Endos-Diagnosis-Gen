# utils/test_normalize_headA.py
import re
from src.evaluator_utils import (
    _normalize_headA_to_brackets,
    _keep_first_pair,
    _truncate_after_complete_pair,
)

def test_clean_pair():
    s = "诊断：慢性胃炎。建议：定期复查。"
    out = _normalize_headA_to_brackets(s)
    assert "【诊断】" in out and "【建议】" in out

def test_strip_meta_blocks():
    s = "诊断：胃炎。建议：休息。**注释**：医生说明"
    out = _normalize_headA_to_brackets(s)
    assert "注释" not in out

def test_keep_first_pair():
    s = "诊断A…建议A…诊断B…建议B…"
    out = _keep_first_pair(s)
    assert "诊断B" not in out

def test_truncate_after_complete_pair():
    s = "【诊断】胃炎【建议】休息然后Human: blah"
    out = _truncate_after_complete_pair(s)
    assert "Human:" not in out
