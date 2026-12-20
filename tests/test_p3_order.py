"""P3 回归：槽位表列表顺序与时间轴顺序不一致时，新词必须按时间轴落位。

判定「哪些句子改了」「字数是否相等」走 group_by_line（按 start,idx 排序），
写入阶段曾直接按 slots.json 的原始列表顺序 zip tokens，导致人工编辑过或
外部对齐模型返回乱序槽位时新词错位。validate_new_slots 只校验保留字段，
不校验 char 顺序，错配会一路静默带到成品。

运行：python -m pytest -q tests/test_p3_order.py
"""
from __future__ import annotations

from qupai.p3_lyrics import apply_new_lyrics
from tests.helpers import make_slots


def _named(slots, text):
    for s, ch in zip(slots, text):
        s["char"] = ch
    return slots


def test_new_lyrics_follow_timeline_order_when_slots_are_shuffled():
    slots = _named(make_slots(3, line=1), "原曲字")
    shuffled = [slots[2], slots[0], slots[1]]  # 列表序 != start 序
    res = apply_new_lyrics(shuffled, "1|新词呀")

    by_time = [s["char"] for s in sorted(res["slots_new"], key=lambda x: x["start"])]
    assert by_time == list("新词呀"), f"新词被错位写入：{by_time}"
    assert res["changed_lines"] == [1]
    # 时间/f0 等保留字段仍与同一位置的原槽位一一对应
    for old, new in zip(shuffled, res["slots_new"]):
        assert new["start"] == old["start"] and new["f0_hz"] == old["f0_hz"]


def test_explicit_pinyin_also_follows_timeline_order():
    slots = _named(make_slots(3, line=2), "原曲字")
    shuffled = [slots[1], slots[2], slots[0]]
    res = apply_new_lyrics(shuffled, "2|新(xin1)词呀")

    by_time = sorted(res["slots_new"], key=lambda x: x["start"])
    assert [s["char"] for s in by_time] == list("新词呀")
    assert by_time[0]["pinyin"] == "xin1", "显式拼音也应按时间轴落到对应字"
    for old, new in zip(shuffled, res["slots_new"]):
        assert new["start"] == old["start"]


def test_ordered_slots_keep_previous_behavior():
    slots = _named(make_slots(3, line=3), "原曲字")
    res = apply_new_lyrics(slots, "3|你好吗")
    assert [s["char"] for s in res["slots_new"]] == list("你好吗")
    assert res["changed_lines"] == [3]
