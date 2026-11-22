"""盲測備註旗標（原 scripts/lumen/common.py，2026-11-22 搬入，內容不變）。"""

# 盲測備註（大小寫不分）。Jacky 2026-10-31：之後所有盲測，備註中包含「old」即算 old（例如「old 紋路」、「a bit old」）；
# 之前已完成的判定（v0 整理、v01_front、v01_frontfix、v01_skinfix run001／run002）照原規則（完全等於 old／a bit old）保留，不重新計算
NOTE_LINE_WORDS = ("line", "wrinkle", "crease", "fold", "紋", "皺")   # 提到紋路的字（同 v01_frontfix.LINE_WORDS）
NOTE_SAME = {"same", "sane"}                                         # 同 v0_review.SAME（完全相等）


NOTE_SAME_TAG = "[same]"   # 加速盲測頁（m1_blind_page.fast_page）勾選 same 時寫入備註的標籤；2026-11-14 前的備註都不含「[」


OLD_EXACT = {"old", "a bit old"}   # 2026-10-31 以前的規則（scripts/v0_review.py OLD／note_set，git 5474d97 前）


def note_old_exact(note):
    """2026-10-31 前完成的盲測用的 old 規則：備註（去空白、小寫）完全等於 old／a bit old。"""
    return (note or "").strip().lower() in OLD_EXACT


def note_old(note, rule):
    """依場次當時的規則判斷 old：rule = exact（2026-10-31 前）或 contains（之後，note_flags）。"""
    if rule == "exact":
        return note_old_exact(note)
    if rule == "contains":
        return note_flags(note)["old"]
    raise ValueError(f"未知的 old 規則：{rule}")


def note_flags(note):
    n = (note or "").strip().lower()
    return {"old": "old" in n, "lines": any(w in n for w in NOTE_LINE_WORDS),
            "same": n in NOTE_SAME or NOTE_SAME_TAG in n}
