"""常用問題 → 一個 SQL（issue #3 完成條件：「常見問題能用一個查詢回答」）。

    python -m lumen.db query base_yes
    python -m lumen.db query image_history --param sha=<像素 SHA>
    python -m lumen.db list                      # 列出所有查詢

每個查詢在 docs/db.md 有說明，在 tests/test_db.py 有測試。
「是」一律用目前有效的標記（v_labels_current）；old 依各場當時的規則（labels.old_rule）。
"""

QUERIES: dict[str, tuple[str, str]] = {
    "base_yes": (
        "Base 生成的「是」有幾張（標記數與不重複圖數）",
        """SELECT COUNT(*) AS yes_labels, COUNT(DISTINCT image_sha) AS yes_images
           FROM v_labels WHERE label = 'yes' AND generator = 'FLUX 3 Klein Base'"""),
    "yes_by_generator": (
        "各生成器的標記數、「是」與 old",
        """SELECT IFNULL(generator, '(未知)') AS generator, COUNT(*) AS labels,
                  SUM(label = 'yes') AS yes, ROUND(1.0 * SUM(label = 'yes') / COUNT(*), 4) AS yes_rate,
                  SUM(old) AS old, ROUND(1.0 * SUM(old) / COUNT(*), 4) AS old_rate
           FROM v_labels GROUP BY 1 ORDER BY labels DESC"""),
    "session_summary": (
        "每一場：張數、是／不確定／不是、偵測不到臉、old（依當時規則）",
        """SELECT s.id AS session, s.date, s.status, s.old_rule, COUNT(l.id) AS n,
                  SUM(l.label = 'yes') AS yes, SUM(l.label = 'unsure') AS unsure, SUM(l.label = 'no') AS no,
                  SUM(l.face_detected = 0) AS no_face, SUM(l.old) AS old,
                  SUM(l.image_sha IS NULL) AS unmapped
           FROM sessions s LEFT JOIN v_labels_current l ON l.session_id = s.id
           WHERE s.kind = 'yes_no' GROUP BY s.id ORDER BY s.date, s.id"""),
    "yes_by_lora_checkpoint": (
        "各 LoRA／checkpoint 的「是」與 old 比例",
        """SELECT IFNULL(lora, '(無)') AS lora, IFNULL(checkpoint, '-') AS checkpoint, generator,
                  COUNT(*) AS labels, SUM(label = 'yes') AS yes, ROUND(1.0 * SUM(label = 'yes') / COUNT(*), 4) AS yes_rate,
                  SUM(old) AS old, ROUND(1.0 * SUM(old) / COUNT(*), 4) AS old_rate
           FROM v_labels GROUP BY 1, 2, 3 ORDER BY 1, 2"""),
    "image_history": (
        "某張圖（像素 SHA）在哪些場被標過、標了什麼",
        """SELECT session_id, session_date, blind_id, label, old, note
           FROM v_labels WHERE image_sha = :sha ORDER BY session_date"""),
    "image_files": (
        "某張圖的所有檔案位置（原圖、複本、裁切、衍生檔）",
        """SELECT path, role, link FROM image_files WHERE image_sha = :sha ORDER BY role, path"""),
    "yes_pool": (
        "所有標過「是」的不重複圖（正典候選的起點），附被標「是」的次數與是否曾被標 old",
        """SELECT image_sha, MIN(path) AS path, generator, COUNT(*) AS yes_labels, MAX(old) AS ever_old
           FROM v_labels WHERE label = 'yes' GROUP BY image_sha ORDER BY yes_labels DESC, image_sha"""),
    "dataset_images": (
        "某個資料集版本的圖與標註",
        """SELECT d.version, d.image_sha, d.path, d.caption, i.generator
           FROM datasets d JOIN images i ON i.sha = d.image_sha WHERE d.version = :version ORDER BY d.path"""),
    "dataset_sizes": (
        "各資料集版本的張數",
        """SELECT version, COUNT(*) AS images FROM datasets GROUP BY version ORDER BY version"""),
    "unmapped_labels": (
        "對不回原圖的標記（裁切）：場次與數量",
        """SELECT session_id, COUNT(*) AS n FROM labels WHERE image_sha IS NULL GROUP BY session_id ORDER BY session_id"""),
    "models_kept": (
        "被保留（選中）的 LoRA 與其資料集、commit",
        """SELECT path, dataset_version, step, git_commit, file_sha256 FROM models WHERE keep = 1 ORDER BY path"""),
    "pairwise_summary": (
        "每一場成對比較：題數、左／右／平手",
        """SELECT session_id, COUNT(*) AS n, SUM(choice = 'left') AS left_n, SUM(choice = 'right') AS right_n,
                  SUM(choice = 'tie') AS tie_n, SUM(is_repeat) AS repeats
           FROM v_pairs_current GROUP BY session_id ORDER BY session_id"""),
}


def run(con, name: str, **params):
    if name not in QUERIES:
        raise KeyError(f"沒有這個查詢：{name}（可用：{', '.join(QUERIES)}）")
    return [dict(r) for r in con.execute(QUERIES[name][1], params).fetchall()]
