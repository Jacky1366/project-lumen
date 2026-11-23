-- lumen.db schema v1（issue #3；docs/architecture.md 第 4 節）
-- 規則：資料表只新增不覆寫（UPDATE／DELETE 由 trigger 擋下，見 lumen/db/__init__.py APPEND_ONLY）。
--       標記改了就加一筆 revision＋1 的新列（supersedes 指向舊列）；量測換工具版本就加新列。
-- 路徑一律相對於 data_root（L:\LumenData），用 / 分隔。
-- 圖片唯一 ID = 像素 SHA-256（sha256(f"{(寬, 高)}" + RGB 位元組)；同 pool_analysis.sha256_pixels）。

CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT NOT NULL,
    note        TEXT
);

-- 每張原圖一列（Jacky 2026-11-22：images 只放原圖）
CREATE TABLE IF NOT EXISTS images (
    sha          TEXT PRIMARY KEY,
    width        INTEGER,
    height       INTEGER,
    path         TEXT NOT NULL,        -- 代表路徑（優先取原圖位置）
    generator    TEXT,                 -- 例如 FLUX 3 Klein Distilled／Base、FLUX.2 klein 4B、Qwen-Image-Edit-2511
    lora         TEXT,
    checkpoint   TEXT,                 -- 例如 ck1750
    prompt       TEXT,
    seed         INTEGER,
    params       TEXT,                 -- JSON
    source_run   TEXT,                 -- 產生它的 run／實驗資料夾
    edited       INTEGER,              -- 1 經過編輯或後處理、0 沒有、NULL 不知道（不猜）
    provenance   TEXT,                 -- 來歷欄位取自哪個檔
    imported_at  TEXT NOT NULL
);

-- 一張圖的所有檔案位置（Jacky 2026-11-22 新增）：原圖、複本、盲測裁切、衍生檔
CREATE TABLE IF NOT EXISTS image_files (
    path         TEXT PRIMARY KEY,
    image_sha    TEXT REFERENCES images(sha),   -- NULL = 對不回原圖（對帳報告列出）
    role         TEXT NOT NULL CHECK (role IN ('original', 'copy', 'crop', 'derived')),
    size         INTEGER,
    link         TEXT,                 -- 怎麼對到原圖：pixels／blind_key:<session>／NULL
    imported_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_image_files_sha ON image_files(image_sha);

CREATE TABLE IF NOT EXISTS measurements (
    id           INTEGER PRIMARY KEY,
    image_sha    TEXT NOT NULL REFERENCES images(sha),
    metric       TEXT NOT NULL,        -- similarity、anchor_similarity、est_age、head_yaw、head_pitch、ear_mean…
    value        REAL,
    tool         TEXT NOT NULL,
    tool_version TEXT,
    reference    TEXT,                 -- ref1.png、anchor、canon:v1.0…（之後的正典版本）
    source       TEXT NOT NULL,        -- 數值來自哪個檔
    measured_at  TEXT,
    imported_at  TEXT NOT NULL,
    UNIQUE (image_sha, metric, tool, reference, source)
);
CREATE INDEX IF NOT EXISTS ix_measurements_sha ON measurements(image_sha, metric);

CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL CHECK (kind IN ('yes_no', 'pairwise')),
    question     TEXT,
    page_id      TEXT,
    date         TEXT,
    path         TEXT,
    old_rule     TEXT,                 -- exact（2026-10-31 前）／contains
    status       TEXT,                 -- labeled／no_labels_saved
    n_items      INTEGER,
    note         TEXT,
    imported_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS labels (
    id           INTEGER PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(id),
    blind_id     TEXT NOT NULL,
    revision     INTEGER NOT NULL DEFAULT 0,
    supersedes   INTEGER REFERENCES labels(id),
    image_sha    TEXT REFERENCES images(sha),   -- NULL = 裁切對不回原圖（對帳報告列出）
    image_ref    TEXT,                 -- blind_key 記錄的 image_id
    condition    TEXT,
    grp          TEXT,
    face_detected INTEGER,
    label        TEXT CHECK (label IN ('yes', 'no', 'unsure') OR label IS NULL),
    note         TEXT,
    old          INTEGER,              -- 依該場當時的 old_rule
    old_rule     TEXT,
    lines        INTEGER,
    same         INTEGER,
    too_young    INTEGER,
    reasons      TEXT,                 -- JSON（加速頁勾選的理由）
    seconds      REAL,
    is_anchor    INTEGER,
    is_repeat    INTEGER,
    labeled_at   TEXT,
    imported_at  TEXT NOT NULL,
    UNIQUE (session_id, blind_id, revision)
);
CREATE INDEX IF NOT EXISTS ix_labels_sha ON labels(image_sha);

CREATE TABLE IF NOT EXISTS pairs (
    id           INTEGER PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(id),
    n            INTEGER NOT NULL,     -- 頁面上的題號
    revision     INTEGER NOT NULL DEFAULT 0,
    supersedes   INTEGER REFERENCES pairs(id),
    left_sha     TEXT REFERENCES images(sha),
    right_sha    TEXT REFERENCES images(sha),
    left_ref     TEXT,                 -- 來源盲測場的 blind_id
    right_ref    TEXT,
    question     TEXT,                 -- old（哪張比較老）／like／retouch
    choice       TEXT,                 -- left／right／tie
    seconds      REAL,
    is_repeat    INTEGER,
    answered_at  TEXT,
    imported_at  TEXT NOT NULL,
    UNIQUE (session_id, n, revision)
);

CREATE TABLE IF NOT EXISTS edits (
    id           INTEGER PRIMARY KEY,
    source_sha   TEXT REFERENCES images(sha),
    edited_sha   TEXT REFERENCES images(sha),
    tool         TEXT,
    tool_version TEXT,
    instruction  TEXT,
    mask         TEXT,
    cost_usd     REAL,
    verification TEXT,
    status       TEXT,
    source       TEXT NOT NULL,
    created_at   TEXT,
    imported_at  TEXT NOT NULL,
    UNIQUE (source_sha, edited_sha, tool, source)
);

CREATE TABLE IF NOT EXISTS canon (
    id           INTEGER PRIMARY KEY,
    version      TEXT NOT NULL,
    image_sha    TEXT NOT NULL REFERENCES images(sha),
    angle        TEXT,
    expression   TEXT,
    approved_at  TEXT NOT NULL,
    imported_at  TEXT NOT NULL,
    UNIQUE (version, image_sha)
);

CREATE TABLE IF NOT EXISTS datasets (
    id           INTEGER PRIMARY KEY,
    version      TEXT NOT NULL,
    image_sha    TEXT NOT NULL REFERENCES images(sha),
    caption      TEXT,
    path         TEXT,
    imported_at  TEXT NOT NULL,
    UNIQUE (version, image_sha)
);

CREATE TABLE IF NOT EXISTS models (
    id              INTEGER PRIMARY KEY,
    path            TEXT NOT NULL UNIQUE,
    file_sha256     TEXT,
    dataset_version TEXT,
    run             TEXT,
    step            INTEGER,
    git_commit      TEXT,
    train_config    TEXT,
    keep            INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT,
    imported_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id           TEXT PRIMARY KEY,     -- 資料夾（相對 data_root）
    task         TEXT,
    stage        TEXT,
    started_at   TEXT,
    finished_at  TEXT,
    location     TEXT,                 -- local／cloud
    cost_usd     REAL,
    status       TEXT,                 -- legacy（升級前的 run）
    imported_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions (
    id           INTEGER PRIMARY KEY,
    number       TEXT NOT NULL UNIQUE,
    date         TEXT,
    title        TEXT,
    path         TEXT,
    imported_at  TEXT NOT NULL
);

-- 雜湊快取（作業用，可覆寫；不是素材庫資料）
CREATE TABLE IF NOT EXISTS file_hash_cache (
    path         TEXT PRIMARY KEY,
    size         INTEGER NOT NULL,
    mtime_ns     INTEGER NOT NULL,
    pixel_sha    TEXT,
    width        INTEGER,
    height       INTEGER,
    error        TEXT
);

-- 目前有效的標記（每場每個 blind_id 取最新 revision）
CREATE VIEW IF NOT EXISTS v_labels_current AS
SELECT l.* FROM labels l
WHERE l.revision = (SELECT MAX(r.revision) FROM labels r WHERE r.session_id = l.session_id AND r.blind_id = l.blind_id);

CREATE VIEW IF NOT EXISTS v_pairs_current AS
SELECT p.* FROM pairs p
WHERE p.revision = (SELECT MAX(r.revision) FROM pairs r WHERE r.session_id = p.session_id AND r.n = p.n);

-- 每張圖每個指標＋參考的最新量測
CREATE VIEW IF NOT EXISTS v_measurements_latest AS
SELECT m.* FROM measurements m
WHERE m.id = (SELECT MAX(x.id) FROM measurements x
              WHERE x.image_sha = m.image_sha AND x.metric = m.metric AND IFNULL(x.reference, '') = IFNULL(m.reference, ''));

-- 標記＋圖片來歷（常用查詢的基礎）
CREATE VIEW IF NOT EXISTS v_labels AS
SELECT l.session_id, l.blind_id, l.image_sha, l.label, l.old, l.old_rule, l.lines, l.too_young, l.note,
       l.condition, l.grp, s.date AS session_date,
       i.generator, i.lora, i.checkpoint, i.edited, i.source_run, i.path
FROM v_labels_current l
JOIN sessions s ON s.id = l.session_id
LEFT JOIN images i ON i.sha = l.image_sha;

-- ---------------------------------------------------------------- schema v2（issue #4 審核 App，Jacky 2026-11-22）

-- 每場的題目（題號、順序、錨點、重複題、裁切位置）。一段 = 一個 session（同一批用 sessions.batch 串起來）
CREATE TABLE IF NOT EXISTS session_items (
    session_id     TEXT NOT NULL REFERENCES sessions(id),
    item_id        TEXT NOT NULL,      -- 頁面上的亂數 ID（看不出條件）；也是 labels.blind_id
    position       INTEGER NOT NULL,   -- 1 起算；成對比較的 pairs.n
    image_sha      TEXT REFERENCES images(sha),
    left_sha       TEXT REFERENCES images(sha),
    right_sha      TEXT REFERENCES images(sha),
    crop           TEXT,               -- 單張的裁切檔（相對 data_root）
    left_crop      TEXT,
    right_crop     TEXT,
    is_anchor      INTEGER NOT NULL DEFAULT 0,
    anchor_expected TEXT,              -- 錨點：過去的標記（比對用）
    is_repeat      INTEGER NOT NULL DEFAULT 0,
    repeat_of      TEXT,               -- 重複題：原題的 item_id
    source_ref     TEXT,               -- 來源（例如重放時的原 blind_id）
    imported_at    TEXT NOT NULL,
    PRIMARY KEY (session_id, item_id),
    UNIQUE (session_id, position)
);

-- 頁面事件：建頁、開頁、暫存補存、拒收（取代 results.json 的 restore_log）
CREATE TABLE IF NOT EXISTS session_events (
    id           INTEGER PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(id),
    at           TEXT NOT NULL,
    kind         TEXT NOT NULL,        -- build／open／restore／reject
    detail       TEXT,                 -- JSON
    imported_at  TEXT NOT NULL
);
