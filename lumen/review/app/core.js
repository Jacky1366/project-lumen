// 審核 App 前端共用邏輯（issue #4）：沿用加速頁（m1_blind_page.PAGE_FAST）的暫存補存規則。
// 純函式，瀏覽器與 Node（tests/test_review.py）共用。
(function (root) {
  "use strict";

  // 修改時間：mt（最後修改）優先，其次 at
  function stamp(v) { return (v && (v.mt || v.at)) || ""; }

  // 伺服器狀態＋這次建頁的瀏覽器暫存 → 合併。只收這一頁的題目；同一題兩邊都有時取修改時間較新的。
  // 回傳 {state, restored}：restored = 從暫存補上（伺服器沒有或較舊）的題數
  function mergeStates(server, local, itemIds) {
    const ids = new Set(itemIds);
    const state = {};
    for (const [id, v] of Object.entries(server || {})) if (ids.has(id)) state[id] = v;
    let restored = 0;
    for (const [id, v] of Object.entries(local || {})) {
      if (!ids.has(id) || !v) continue;
      if (!(id in state) || stamp(v) > stamp(state[id])) { state[id] = v; restored += 1; }
    }
    return {state, restored};
  }

  // 其他建頁的暫存（同一場次、不同建頁 ID）：只計數，不採用
  function countOtherBuilds(storage, prefix, ownKey) {
    let n = 0;
    for (const [k, v] of Object.entries(storage)) {
      if (k.startsWith(prefix) && k !== ownKey) { try { n += Object.keys(JSON.parse(v || "{}")).length; } catch (e) {} }
    }
    return n;
  }

  // 一題作答：記錄耗時（回頭修改時累加）與修改時間
  function answer(entry, patch, shownAt, nowMs, nowIso) {
    const e = Object.assign({}, entry || {}, patch);
    e.ms = Math.max(0, Math.round(nowMs - shownAt));
    e.ms_total = (entry && entry.ms_total || 0) + e.ms;
    if (!e.at) e.at = nowIso;
    e.mt = nowIso;
    return e;
  }

  function toggleReason(entry, key, order) {
    const set = new Set((entry && entry.reasons) || []);
    if (set.has(key)) set.delete(key); else set.add(key);
    return Object.assign({}, entry || {}, {reasons: order.filter(k => set.has(k))});
  }

  const api = {stamp, mergeStates, countOtherBuilds, answer, toggleReason};
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.LumenCore = api;
})(this);
