"""外部付費工具的三層預算上限（原 scripts/lumen/web_edit_api.py 的 over()，2026-11-22 搬入，判斷不變）。

送出前檢查：目前累計＋這一張的單價超過任一上限就不送：
1. 整個 web_edit_test 累計（所有 run 的帳本合計）
2. 此 run 全部工具合計
3. 此 run 單一工具（沒有設定則不檢查）
"""


def over_budget(t_cum, t_all, t_tool, unit, cumulative_cap, run_cap, tool_cap, tool):
    """回傳停止原因（字串）或 None。t_* 已含 dry-run 的模擬金額。"""
    if t_cum + unit > cumulative_cap:
        return f"web_edit_test 累計 ${t_cum:.4f}＋這張約 ${unit:.3f} > ${cumulative_cap}，停止"
    if t_all + unit > run_cap:
        return f"此 run 累計 ${t_all:.4f}＋這張約 ${unit:.3f} > ${run_cap}，停止"
    if tool_cap is not None and t_tool + unit > tool_cap:
        return f"{tool} 此 run 累計 ${t_tool:.4f}＋這張約 ${unit:.3f} > ${tool_cap}，停止"
    return None
