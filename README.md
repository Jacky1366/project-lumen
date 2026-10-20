# Project Lumen

以 Luna 的參考圖為起點，在本機自動產生資料集並訓練 Identity LoRA 的流水線。

## 資料夾結構

完整規格見 [CLAUDE.md](CLAUDE.md) 第 3 節。

```
C:\Lumen\
├─ app\            本 repo（流水線腳本、CLAUDE.md）
│  ├─ pipeline\    流水線階段程式
│  ├─ configs\     設定檔
│  └─ scripts\     工具腳本
├─ envs\           comfy / train / qc 三個 Python 環境（不進 Git）
└─ ComfyUI\        （不進 Git）

L:\LumenData\      模型、快取、角色資料與執行結果（不進 Git）
```

## 環境變數

複製 `.env.example` 為 `.env` 並填入實際值。`.env` 不進 Git。

## 目前進度

M0 完成，M1 尚未開始。
