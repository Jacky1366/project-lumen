"""ComfyUI API 共用工具：送出 prompt、等待結果、上傳／取回圖片、釋放顯存、VRAM 峰值紀錄。"""
import threading
import time
import uuid
from pathlib import Path

import psutil
import requests

from check_vram import query_vram


class StageTimeout(Exception):
    pass


class ComfyError(Exception):
    pass


def ram_used_mib():
    return round(psutil.virtual_memory().used / 2**20)


class VramSampler(threading.Thread):
    """背景輪詢，記錄整張 GPU 的已用顯存峰值（nvidia-smi）與系統 RAM 已用峰值（psutil）。"""

    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self.ram_peak = 0
        self._halt = threading.Event()

    def _sample(self):
        self.peak = max(self.peak, query_vram()["used"])
        self.ram_peak = max(self.ram_peak, ram_used_mib())

    def run(self):
        while not self._halt.is_set():
            self._sample()
            time.sleep(self.interval)

    def stop(self):
        self._halt.set()
        self.join()
        self._sample()
        return self.peak


class Comfy:
    def __init__(self, url, poll_interval=0.5):
        self.url = url.rstrip("/")
        self.poll = poll_interval
        self.client_id = str(uuid.uuid4())

    def alive(self):
        try:
            requests.get(f"{self.url}/system_stats", timeout=3)
            return True
        except requests.RequestException:
            return False

    def upload_image(self, path, name):
        """以唯讀方式讀取本機圖片，上傳到 ComfyUI 的 input 目錄（覆蓋同名檔）。"""
        with open(path, "rb") as fh:
            r = requests.post(f"{self.url}/upload/image",
                              files={"image": (name, fh, "image/png")},
                              data={"type": "input", "overwrite": "true"})
        r.raise_for_status()
        return r.json()["name"]

    def run(self, graph, timeout):
        """送出 graph 並等待完成；回傳 history entry。逾時會中斷並清空佇列。"""
        r = requests.post(f"{self.url}/prompt", json={"prompt": graph, "client_id": self.client_id})
        if r.status_code != 200:
            raise ComfyError(f"送出失敗 HTTP {r.status_code}: {r.text}")
        pid = r.json()["prompt_id"]
        t0 = time.perf_counter()
        while True:
            h = requests.get(f"{self.url}/history/{pid}").json()
            entry = h.get(pid)
            if entry and entry.get("status", {}).get("completed") is not None:
                if entry["status"].get("status_str") != "success" or not entry["status"]["completed"]:
                    raise ComfyError(f"執行失敗：{entry['status']}")
                entry["prompt_id"] = pid
                return entry
            if time.perf_counter() - t0 > timeout:
                self.interrupt()
                raise StageTimeout(f"超過 {timeout} 秒未完成，已中斷")
            time.sleep(self.poll)

    def interrupt(self):
        requests.post(f"{self.url}/interrupt")
        requests.post(f"{self.url}/queue", json={"clear": True})

    def free(self, settle=3):
        requests.post(f"{self.url}/free", json={"unload_models": True, "free_memory": True})
        time.sleep(settle)
        return query_vram()["used"]

    def fetch_image(self, info, dest):
        """透過 /view 取回輸出圖片並寫到 dest。"""
        r = requests.get(f"{self.url}/view", params={
            "filename": info["filename"], "subfolder": info.get("subfolder", ""), "type": info.get("type", "output")})
        r.raise_for_status()
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return dest


def exec_seconds(entry):
    """由 history 的狀態訊息計算 ComfyUI 端執行秒數（execution_start → execution_success）。"""
    ts = {m[0]: m[1].get("timestamp") for m in entry.get("status", {}).get("messages", [])}
    if ts.get("execution_start") and ts.get("execution_success"):
        return round((ts["execution_success"] - ts["execution_start"]) / 1000, 2)
    return None
