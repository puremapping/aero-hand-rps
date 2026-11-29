"""joint 内核的用户隔离：每 user_id 一个状态目录，独立的后端权重 + 历史 + 锁文件。

与 rps.flow 的单一 rps_history.json 不同，这里按用户分文件：
  joint_state/<user>/<strategy>/backend.json    后端权重（L0 臂 + L1 专家）
  joint_state/<user>/<strategy>/history.json    该用户该策略的历史
  joint_state/<user>/<strategy>/rps_lock.json   该用户的锁文件（原子写）

不碰原内核任何文件；不碰 sim2real/ 安全文件。
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _safe(name: str) -> str:
    """用户名做目录名，挡掉路径穿越。"""
    return "".join(c for c in str(name) if c.isalnum() or c in "-_").strip() or "anonymous"


class UserStore:
    def __init__(self, root, user_id, strategy):
        self.dir = Path(root) / _safe(user_id) / _safe(strategy)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.backend_file = self.dir / "backend.json"
        self.history_file = self.dir / "history.json"
        self.lock_file = self.dir / "rps_lock.json"

    # ---------- 后端状态（L0/L1 权重） ----------
    def load_backend(self):
        try:
            return json.loads(self.backend_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def save_backend(self, data):
        tmp = self.backend_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.backend_file)

    # ---------- 历史 ----------
    def append_history(self, rec):
        hist = []
        try:
            hist = json.loads(self.history_file.read_text(encoding="utf-8"))
        except Exception:
            pass
        hist.append(rec)
        tmp = self.history_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.history_file)

    def load_history(self):
        try:
            return json.loads(self.history_file.read_text(encoding="utf-8"))
        except Exception:
            return []

    # ---------- 锁（原子写，写盘即锁） ----------
    def write_lock(self, payload):
        tmp = self.lock_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.lock_file)

    def read_lock(self):
        try:
            return json.loads(self.lock_file.read_text(encoding="utf-8"))
        except Exception:
            return None
