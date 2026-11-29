"""内核选择配置（GUI 下拉写入，下次启动读取）。

不碰原内核文件。位置：项目根 kernel_choice.json（运行态，进 .gitignore）。
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CHOICE_FILE = os.path.join(ROOT, "kernel_choice.json")


def read_choice():
    try:
        with open(CHOICE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("kernel", "classic")
    except Exception:
        return "classic"


def write_choice(kernel):
    if kernel not in ("classic", "joint"):
        raise ValueError(f"未知内核 {kernel}")
    with open(CHOICE_FILE, "w", encoding="utf-8") as f:
        json.dump({"kernel": kernel}, f, ensure_ascii=False, indent=2)


def read_joint_strategy():
    try:
        with open(CHOICE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("joint_strategy", "joint_staged")
    except Exception:
        return "joint_staged"


def read_user_id():
    try:
        with open(CHOICE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("user_id", "anonymous")
    except Exception:
        return "anonymous"


def write_all(kernel, joint_strategy=None, user_id=None):
    d = {"kernel": kernel}
    if joint_strategy:
        d["joint_strategy"] = joint_strategy
    if user_id:
        d["user_id"] = user_id
    with open(CHOICE_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
