"""joint 内核：L0/L1 分层心理战对局状态机（独立于原 scripts/rps 内核）。

与原 rps.flow.Game 接口一致：start_bout / play_round / bout_done / finish_bout
+ 字段 score / events / history / timing，因此 30_rps_game.py 只需在实例化处换类。

与内核的差异（本内核存在的理由）：
  1. 话和拳联合决策：后端可选暴露 utter()/observe_utter()，共用 L1 对手模型
  2. L0 二元 bandit：每局学「开不开发言层」，两种版本（分阶段 / 一起学）
  3. 用户隔离：每 user_id 独立后端状态 + 独立落盘

公平性与时序沿用原内核的物理保证：决策只看历史 → 写锁 → 话术 → 人出手 →
裁判 → 下发；四时间戳断言 decide<=lock<=human<=reveal。不碰串口、不碰 poses/
limits 安全文件；hand 仍走 agent 的 8 API（dry_run 默认）。
"""
from __future__ import annotations

import json
import os
import time

from rps import backends as B   # 复用原内核的 4 个规则后端做 gate 关时的 L1-move

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))     # 项目根
JOINT_DIR = os.path.join(ROOT, "joint_state")     # 用户隔离状态落盘目录

MOVES = B.MOVES
JUDGE = B.outcome
POSE_OF = {"rock": "rock", "scissors": "scissors", "paper": "open"}


def _now():
    return time.time()


class Timing:
    def __init__(self, think=3.0, taunt=2.0, human=5.0, reveal=4.0):
        self.think, self.taunt, self.human, self.reveal = think, taunt, human, reveal

    def as_dict(self):
        return {"think": self.think, "taunt": self.taunt,
                "human": self.human, "reveal": self.reveal}


def _result_name(r):
    return {1: "robot", 0: "draw", -1: "human"}[r]


class JointGame:
    """joint 内核的一局状态机。接口对齐 rps.flow.Game。"""

    def __init__(self, strategy="joint_staged", user_id="anonymous", hand=None,
                 dry_run=True, rounds_per_bout=5, timing=None, seed=None, verbose=True):
        self.strategy = strategy
        self.user_id = user_id
        self.hand = hand
        self.dry_run = dry_run
        self.rounds_per_bout = rounds_per_bout
        self.timing = timing or Timing()
        self.verbose = verbose
        self.history = []
        self.score = {"human": 0, "robot": 0, "draw": 0}
        self.round_no = 0
        self.bout = 1
        self.events = []
        self.before_move = None
        self.on_utter = None                   # 决策完立即回调（GUI 在人出拳前显示话术用）
        self._llm = None                       # joint 内核不接 LLM 决策（按项目定论）
        # 用户隔离的后端：从用户状态目录恢复，key=(user_id, strategy)
        from . import backends as JB
        from . import users as U
        self.store = U.UserStore(JOINT_DIR, user_id, strategy)
        self.backend = JB.make_joint(strategy, seed=seed, store=self.store)

    # ---------- 日志/事件 ----------
    def log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def emit(self, event):
        self.events.append(event)
        return event

    # ---------- 一局 ----------
    def start_bout(self):
        # L0 在每局开始按权重采样「这一局开不开口」，整局不变
        self.backend.start_bout()
        gate = self.backend.gate_open
        self.emit({"type": "l0_gate", "open": gate})
        self.log(f"[L0] 本局发言层 {'开' if gate else '关'}")
        return ""

    def bout_done(self):
        return len(self.history) % self.rounds_per_bout == 0 and bool(self.history)

    def finish_bout(self):
        rounds = self.history[-self.rounds_per_bout:]
        w = sum(1 for r in rounds if r["result"] == "robot")
        l = sum(1 for r in rounds if r["result"] == "human")
        d = sum(1 for r in rounds if r["result"] == "draw")
        winner = "robot" if w > l else "human" if l > w else "draw"
        net = w - l                              # L0/L1 bandit 的统一奖励：净胜
        self.backend.observe_bout(net, winner)   # 局末回传给 L0（和分阶段版的 L1 解冻）
        # 局末按最新权重为「下一局」重新采样 gate。
        # 必须在 finish_bout 内部做，不能只靠 CLI/GUI 的 start_bout——
        # 那条只在第一局调一次，会导致后续所有局共用第一次抽的开关（真 bug）。
        self.backend.start_bout()
        self.emit({"type": "l0_gate", "open": self.backend.gate_open, "bout": self.bout})
        ev = {"type": "bout", "bout": self.bout, "robot_wins": w,
              "human_wins": l, "draws": d, "winner": winner, "review": "", "net": net}
        self.emit(ev)
        self.bout += 1
        return ev

    # ---------- 一轮 ----------
    def play_round(self, get_human, wait=True):
        self.round_no += 1
        history = [r["human"] for r in self.history]
        my_moves = [r["robot"] for r in self.history]

        # ① 决策：gate 关 → L1-move 出拳；gate 开 → L1-utter-move 联合
        robot, u, dmeta = self.backend.decide_round(history, my_moves)
        self.emit({"type": "decided", "move": robot, **dmeta})
        self.emit({"type": "decider", "channel": dmeta.get("channel", "joint"),
                   "label": "联合" if self.backend.gate_open else "Hedge"})

        # ② 锁定（写盘即锁，物理公平）
        lock = {"round": self.round_no, "move": robot, "utter": u,
                "strategy": self.strategy, "locked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.store.write_lock(lock)
        lock_ts = _now()
        self.emit({"type": "locked", "move": robot, "utter": u, "lock_ts": lock_ts})

        # ③ 话术（gate 开时才有，锁定之后说——嘴上再狂也改不了写盘的出拳）
        if u:
            self.log(f"[机器人说] {u.replace(chr(10), ' / ')}")
        self.emit({"type": "taunt", "text": u})
        # joint 内核专属：决策完立即推给 GUI，在人出拳前就显示（原内核无此回调，行为不变）
        if callable(self.on_utter):
            try:
                self.on_utter(u, self.round_no)
            except Exception:
                pass

        # ④ 人出拳
        human = get_human()
        human_ts = _now()
        if human not in MOVES:
            self.emit({"type": "abort", "reason": f"人出拳非法: {human!r}"})
            return {"type": "abort", "reason": "no_human"}
        self.emit({"type": "human", "move": human, "human_ts": human_ts})

        # ⑤ 裁判 + 回传学习（话和拳一起观察）
        r = JUDGE(robot, human)
        name = _result_name(r)
        self.score[name] += 1
        self.backend.observe_round(u, robot, human, r)

        rec = {"type": "reveal", "channel": dmeta.get("channel", "joint"),
               "round": self.round_no, "human": human, "robot": robot,
               "utter": u, "result": name, "mode": "joint",
               "gate_open": self.backend.gate_open,
               "score": dict(self.score), "taunt": u, "targets": None,
               "decide_ts": dmeta["decide_ts"], "lock_ts": lock_ts,
               "human_ts": human_ts, "reveal_ts": _now()}
        self.history.append(rec)
        assert (rec["decide_ts"] <= lock_ts <= human_ts <= rec["reveal_ts"]), "时间戳顺序被破坏！"
        rec["order_ok"] = True
        self.store.append_history(rec)
        self.emit({"type": "reveal", "round": self.round_no, "robot": robot,
                   "human": human, "utter": u, "result": name,
                   "score": dict(self.score), "order_ok": True})
        self.log(f"[揭晓] 人={human} 机={robot} → {name}"
                 + (f"（说了：{u}）" if u else ""))

        # ⑥ 机械手下发（揭晓瞬间，沿用 agent 8 API；不改安全文件）
        if self.hand is not None:
            pose = POSE_OF.get(robot, robot)
            try:
                targets = self.hand.pose_info(pose)["targets"]
            except Exception as e:
                self.log(f"[姿势] 找不到 {pose}：{e}")
                targets = None
            try:
                if self.dry_run:
                    self.log(f"[DRY-RUN] 将要下发 7 个值（{pose}）：{targets}")
                else:
                    if callable(self.before_move):
                        try:
                            self.before_move(self.round_no, robot, human)
                        except Exception:
                            pass
                    self.hand.play(pose, strength=1.0, secs=0.6)
                    time.sleep(0.8)
                    self.hand.play("open", strength=1.0, secs=0.7)
            except Exception as e:
                self.log(f"[下发] 失败：{e}")
        return rec
