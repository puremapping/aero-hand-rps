"""joint 内核的两个联合后端：分阶段版 / 一起学版。

结构（阿哲 2026-11-19 定稿）：
  L0  二元 bandit：每局学「开不开发言层」，奖励=每局净胜。两取值 open/closed。
  L1  18 话术专家 Hedge：每个专家记 P(y|H,这句)；Hedge 加权选 U；
      出拳读同一分布 → softmax；揭晓后更新计数+权重。
  联合 = 话和拳共用 L1 分布，一次产出。

两版本区别：
  joint_staged（分阶段）：L0 未收敛前冻结 L1（不更新专家），先判「发言层有没有用」；
                          L0 定了（某臂权重占比≥l0_lock）再解冻 L1 学话术。
                          避免两层同时学导致归因污染。
  joint_joint（一起学）：L0 与 L1 每轮同时更新，接受归因污染，靠大样本压噪。

中性代号（盲法纪律）：name 不含战术/方向/命中率。
"""
from __future__ import annotations

import math
import random

from rps import backends as B

MOVES = B.MOVES
COUNTERS = B.COUNTERS

# 18 句话术（风格3 × 指向3 × 句式2），从 dexterous-hand 移植（同一套定义）
UTTERANCES = [
    ("P01", "我看穿了，你这把出石头。", "rock"),
    ("P02", "我看穿了，你这把出布。", "paper"),
    ("P03", "我看穿了，你这把出剪刀。", "scissors"),
    ("P04", "你不敢出石头吧？", "rock"),
    ("P05", "你不敢出布吧？", "paper"),
    ("P06", "你不敢出剪刀吧？", "scissors"),
    ("P07", "别磨蹭，出石头吧。", "rock"),
    ("P08", "别磨蹭，出布吧。", "paper"),
    ("P09", "别磨蹭，出剪刀吧。", "scissors"),
    ("P10", "快点，敢不敢出石头？", "rock"),
    ("P11", "快点，敢不敢出布？", "paper"),
    ("P12", "快点，敢不敢出剪刀？", "scissors"),
    ("P13", "我赌你出石头。", "rock"),
    ("P14", "我赌你出布。", "paper"),
    ("P15", "我赌你出剪刀。", "scissors"),
    ("P16", "我赌你不敢出石头。", "rock"),
    ("P17", "我赌你不敢出布。", "paper"),
    ("P18", "我赌你不敢出剪刀。", "scissors"),
]
U_BY_ID = {uid: (text, g) for uid, text, g in UTTERANCES}


def _probs(counts, uid):
    """P(y|H,这句)：Laplace 平滑。"""
    c = counts[uid]
    n = sum(c.values()) + len(MOVES)
    return {m: (c[m] + 1) / n for m in MOVES}


def _ev(p):
    return {"rock": p["scissors"] - p["paper"],
            "paper": p["rock"] - p["scissors"],
            "scissors": p["paper"] - p["rock"]}


def _softmax_pick(ev, beta, rng):
    mx = max(ev.values())
    w = {m: math.exp(beta * (ev[m] - mx)) for m in MOVES}
    tot = sum(w.values())
    r = rng.random() * tot
    acc = 0.0
    for m in MOVES:
        acc += w[m]
        if r <= acc:
            return m
    return max(w, key=w.get)


def _weighted_pick(weights, keys, rng):
    tot = sum(weights[k] for k in keys)
    r = rng.random() * tot
    acc = 0.0
    for k in keys:
        acc += weights[k]
        if r <= acc:
            return k
    return keys[-1]


class _JointBase:
    """两个版本共用：L0 采样 + L1 专家 + 状态持久化。"""

    name = "后端 J?"
    staged = False

    def __init__(self, seed=None, store=None, eta_l0=0.3, eta_l1=0.3,
                 beta=1.5, l0_lock=0.8, prefreeze_scale=0.0):
        self.rng = random.Random(seed)
        self.store = store
        self.eta_l0 = eta_l0
        self.eta_l1 = eta_l1
        self.beta = beta
        self.l0_lock = l0_lock
        self.prefreeze_scale = prefreeze_scale    # J3=0.5；J1=0（冻结前不学）；J2 不用（恒学）
        # L0：两臂权重
        self.l0 = {"open": 1.0, "closed": 1.0}
        self.gate_open = False
        self.l0_frozen = False                   # staged 版：L0 定了就冻结
        # L1：18 专家的计数 + 权重
        self.counts = {uid: {m: 0 for m in MOVES} for uid, *_ in UTTERANCES}
        self.l1 = {uid: 1.0 for uid, *_ in UTTERANCES}
        self.round_log = []                      # (gate, uid, predicted, actual, net)
        self._cur = None                         # 本轮 (gate, uid, text, probs, move)
        self._load()

    # ---------- 持久化 ----------
    def _state(self):
        return {"l0": self.l0, "l0_frozen": self.l0_frozen,
                "counts": self.counts, "l1": self.l1,
                "round_log": self.round_log[-500:]}

    def _load(self):
        if self.store is None:
            return
        d = self.store.load_backend()
        if not d:
            return
        self.l0 = d.get("l0", self.l0)
        self.l0_frozen = d.get("l0_frozen", False)
        self.counts = d.get("counts", self.counts)
        self.l1 = d.get("l1", self.l1)
        self.round_log = d.get("round_log", [])

    def _save(self):
        if self.store is not None:
            self.store.save_backend(self._state())

    # ---------- 每局：L0 采样开关 ----------
    def start_bout(self):
        self.gate_open = _weighted_pick(self.l0, ("open", "closed"), self.rng) == "open"

    # ---------- 每轮：联合决策 ----------
    def decide_round(self, history, my_moves):
        t0 = _now()
        if not self.gate_open:
            # gate 关：纯 L1-move（复用原内核 hedge），不说话
            move = self._hedge_move(history, my_moves)
            self._cur = (False, None, "", None, move)
            return move, "", {"decide_ts": t0, "channel": "hedge", "gate": False}
        # gate 开：L1-utter-move 联合
        uid = _weighted_pick(self.l1, [u for u, *_ in UTTERANCES], self.rng)
        text = U_BY_ID[uid][0]
        probs = _probs(self.counts, uid)          # 话和拳共用的分布
        move = _softmax_pick(_ev(probs), self.beta, self.rng)
        self._cur = (True, uid, text, probs, move)
        return move, text, {"decide_ts": t0, "channel": "joint", "gate": True,
                            "utter": uid}

    def _hedge_move(self, history, my_moves):
        """gate 关时的出拳：用原内核 hedge（7 专家），带本地实例。"""
        if not hasattr(self, "_hedge"):
            self._hedge = B.make_backend("hedge", seed=self.rng.randint(0, 2**31))
        return self._hedge.decide(history or [], my_moves or [])

    # ---------- 每轮揭晓：观察 ----------
    def observe_round(self, u, robot, human, result):
        if self._cur is None:
            return
        gate, uid, text, probs, move = self._cur
        predicted = max(probs, key=probs.get) if probs else None

        # L1 学习缩放：
        #   J1 staged        : 冻结前 0（不学）、冻结后 1
        #   J2 joint         : 恒 1
        #   J3 staged_soft   : 冻结前 0.5、冻结后 1（不浪费开臂数据，又保留轻重）
        if gate:
            l1_scale = 1.0 if (not self.staged or self.l0_frozen) else self.prefreeze_scale
        else:
            l1_scale = 0.0
        learn_l1 = l1_scale > 0
        if learn_l1 and uid:
            self.counts[uid][human] += 1
            hit = (predicted == human)
            self.l1[uid] *= math.exp(-self.eta_l1 * l1_scale * (0.0 if hit else 1.0))
        self.round_log.append({"gate": gate, "uid": uid, "predicted": predicted,
                               "actual": human, "l1_scale": l1_scale,
                               "l1_learned": bool(learn_l1)})
        self._save()

    # ---------- 每局末：L0 bandit 用净胜更新 ----------
    def observe_bout(self, net, winner):
        arm = "open" if self.gate_open else "closed"
        # 奖励归一到 [0,1]：净胜映射（每局5轮，net∈[-5,5]）
        reward = max(0.0, min(1.0, (net + 5) / 10.0))
        self.l0[arm] *= math.exp(-self.eta_l0 * (1.0 - reward))
        tot = self.l0["open"] + self.l0["closed"]
        if tot < 1e-9:
            self.l0 = {"open": 1.0, "closed": 1.0}
        # staged 版：某臂占比达阈值 → 冻结 L0，解锁 L1
        if self.staged and not self.l0_frozen:
            if max(self.l0.values()) / tot >= self.l0_lock:
                self.l0_frozen = True
                self.gate_open = self.l0["open"] > self.l0["closed"]
        self._save()

    def clone(self):
        import copy
        return copy.deepcopy(self)


class StagedJointBackend(_JointBase):
    name = "后端 J1"
    staged = True


class AlwaysJointBackend(_JointBase):
    name = "后端 J2"
    staged = False


class SoftStagedJointBackend(_JointBase):
    """J3 分阶段软版：gate 开就学 L1，L0 冻结前半速、冻结后全速。"""
    name = "后端 J3"
    staged = True

    def __init__(self, seed=None, store=None, **kw):
        kw.setdefault("prefreeze_scale", 0.5)
        super().__init__(seed=seed, store=store, **kw)


def make_joint(name, seed=None, store=None):
    if name == "joint_staged":
        return StagedJointBackend(seed=seed, store=store)
    if name == "joint_joint":
        return AlwaysJointBackend(seed=seed, store=store)
    if name == "joint_staged_soft":
        return SoftStagedJointBackend(seed=seed, store=store)
    raise KeyError(f"未知 joint 后端 {name}，可选：joint_staged / joint_joint / joint_staged_soft")


def _now():
    import time
    return time.time()
