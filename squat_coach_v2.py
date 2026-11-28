#!/usr/bin/env python3
"""
Squat Coach — оценка техники приседаний по камере в реальном времени.

Установка:   pip install mediapipe opencv-python numpy pillow
Запуск:      python squat_coach.py                  (веб-камера 0)
             python squat_coach.py --source 1       (другая камера)
             python squat_coach.py --source 0 1     (ДВЕ камеры одновременно)
             python squat_coach.py --list-cameras   (найти номера камер)
             python squat_coach.py --source squat.mp4 --save-video out.mp4
             python squat_coach.py --source side.mp4 front.mp4   (два видеофайла)

Как поставить камеру
  * Вид СБОКУ (камера на уровне пояса, 2–3 м): глубина, наклон корпуса, пятки.
  * Вид СПЕРЕДИ: глубина, колени (заваливание внутрь), перекос таза.
  * Человек виден целиком, от головы до стоп, хорошее освещение, облегающая одежда.

Две камеры (--source 0 1): лучше всего одна СБОКУ, другая СПЕРЕДИ. Вид каждой камеры
определяется автоматически; сбоку оцениваются глубина, корпус и пятки, спереди — колени и таз.
Повтор считается один раз, замечания обеих камер объединяются в общую оценку.
Советы: подключайте камеры в разные USB-порты, при нехватке скорости берите --model-size lite
и --width 640 --height 480.

Клавиши:  q / Esc — выход,  r — сбросить счётчик,  m — зеркалить картинку.

ВАЖНО: программа оценивает технику по 2D-позе с одной камеры. Это подсказка,
а не врач и не тренер: округление спины и другие нюансы она не видит.
При боли в коленях/спине прекратите упражнение и обратитесь к специалисту.
"""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field, asdict, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- точки MediaPipe Pose
L_SH, R_SH = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28
L_HEEL, R_HEEL = 29, 30
L_TOE, R_TOE = 31, 32
SIDE_PTS = {"L": (L_SH, L_HIP, L_KNEE, L_ANK, L_HEEL, L_TOE),
            "R": (R_SH, R_HIP, R_KNEE, R_ANK, R_HEEL, R_TOE)}

Landmarks = Dict[int, Tuple[float, float, float]]      # индекс -> (x_px, y_px, visibility)


# =====================================================================
#                      НАСТРОЙКИ И ТЕКСТЫ
# =====================================================================
@dataclass
class Config:
    vis_min: float = 0.5          # минимальная уверенность в точке
    stand_depth: float = -0.70    # бёдра заметно выше колен -> стоим
    start_depth: float = -0.55    # прошли это значение вниз -> начался спуск
    min_rep_depth: float = -0.45  # меньше — это просто наклон, не приседание
    good_depth: float = -0.05     # бёдра примерно на уровне коленей (параллель)
    ok_depth: float = -0.25       # «почти параллель»
    rise_margin: float = 0.12     # на сколько надо подняться, чтобы считать подъём
    zone_depth: float = -0.45     # ниже этого считаем, что идёт приседание (для замечаний)
    lean_max: float = 60.0        # наклон корпуса от вертикали, градусы
    valgus_max: float = 0.15      # колено внутрь от линии бедро–стопа, в длинах голени
    tilt_max: float = 0.12        # перекос таза, в длинах голени
    heel_max: float = 0.12        # подъём пятки, в длинах голени
    max_descent_speed: float = 1.6  # ед. глубины/с на крутом участке спуска; быстрее — «слишком быстро»
    flag_time_s: float = 0.25     # сколько секунд ошибка должна длиться, чтобы попасть в итог
    hold_s: float = 0.6           # сколько держать подсказку на экране
    front_on: float = 0.35        # отношение ширина_таза/длина_корпуса: вид спереди
    front_off: float = 0.25       # ...и обратно к виду сбоку
    ema: float = 0.5              # сглаживание
    timeout_s: float = 25.0       # слишком долгое «повторение» — сброс


MSG = {
    "ru": {
        "shallow": "Недостаточная глубина — опускай бёдра до уровня коленей",
        "almost": "Почти параллель — присядь чуть глубже",
        "lean": "Корпус сильно наклонён — грудь вверх, смотри вперёд",
        "valgus": "Колени заваливаются внутрь — направляй их по линии носков",
        "heels": "Пятки отрываются от пола — держи вес на всей стопе",
        "tilt": "Перекос таза — приседай симметрично",
        "fast": "Слишком быстрый спуск — опускайся плавнее (около 2 с)",
        "perfect": "Отличная техника!",
        "no_pose": "Встаньте в кадр целиком (от головы до стоп)",
        "reps": "Повторения", "phase": "Фаза", "knee": "Колено", "torso": "Корпус",
        "stand": "стоя", "down": "вниз ↓", "up": "вверх ↑",
        "view_side": "вид сбоку", "view_front": "вид спереди",
        "rep": "Повтор", "avg": "Средняя оценка", "parallel": "параллель",
        "cam": "Камера", "no_person": "нет человека в кадре",
        "grade": ["Отлично", "Хорошо", "Есть над чем поработать", "Нужно исправить технику"],
    },
    "en": {
        "shallow": "Not deep enough - lower your hips to knee level",
        "almost": "Almost parallel - go a little deeper",
        "lean": "Torso leans too far - chest up, look ahead",
        "valgus": "Knees cave in - push them out over your toes",
        "heels": "Heels are lifting - keep your whole foot on the floor",
        "tilt": "Pelvis is tilted - squat symmetrically",
        "fast": "Descent is too fast - lower yourself in control (~2 s)",
        "perfect": "Great form!",
        "no_pose": "Step back so your whole body is in frame",
        "reps": "Reps", "phase": "Phase", "knee": "Knee", "torso": "Torso",
        "stand": "standing", "down": "down", "up": "up",
        "view_side": "side view", "view_front": "front view",
        "rep": "Rep", "avg": "Average score", "parallel": "parallel",
        "cam": "Camera", "no_person": "no person",
        "grade": ["Excellent", "Good", "Needs work", "Fix your form"],
    },
}
PENALTY = {"lean": 15, "valgus": 20, "heels": 10, "tilt": 10, "fast": 10}
ISSUE_ORDER = ["shallow", "almost", "valgus", "lean", "heels", "tilt", "fast"]


# =====================================================================
#                      ГЕОМЕТРИЯ
# =====================================================================
def _dist(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def angle_at(a, b, c) -> float:
    """Угол в точке b (градусы) между лучами b->a и b->c."""
    v1 = np.asarray(a, float) - np.asarray(b, float)
    v2 = np.asarray(c, float) - np.asarray(b, float)
    n = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if n < 1e-6:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def grade_index(score: float) -> int:
    return 0 if score >= 90 else 1 if score >= 75 else 2 if score >= 55 else 3


def depth_issue(depth: float, cfg: "Config"):
    """(штраф, ключ замечания) за глубину; ключ None, если глубина достаточная."""
    if depth >= cfg.good_depth:
        return 0.0, None
    return min(40.0, (cfg.good_depth - depth) * 70.0), ("shallow" if depth < cfg.ok_depth else "almost")


# =====================================================================
#                      РЕЗУЛЬТАТЫ
# =====================================================================
@dataclass
class RepResult:
    index: int
    score: int
    depth: float                 # максимальная глубина (0 = бёдра на уровне коленей)
    knee_min: Optional[float]    # минимальный угол колена (вид сбоку)
    lean_max: Optional[float]
    valgus_max: Optional[float]
    t_down: float
    t_up: float
    view: str
    issues: List[str] = field(default_factory=list)
    descent_speed: Optional[float] = None


@dataclass
class FrameResult:
    has_pose: bool = False
    state: str = "stand"
    view: str = "side"
    side: str = "L"
    depth: float = -1.0
    knee_angle: Optional[float] = None
    lean: Optional[float] = None
    valgus: Optional[float] = None
    tilt: Optional[float] = None
    heel: Optional[float] = None
    flags: List[str] = field(default_factory=list)     # активные замечания для показа
    rep: Optional[RepResult] = None                    # завершённое в этом кадре повторение
    reps: int = 0
    max_depth: Optional[float] = None


# =====================================================================
#                      АНАЛИЗАТОР
# =====================================================================
class SquatAnalyzer:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or Config()
        self.reset()

    def reset(self):
        self.reps: List[RepResult] = []
        self.state = "stand"
        self.view = "side"
        self._t_prev = None
        self._lost_since = None
        self._depth = None
        self._knee = None
        self._lean = None
        self._heel_base = None
        self._clear_rep()
        self._t_stand = 0.0

    def _clear_rep(self):
        self._max_depth = -9.0
        self._t_start = 0.0
        self._t_bottom = 0.0
        self._up_min = 9.0
        self._flag_time = {}
        self._hold = {}
        self._trace = []
        self._knee_min = None
        self._lean_max = None
        self._valgus_max = None

    # ---------------------------------------------------------------- вход
    def update(self, lm: Optional[Landmarks], t: float) -> FrameResult:
        cfg = self.cfg
        dt = 1 / 30 if self._t_prev is None else max(1e-3, min(0.5, t - self._t_prev))
        self._t_prev = t
        if lm is None:
            return self._lost(t)

        sv = {s: min(lm[i][2] for i in SIDE_PTS[s][:4]) for s in "LR"}
        best = max(sv, key=sv.get)
        if sv[best] < cfg.vis_min:
            return self._lost(t)
        self._lost_since = None

        P = lambda i: np.array(lm[i][:2], float)
        sh, hip, kn, an, heel, toe = (P(i) for i in SIDE_PTS[best])
        shank = _dist(kn, an)
        if shank < 10:                                  # человек слишком далеко
            return self._lost(t)

        # --- вид: сбоку или спереди
        torso = max(_dist((P(L_SH) + P(R_SH)) / 2, (P(L_HIP) + P(R_HIP)) / 2), 1.0)
        ratio = abs(P(L_HIP)[0] - P(R_HIP)[0]) / torso
        if self.view == "side" and ratio > cfg.front_on:
            self.view = "front"
        elif self.view == "front" and ratio < cfg.front_off:
            self.view = "side"
        front = self.view == "front"

        # --- глубина: (y_бедра − y_колена) / длина голени. 0 = бёдра на уровне коленей
        legs = ["L", "R"] if (front and min(sv.values()) >= cfg.vis_min) else [best]
        ds = []
        for s in legs:
            _, h, k, a, _, _ = (P(i) for i in SIDE_PTS[s])
            ds.append((h[1] - k[1]) / max(_dist(k, a), 1.0))
        d_raw = float(np.mean(ds))
        self._depth = d_raw if self._depth is None else cfg.ema * d_raw + (1 - cfg.ema) * self._depth
        depth = self._depth

        # --- угол колена
        k_raw = angle_at(hip, kn, an)
        self._knee = k_raw if self._knee is None else cfg.ema * k_raw + (1 - cfg.ema) * self._knee

        # --- наклон корпуса (только вид сбоку)
        lean = None
        if not front:
            if lm[SIDE_PTS[best][4]][2] >= cfg.vis_min and abs(toe[0] - heel[0]) > 3:
                fwd = 1.0 if toe[0] > heel[0] else -1.0
            else:
                fwd = 1.0 if kn[0] >= hip[0] else -1.0
            l_raw = math.degrees(math.atan2((sh[0] - hip[0]) * fwd, hip[1] - sh[1]))   # от вертикали, + вперёд
            self._lean = l_raw if self._lean is None else cfg.ema * l_raw + (1 - cfg.ema) * self._lean
            lean = self._lean

        # --- колени внутрь и перекос таза (вид спереди)
        valgus = tilt = None
        if front:
            mid_hip_x = (P(L_HIP)[0] + P(R_HIP)[0]) / 2
            vals = []
            for s in legs:
                _, h, k, a, _, _ = (P(i) for i in SIDE_PTS[s])
                if abs(a[1] - h[1]) < 1:
                    continue
                line_x = h[0] + (k[1] - h[1]) / (a[1] - h[1]) * (a[0] - h[0])
                inward = 1.0 if mid_hip_x >= h[0] else -1.0
                vals.append((k[0] - line_x) * inward / max(_dist(k, a), 1.0))
            valgus = max(vals) if vals else None
            tilt = abs(P(L_HIP)[1] - P(R_HIP)[1]) / shank

        # --- подъём пятки (вид сбоку; нужна калибровка стоя)
        heel_lift = None
        if not front and lm[SIDE_PTS[best][4]][2] >= cfg.vis_min and lm[SIDE_PTS[best][5]][2] >= cfg.vis_min:
            delta = heel[1] - toe[1]
            if self.state == "stand" and depth < cfg.stand_depth:
                self._heel_base = delta if self._heel_base is None else 0.9 * self._heel_base + 0.1 * delta
            elif self._heel_base is not None:
                heel_lift = (self._heel_base - delta) / shank

        self._step_state(depth, t, dt, front, lean, valgus, tilt, heel_lift)

        res = FrameResult(has_pose=True, state=self.state, view=self.view, side=best, depth=depth,
                          knee_angle=self._knee, lean=lean, valgus=valgus, tilt=tilt, heel=heel_lift,
                          reps=len(self.reps))
        res.rep = self._finished
        self._finished = None
        res.flags = self._active_flags(t)
        if self.state != "stand":
            res.max_depth = self._max_depth
        return res

    # ------------------------------------------------------- конечный автомат
    _finished: Optional[RepResult] = None

    def _begin_rep(self, t):
        self._clear_rep()
        self.state = "down"
        self._t_start = t

    def _step_state(self, d, t, dt, front, lean, valgus, tilt, heel):
        cfg = self.cfg
        self._finished = None
        if self.state == "stand":
            self._t_stand = t
            if d > cfg.start_depth:
                self._begin_rep(t)
        if self.state in ("down", "up"):
            if t - self._t_start > cfg.timeout_s:
                self.state = "stand"
                self._clear_rep()
                return
            self._collect(d, t, dt, front, lean, valgus, tilt, heel)
            if self.state == "down":
                self._trace.append((t, d))
                if d >= self._max_depth:
                    self._max_depth, self._t_bottom = d, t
                if self._max_depth - d > cfg.rise_margin and self._max_depth > cfg.min_rep_depth:
                    self.state, self._up_min = "up", d
                elif d < cfg.stand_depth:                # вернулись, не присев
                    self.state = "stand"
                    self._clear_rep()
            elif self.state == "up":
                self._up_min = min(self._up_min, d)
                if d > self._max_depth:                  # снова пошли глубже — тот же повтор
                    self.state = "down"
                elif d < cfg.stand_depth:
                    self._finish_rep(t)

    def _collect(self, d, t, dt, front, lean, valgus, tilt, heel):
        cfg = self.cfg
        if self._knee is not None and not front:
            self._knee_min = self._knee if self._knee_min is None else min(self._knee_min, self._knee)
        if d <= cfg.zone_depth:
            return
        raw = set()
        if lean is not None:
            self._lean_max = lean if self._lean_max is None else max(self._lean_max, lean)
            if lean > cfg.lean_max:
                raw.add("lean")
        if valgus is not None:
            self._valgus_max = valgus if self._valgus_max is None else max(self._valgus_max, valgus)
            if valgus > cfg.valgus_max:
                raw.add("valgus")
        if tilt is not None and tilt > cfg.tilt_max:
            raw.add("tilt")
        if heel is not None and heel > cfg.heel_max:
            raw.add("heels")
        for k in raw:
            self._flag_time[k] = self._flag_time.get(k, 0.0) + dt
            self._hold[k] = t

    def _active_flags(self, t) -> List[str]:
        out = [k for k, tt in self._hold.items() if t - tt < self.cfg.hold_s]
        if self.state == "up":                           # подсказка про глубину во время подъёма
            if self._max_depth < self.cfg.ok_depth:
                out.append("shallow")
            elif self._max_depth < self.cfg.good_depth:
                out.append("almost")
        return sorted(set(out), key=ISSUE_ORDER.index)

    def _finish_rep(self, t):
        cfg = self.cfg
        md = self._max_depth
        issues = []
        score = 100.0
        pen, kind = depth_issue(md, cfg)
        if kind:
            score -= pen
            issues.append(kind)
        for k, tt in self._flag_time.items():
            if tt >= cfg.flag_time_s:
                issues.append(k)
                score -= PENALTY[k]
        t_down = self._t_bottom - self._t_start
        speed = self._descent_speed()
        if speed is not None and speed > cfg.max_descent_speed:
            issues.append("fast")
            score -= PENALTY["fast"]
        f = lambda v, n: None if v is None else round(float(v), n)
        rep = RepResult(index=len(self.reps) + 1, score=int(round(max(0.0, score))), depth=f(md, 3),
                        knee_min=f(self._knee_min, 1), lean_max=f(self._lean_max, 1),
                        valgus_max=f(self._valgus_max, 3),
                        t_down=f(t_down, 2), t_up=f(t - self._t_bottom, 2), view=self.view,
                        issues=sorted(issues, key=ISSUE_ORDER.index),
                        descent_speed=f(speed, 2))
        self.reps.append(rep)
        self._finished = rep
        self.state = "stand"
        self._t_stand = t
        self._clear_rep()

    def _descent_speed(self) -> Optional[float]:
        """Средняя скорость спуска на крутом участке между двумя уровнями глубины (устойчива к шуму)."""
        a = self.cfg.start_depth
        b = min(-0.15, self._max_depth - 0.1)
        if b - a < 0.25:
            return None
        tr = [(t, d) for t, d in self._trace if t <= self._t_bottom]
        ta = next((t for t, d in tr if d >= a), None)
        tb = next((t for t, d in tr if d >= b), None)
        if ta is None or tb is None or tb <= ta:
            return None
        return (b - a) / (tb - ta)

    def _lost(self, t) -> FrameResult:
        if self._lost_since is None:
            self._lost_since = t
        if t - self._lost_since > 1.0 and self.state != "stand":
            self.state = "stand"
            self._clear_rep()
        return FrameResult(has_pose=False, state=self.state, view=self.view, reps=len(self.reps))

    # ------------------------------------------------------------ итоги
    def summary(self) -> dict:
        n = len(self.reps)
        return {"reps": n,
                "avg_score": round(sum(r.score for r in self.reps) / n, 1) if n else None,
                "details": [asdict(r) for r in self.reps]}


# =====================================================================
#                      ОДНА ИЛИ ДВЕ КАМЕРЫ
# =====================================================================
def merge_reps(reps, cfg: Config) -> RepResult:
    """Склеивает одно и то же повторение, увиденное разными камерами.
    Глубина берётся с боковой камеры (она точнее), замечания объединяются: боковая видит наклон
    корпуса и пятки, фронтальная — колени и перекос таза. Оценка пересчитывается заново."""
    rs = [r for r in reps if r is not None]
    if len(rs) == 1:
        return replace(rs[0])
    side = next((r for r in rs if r.view == "side"), None)
    depth = side.depth if side else float(np.mean([r.depth for r in rs]))
    issues = set()
    for r in rs:
        issues |= {k for k in r.issues if k not in ("shallow", "almost")}
    pen, kind = depth_issue(depth, cfg)
    if kind:
        issues.add(kind)
    score = 100.0 - pen - sum(PENALTY.get(k, 0) for k in issues)
    first = lambda attr: next((getattr(r, attr) for r in rs if getattr(r, attr) is not None), None)
    src = side or rs[0]
    return RepResult(index=0, score=int(round(max(0.0, score))), depth=round(float(depth), 3),
                     knee_min=first("knee_min"), lean_max=first("lean_max"), valgus_max=first("valgus_max"),
                     t_down=src.t_down, t_up=src.t_up, view="+".join(sorted({r.view for r in rs})),
                     issues=sorted(issues, key=ISSUE_ORDER.index), descent_speed=first("descent_speed"))


class MultiCoach:
    """1 или 2 камеры -> один счётчик повторений и объединённая оценка.
    На каждую камеру свой SquatAnalyzer; завершённые повторения сопоставляются по времени."""
    PAIR_WINDOW = 1.5     # повторения с разных камер ближе этого (с) считаем одним
    WAIT = 1.0            # столько ждём вторую камеру, прежде чем оценить повтор по одной

    def __init__(self, n: int = 1, cfg: Optional[Config] = None):
        self.n = n
        self.cfg = cfg or Config()
        self.reset()

    def reset(self):
        self.an = [SquatAnalyzer(self.cfg) for _ in range(self.n)]
        self.last = [FrameResult() for _ in range(self.n)]
        self.reps: List[RepResult] = []
        self._pending = [[] for _ in range(self.n)]
        self._new: List[RepResult] = []
        self._now = 0.0

    def update(self, i: int, lm: Optional[Landmarks], t: float) -> FrameResult:
        res = self.an[i].update(lm, t)
        self.last[i] = res
        self._now = max(self._now, t)
        if res.rep is not None:
            self._pending[i].append((t, res.rep))
        self._pair()
        return res

    def flush(self):
        self._pair(final=True)

    def pop_new(self) -> List[RepResult]:
        out, self._new = self._new, []
        return out

    def _emit(self, parts):
        rep = merge_reps(parts, self.cfg)
        rep.index = len(self.reps) + 1
        self.reps.append(rep)
        self._new.append(rep)

    def _pair(self, final=False):
        if self.n == 1:
            while self._pending[0]:
                self._emit([self._pending[0].pop(0)[1]])
            return
        a, b = self._pending
        while a or b:
            if a and b:
                (ta, ra), (tb, rb) = a[0], b[0]
                if abs(ta - tb) <= self.PAIR_WINDOW:
                    a.pop(0)
                    b.pop(0)
                    self._emit([ra, rb])
                elif ta < tb:                       # у более раннего повтора пары не нашлось
                    a.pop(0)
                    self._emit([ra])
                else:
                    b.pop(0)
                    self._emit([rb])
                continue
            q = a or b
            if final or self._now - q[0][0] > self.WAIT:
                self._emit([q.pop(0)[1]])
                continue
            break

    @property
    def merged(self) -> FrameResult:
        """Общее состояние для панели: фаза и замечания обеих камер."""
        rs = self.last
        m = FrameResult(has_pose=any(r.has_pose for r in rs), reps=len(self.reps))
        m.state = next((r.state for r in rs if r.has_pose and r.state != "stand"), "stand")
        m.flags = sorted({f for r in rs if r.has_pose for f in r.flags}, key=ISSUE_ORDER.index)
        return m

    def summary(self) -> dict:
        n = len(self.reps)
        return {"cameras": self.n, "reps": n,
                "avg_score": round(sum(r.score for r in self.reps) / n, 1) if n else None,
                "details": [asdict(r) for r in self.reps]}


# =====================================================================
#                      ДЕТЕКТОР ПОЗЫ (MediaPipe)
# =====================================================================
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
KEEP = [L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE]


def ensure_model(variant: str, path: Optional[str]) -> str:
    if path:
        return path
    cache = os.path.join(os.path.expanduser("~"), ".cache", "squat_coach")
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, "pose_landmarker_%s.task" % variant)
    if os.path.exists(f) and os.path.getsize(f) > 1_000_000:
        return f
    url = MODEL_URL.format(v=variant)
    print("Скачиваю модель позы (один раз, ~10–30 МБ):", url)
    try:
        urllib.request.urlretrieve(url, f + ".part")
        os.replace(f + ".part", f)
    except Exception as ex:
        sys.exit("Не удалось скачать модель: %s\nСкачайте файл вручную по ссылке\n  %s\n"
                 "и запустите с параметром  --model путь/к/файлу.task" % (ex, url))
    return f


class PoseBackend:
    """Обёртка над MediaPipe: поддерживает новый Tasks API и старый solutions."""

    def __init__(self, variant="full", model_path=None):
        import mediapipe as mp
        self.mp = mp
        self._last_ts = -1
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):      # старые версии
            self.kind = "solutions"
            self.pose = mp.solutions.pose.Pose(model_complexity={"lite": 0, "full": 1, "heavy": 2}[variant],
                                               smooth_landmarks=True, min_detection_confidence=0.5,
                                               min_tracking_confidence=0.5)
        else:                                                               # новые версии
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model(variant, model_path)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self.kind = "tasks"
            self.pose = vision.PoseLandmarker.create_from_options(opts)

    def process(self, bgr, t_ms: float) -> Optional[Landmarks]:
        import cv2
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.kind == "solutions":
            res = self.pose.process(rgb)
            pts = res.pose_landmarks.landmark if res.pose_landmarks else None
        else:
            ts = max(int(t_ms), self._last_ts + 1)          # метки времени должны строго расти
            self._last_ts = ts
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self.pose.detect_for_video(img, ts)
            pts = res.pose_landmarks[0] if res.pose_landmarks else None
        if pts is None:
            return None
        return {i: (pts[i].x * w, pts[i].y * h, float(getattr(pts[i], "visibility", 1.0) or 0.0)) for i in KEEP}

    def close(self):
        try:
            self.pose.close()
        except Exception:
            pass


# =====================================================================
#                      ОТРИСОВКА
# =====================================================================
FONT_CANDIDATES = [
    "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "arial.ttf", "Arial.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "NotoSans-Regular.ttf",
]
GREEN, RED, YELLOW, WHITE = (60, 200, 60), (50, 50, 230), (0, 200, 255), (255, 255, 255)   # BGR


def load_font(size: int):
    from PIL import ImageFont
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size), False
    except TypeError:
        return ImageFont.load_default(), False


class Renderer:
    def __init__(self, lang: str, frame_h: int):
        self.size = max(14, frame_h // 26)
        self.font, cyr = load_font(self.size)
        self.small, _ = load_font(max(12, int(self.size * 0.8)))
        self.lang = lang if (cyr or lang == "en") else "en"
        self.t = MSG[self.lang]

    def _wrap(self, text: str, maxw: int) -> List[str]:
        """Перенос по словам, чтобы подсказка не обрезалась краем кадра."""
        width = (lambda t: self.font.getlength(t)) if hasattr(self.font, "getlength") else \
                (lambda t: self.font.getbbox(t)[2])
        lines, cur = [], ""
        for word in text.split():
            cand = (cur + " " + word).strip()
            if width(cand) <= maxw or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines

    def _flush(self, frame, texts):
        """Один проход PIL для всего текста (кириллица)."""
        import cv2
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for x, yy, txt, col, font in texts:
            d.text((x, yy), txt, fill=col, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def _text_w(self, txt: str) -> int:
        f = self.small
        return int(f.getlength(txt)) if hasattr(f, "getlength") else int(f.getbbox(txt)[2])

    def _skeleton(self, frame, lm, res, texts):
        import cv2
        if lm is None or not res.has_pose:
            return
        rgb = lambda c: (c[2], c[1], c[0])
        bad = set(res.flags)
        legs = ("L", "R") if res.view == "front" else (res.side,)
        pt = lambda i: (int(lm[i][0]), int(lm[i][1]))
        for s in legs:
            sh, hip, kn, an_, heel, toe = SIDE_PTS[s]
            foot_bad = "heels" in bad
            segs = [(sh, hip, "lean" in bad), (hip, kn, False), (kn, an_, "valgus" in bad),
                    (an_, heel, foot_bad), (heel, toe, foot_bad), (an_, toe, foot_bad)]
            for a, b, is_bad in segs:
                cv2.line(frame, pt(a), pt(b), RED if is_bad else GREEN, 4, cv2.LINE_AA)
            for i in (sh, hip, kn, an_):
                cv2.circle(frame, pt(i), 7, RED if (i == kn and "valgus" in bad) else WHITE, -1, cv2.LINE_AA)
        if res.view == "front":
            cv2.line(frame, pt(L_SH), pt(R_SH), GREEN, 3, cv2.LINE_AA)
            cv2.line(frame, pt(L_HIP), pt(R_HIP), RED if "tilt" in bad else GREEN, 3, cv2.LINE_AA)
        if res.knee_angle is not None and res.view == "side":
            kx, ky = pt(SIDE_PTS[res.side][2])
            texts.append((kx + 12, ky - self.size, "%d°" % round(res.knee_angle), rgb(YELLOW), self.small))

    def _panel(self, frame, lines, texts, top=8):
        import cv2
        h, w = frame.shape[:2]
        ph = int(self.size * 1.35) * len(lines) + 12
        pw = min(w - 16, max(self._text_w(ln) for ln in lines) + 36)
        roi = frame[top:top + ph, 8:8 + pw]
        cv2.addWeighted(np.zeros_like(roi), 0.55, roi, 0.45, 0, roi)
        for n, ln in enumerate(lines):
            texts.append((16, top + 4 + int(n * self.size * 1.35), ln, (255, 255, 255), self.font if n == 0 else self.small))

    def _depth_bar(self, frame, res, texts):
        import cv2
        if not res.has_pose:
            return
        h, w = frame.shape[:2]
        rgb = lambda c: (c[2], c[1], c[0])
        x0, y0, y1 = w - 34, int(h * 0.15), int(h * 0.85)
        lo, hi = -1.1, 0.4
        ypos = lambda d: int(y0 + (np.clip(d, lo, hi) - lo) / (hi - lo) * (y1 - y0))
        cv2.rectangle(frame, (x0, y0), (x0 + 14, y1), (70, 70, 70), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + 14, ypos(res.depth)), (200, 160, 40), -1)
        cv2.line(frame, (x0 - 8, ypos(0.0)), (x0 + 22, ypos(0.0)), GREEN, 3)
        texts.append((x0 - int(self.size * 5.2), ypos(0.0) - int(self.size * 0.6), self.t["parallel"], rgb(GREEN), self.small))
        if res.max_depth is not None and res.max_depth > lo:
            cv2.line(frame, (x0 - 4, ypos(res.max_depth)), (x0 + 18, ypos(res.max_depth)), YELLOW, 2)

    def _hints(self, frame, texts, flags, has_pose, state, reps):
        """Подсказки внизу: живые замечания или итог последнего повторения."""
        h, w = frame.shape[:2]
        T = self.t
        rgb = lambda c: (c[2], c[1], c[0])
        out = []
        if not has_pose:
            out.append((T["no_pose"], YELLOW))
        elif flags:
            out.extend((T[k], RED if k not in ("almost",) else YELLOW) for k in flags)
        elif reps and state == "stand":
            r = reps[-1]
            col = GREEN if r.score >= 90 else YELLOW if r.score >= 55 else RED
            out.append(("%s %d: %d/100 — %s" % (T["rep"], r.index, r.score, T["grade"][grade_index(r.score)]), col))
            out.extend((T[k], YELLOW) for k in r.issues[:2])
            if not r.issues:
                out.append((T["perfect"], GREEN))
        wrapped = []
        for txt, col in out[:4]:
            wrapped.extend((ln, col) for ln in self._wrap(txt, w - 90))
        y = h - 14
        for txt, col in reversed(wrapped[:6]):
            y -= int(self.size * 1.3)
            texts.append((16, y, txt, rgb(col), self.font))

    # ---- одна камера: всё на одном кадре
    def draw(self, frame, lm: Optional[Landmarks], res: FrameResult, an):
        T = self.t
        texts = []
        self._skeleton(frame, lm, res, texts)
        lines = ["%s: %d" % (T["reps"], res.reps),
                 "%s: %s  (%s)" % (T["phase"], T[res.state], T["view_front" if res.view == "front" else "view_side"])]
        if res.has_pose and res.view == "side" and res.lean is not None:
            lines.append("%s: %d°   %s: %d°" % (T["knee"], round(res.knee_angle or 0), T["torso"], round(res.lean)))
        if an.reps:
            lines.append("%s: %.0f" % (T["avg"], sum(r.score for r in an.reps) / len(an.reps)))
        self._panel(frame, lines, texts)
        self._depth_bar(frame, res, texts)
        self._hints(frame, texts, res.flags, res.has_pose, res.state, an.reps)
        return self._flush(frame, texts)

    # ---- две камеры: у каждой свой кадр со скелетом и шкалой глубины...
    def draw_cam(self, frame, lm: Optional[Landmarks], res: FrameResult, label: str):
        import cv2
        T = self.t
        texts = []
        self._skeleton(frame, lm, res, texts)
        self._depth_bar(frame, res, texts)
        view = T["view_front" if res.view == "front" else "view_side"] if res.has_pose else T["no_person"]
        txt = "%s · %s" % (label, view)
        cv2.rectangle(frame, (0, 0), (self._text_w(txt) + 28, int(self.size * 1.5)), (30, 30, 30), -1)
        texts.append((10, 6, txt, (255, 255, 255), self.small))
        return self._flush(frame, texts)

    # ...а общая панель и подсказки рисуются один раз на склеенной картинке
    def draw_hud(self, canvas, coach: "MultiCoach"):
        T = self.t
        texts = []
        m = coach.merged
        lines = ["%s: %d" % (T["reps"], m.reps), "%s: %s" % (T["phase"], T[m.state])]
        for i, r in enumerate(coach.last):
            s = "%s %d: " % (T["cam"], i + 1)
            if r.has_pose:
                s += T["view_front" if r.view == "front" else "view_side"]
                if r.view == "side" and r.lean is not None:
                    s += "  %s %d°  %s %d°" % (T["knee"], round(r.knee_angle or 0), T["torso"], round(r.lean))
            else:
                s += T["no_person"]
            lines.append(s)
        if coach.reps:
            lines.append("%s: %.0f" % (T["avg"], sum(r.score for r in coach.reps) / len(coach.reps)))
        self._panel(canvas, lines, texts, top=int(self.size * 1.5) + 14)     # ниже подписей камер
        self._hints(canvas, texts, m.flags, m.has_pose, m.state, coach.reps)
        return self._flush(canvas, texts)


# =====================================================================
#                      ГЛАВНЫЙ ЦИКЛ
# =====================================================================
WAIT = object()      # «нового кадра пока нет»


class CameraWorker(threading.Thread):
    """Отдельный поток на камеру: захват кадра + поиск позы. Так вторая камера не тормозит первую.
    Камера: в очереди всегда самый свежий кадр. Видеофайл: кадры идут по порядку, ничего не теряется."""

    def __init__(self, idx, source, backend, t0, mirror=True, live=None, width=1280, height=720):
        super().__init__(daemon=True, name="camera-%d" % (idx + 1))
        self.idx, self.source, self.backend, self.t0 = idx, source, backend, t0
        self.live = isinstance(source, int) if live is None else live
        self.mirror, self.width, self.height = mirror, width, height
        self.q = queue.Queue(maxsize=1)
        self.stop_evt = threading.Event()
        self.opened = threading.Event()
        self.error = None
        self.done = False
        self.fps = 30.0

    def _put(self, item):
        if self.live:                                   # свежий кадр вытесняет старый
            while True:
                try:
                    self.q.put_nowait(item)
                    return
                except queue.Full:
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
        while not self.stop_evt.is_set():               # файл: ждём, пока кадр заберут
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def poll(self, timeout):
        """Следующий кадр (frame, landmarks, t), WAIT — если ещё нет, None — поток закончился."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return WAIT

    def run(self):
        import cv2
        cap = cv2.VideoCapture(self.source)
        try:
            if not cap.isOpened():
                self.error = "Не удалось открыть источник видео %d: %r" % (self.idx + 1, self.source)
                return
            if self.live:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.opened.set()
            n = 0
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                if self.live and self.mirror:
                    frame = cv2.flip(frame, 1)
                t = (time.perf_counter() - self.t0) if self.live else n / self.fps
                lm = self.backend.process(frame, t * 1000.0)
                self._put((frame, lm, t))
                n += 1
        except Exception as ex:                          # ошибка детектора/камеры не должна вешать программу
            self.error = "Камера %d: %s" % (self.idx + 1, ex)
        finally:
            cap.release()
            self.opened.set()
            self._put(None)


def list_cameras(max_index: int = 6):
    """Пробует открыть камеры 0..max_index-1 и возвращает [(номер, ширина, высота)]."""
    import cv2
    found = []
    try:                                                 # OpenCV сыплет ошибками на несуществующих номерах
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, fr = cap.read()
            found.append((i, fr.shape[1], fr.shape[0]) if ok else (i, 0, 0))
        cap.release()
    return found


def _fit_height(img, h):
    import cv2
    if img.shape[0] == h:
        return img
    return cv2.resize(img, (int(round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def run(sources, backends, lang="ru", mirror=True, save_video=None, show=True, log=None,
        width=1280, height=720, max_frames=None, cfg=None, live=None) -> dict:
    """sources / backends: один элемент или список из двух (две камеры или два видеофайла)."""
    import cv2
    if not isinstance(sources, (list, tuple)):
        sources, backends = [sources], [backends]
    n = len(sources)
    if n not in (1, 2) or len(backends) != n:
        sys.exit("Поддерживается 1 или 2 источника видео (на каждый нужен свой детектор позы)")

    t0 = time.perf_counter()
    workers = [CameraWorker(i, s, b, t0, mirror, live, width, height) for i, (s, b) in enumerate(zip(sources, backends))]
    for w in workers:
        w.start()
    for w in workers:
        w.opened.wait(30)

    def shutdown():
        for w in workers:
            w.stop_evt.set()
        for w in workers:
            w.join(5)
        for b in backends:
            b.close()

    first_err = next((w.error for w in workers if w.error and w.error.startswith("Не удалось открыть")), None)
    if first_err:
        shutdown()
        sys.exit(first_err)

    coach = MultiCoach(n, cfg)
    renderer = hud = writer = None
    last = [None] * n                                   # [clean_frame, landmarks] по каждой камере
    shown = 0
    try:
        while True:
            got = False
            for i, w in enumerate(workers):
                if w.done:
                    continue
                r = w.poll(0.05 if w.live else None)
                if r is WAIT:
                    continue
                if r is None:
                    w.done = True
                    continue
                frame, lm, t = r
                last[i] = [frame, lm]
                coach.update(i, lm, t)
                got = True
            for rep in coach.pop_new():
                print("Повтор %d: %d/100  глубина %.2f  проблемы: %s" %
                      (rep.index, rep.score, rep.depth, ", ".join(rep.issues) or "нет"))
            err = next((w.error for w in workers if w.error), None)
            if err:
                print(err, file=sys.stderr)
                break
            if all(w.done for w in workers):
                break
            if n == 2 and time.perf_counter() - t0 > 2.0:      # камера открылась, но кадров нет — не ждём вечно
                for i in range(2):
                    if last[i] is None and last[1 - i] is not None:
                        last[i] = [np.zeros_like(last[1 - i][0]), None]
            if got and all(x is not None for x in last):
                if renderer is None:
                    renderer = Renderer(lang, last[0][0].shape[0])
                if n == 1:
                    out = renderer.draw(last[0][0].copy(), last[0][1], coach.last[0], coach)
                else:
                    pieces = [renderer.draw_cam(last[i][0].copy(), last[i][1], coach.last[i],
                                                "%s %d" % (renderer.t["cam"], i + 1)) for i in range(n)]
                    th = min(540, min(p.shape[0] for p in pieces))
                    canvas = np.hstack([_fit_height(p, th) for p in pieces])
                    if canvas.shape[1] > 1600:
                        canvas = cv2.resize(canvas, (1600, int(canvas.shape[0] * 1600 / canvas.shape[1])),
                                            interpolation=cv2.INTER_AREA)
                    if hud is None:
                        hud = Renderer(lang, canvas.shape[0])
                    out = hud.draw_hud(canvas, coach)
                if save_video:
                    if writer is None:
                        writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 workers[0].fps, (out.shape[1], out.shape[0]))
                    writer.write(out)
                if show:
                    cv2.imshow("Squat Coach", out)
                shown += 1
                if max_frames and shown >= max_frames:
                    break
            if show:
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")):
                    break
                if k == ord("r"):
                    coach.reset()
                if k == ord("m"):
                    for w in workers:
                        w.mirror = not w.mirror
    finally:
        shutdown()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    coach.flush()
    for rep in coach.pop_new():
        print("Повтор %d: %d/100  глубина %.2f  проблемы: %s" %
              (rep.index, rep.score, rep.depth, ", ".join(rep.issues) or "нет"))
    s = coach.summary()
    if log:
        with open(log, "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=2)
    return s


def main():
    ap = argparse.ArgumentParser(description="Оценка техники приседаний по камере (1 или 2 камеры)")
    ap.add_argument("--source", nargs="+", default=["0"],
                    help="номер камеры или путь к видео; два значения = две камеры (например: --source 0 1)")
    ap.add_argument("--list-cameras", action="store_true", help="показать доступные камеры и выйти")
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    ap.add_argument("--model-size", default="full", choices=["lite", "full", "heavy"],
                    help="lite — быстрее (рекомендуется для двух камер), heavy — точнее")
    ap.add_argument("--model", default=None, help="путь к файлу .task (иначе скачается сам)")
    ap.add_argument("--no-mirror", action="store_true", help="не зеркалить изображение с камеры")
    ap.add_argument("--save-video", default=None, help="сохранить размеченное видео")
    ap.add_argument("--no-window", action="store_true", help="без окна (обработка файла)")
    ap.add_argument("--log", default=None, help="сохранить итоги тренировки в JSON")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    a = ap.parse_args()
    if a.list_cameras:
        cams = list_cameras()
        if not cams:
            print("Камеры не найдены")
        for i, w, h in cams:
            print("камера %d: %s" % (i, "%dx%d" % (w, h) if w else "открывается, но кадр не читается"))
        return
    if len(a.source) > 2:
        sys.exit("Можно указать не более двух источников (--source A B)")
    srcs = [int(x) if x.isdigit() else x for x in a.source]
    if len(srcs) == 2 and srcs[0] == srcs[1]:
        sys.exit("Для двух камер укажите разные источники")
    dual = len(srcs) == 2
    width = a.width or (640 if dual else 1280)
    height = a.height or (480 if dual else 720)
    backends = [PoseBackend(a.model_size, a.model) for _ in srcs]
    s = run(srcs, backends, a.lang, not a.no_mirror, a.save_video, not a.no_window, a.log, width, height)
    print("\nИтого повторений: %d, средняя оценка: %s" % (s["reps"], s["avg_score"]))


if __name__ == "__main__":
    main()
