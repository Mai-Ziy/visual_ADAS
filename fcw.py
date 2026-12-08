"""前向碰撞预警（FCW）：制动距离模型 + 三级状态。

为什么从「TTC 阈值」改成「制动距离」
    旧版：TTC = h/(dh/dt)，然后 TTC<=6s 提示、<=3.2s 减速、<=1.7s 急刹。
    上车跑视频后暴露两个硬伤：

    1) 算不出来 / 算不准。
       1/h 线性拟合要求「窗口内框高涨 12% 且残差 <30%」。40 米外的车框高只有
       26px，抖 2px 就是 8%，拟合直接被门限拦掉，TTC=inf 一路 SAFE；
       勉强通过的那几帧又被 EMA 平滑拖后，实测 19 米处报 11.1s（真实约 3s）、
       4 米处还报 1.8s——永远够不到 1.7s 的急刹门限。
       结果整段视频只有「距离 < 9m 的兜底」在工作，也就是快撞上才喊。

    2) 阈值是常数，和车速无关。
       「还剩 6 秒」对 20km/h 和 100km/h 完全是两件事：100km/h 时 6 秒是 167m，
       20km/h 时只有 33m。同一个 6 秒，高速上太晚、拥堵里太吵。

    现在把「还有多久撞上」换成「现在开始刹，刹得住吗」：
        刹停距离   d_brake(v, a) = v*t_react + v²/(2a)
        需求距离   d_req(v, a)   = v*t_react + v²/(2a) + d_gap
        判据       d <= d_req(v, a)  →  必须用 >= a 的减速度才停得住
    减速度取两级：3.0（舒适）/ 8.0（全力，≈0.8g 干沥青），中间靠 warn_gain
    拉开档位：
        WARN  = 1.5 × 舒适制动距离    该抬头看路、松油门
        DECEL = 1.0 × 舒适制动距离    现在不点刹就来不及了
        BRAKE = 1.0 × 全力制动距离    只剩全力刹这一条路
    阈值于是**自动随速度变化**：100km/h 对静止前车，v=27.8m/s，全力制动要
    48m + 反应 22m，警告自然落在 50m 以上；20km/h 时只有几米。不用人肉调常数。
    用户要的「百公里刹停 40 米，所以 20~30 米内必须已经警告」正好落在
    v≈10~14m/s（追近 36~50km/h）这一档：1.5×d_req(3.0) 给出 31~43m。

v 取什么：接近速度，不是自车速度
    单目视觉拿不到自车绝对车速（视频里没有 CAN/GPS；光流在高速下完全失效，
    旧版 ego_speed 常年 0.1km/h）。但追尾风险只取决于**接近速度** v_rel——
    前车同速时哪怕只隔 5 米也不会撞。所以 v = v_rel。
    （车距监控 HMW 才是用自车速度的，那是另一个功能，不在这里。）

v_rel 怎么求：距离序列的 Theil-Sen 稳健斜率
    为什么不用最小二乘：单帧框高抖 ±2px 在 40 米处等于 ±3m，最小二乘会被
    它整体带偏；而 Theil-Sen（所有点对斜率取中位数）允许近一半点对是噪声。
    再加两道“这不是抖动”的门：多数点对斜率为正、窗口内距离确实缩短了 3%。
"""

import numpy as np

STAGE_TEXT = {0: "SAFE", 1: "WARN", 2: "DECEL", 3: "BRAKE"}
STAGE_ACTION = {0: "keep", 1: "alert driver", 2: "slow down", 3: "hard brake"}

VEHICLE_LIKE = ("car", "truck", "bus", "motorcycle", "bicycle")


# ======================================================================
# 功能开关（宏）
#
#   ENABLE_SIDE_CROSS_WARN
#       邻道车压线告警：旁边的车在 15m 内、车身压住我方车道线
#       且持续超过 1s，就给一个 WARNING。
#
#   置 False 即整条链路关闭：不计算、不画框、不写日志、不占 CPU。
#   运行时也可用 `--no-side-warn` 临时关掉（不改代码）。
# ======================================================================
ENABLE_SIDE_CROSS_WARN = True


def x_at_y(line, y):
    """车道线 (x1,y1,x2,y2) 在给定 y 处的 x。"""
    if line is None:
        return None
    x1, y1, x2, y2 = float(line[0]), float(line[1]), float(line[2]), float(line[3])
    if abs(y2 - y1) < 1e-6:
        return None
    t = (y - y1) / (y2 - y1)
    return x1 + t * (x2 - x1)


FRESH_CONF = 0.2   # 低于此置信度的车道线视为"不可用"（可能是跨片段恢复出来的历史线）


def lane_overlap_ratio(bbox, lane, frame_w=1280, frame_h=720):
    """兼容接口：只返回横向重叠率，判据请看 lane_metrics()。"""
    return lane_metrics(bbox, lane, frame_w, frame_h)["overlap"]


def lane_metrics(bbox, lane, frame_w, frame_h):
    """目标相对本车道的**归一化横向偏移** lat，以及重叠率、当地车道宽。

    为什么不再用像素重叠率当判据
        重叠率是像素量：同一个 0.15 在近处是 10cm、在远处是 2m，阈值没有物理含义。
        更要命的是邻道车越靠近，框越宽，框底边越容易"伸"进本车道区域，
        于是**接近中的隔壁车道车会被判成本车道目标** —— 这就是用户报的误报。
        重叠率本身没错，错的是把它当"在不在我的行驶路径上"用。

    为什么用 lat = (目标中心 - 车道中心) / 该行车道宽
        在目标着地那一行 y 上，本车道宽度就是当地的尺子，透视被自动约掉：
            lat ≈ 0    → 正前方，我在它后面
            lat ≈ 0.5  → 中心正好压在车道线上（骑线）
            lat ≈ 1.0  → 隔壁车道正中
        阈值因此是物理的、可迁移的，而且不需要相机内参或外参标定。

    单侧丢线（虚线、阴影、夜间）
        不再拿历史老线硬凑（跨片段时那条线可能落在画面另一侧，完全错误），
        而是用「该侧边界 + 记忆车道宽 + 估计地平线」反推车道中心，
        且只对近场目标启用 —— 真正需要急刹的距离都在近场。

    返回 dict：valid / lat / overlap / width / center / y
    """
    out = {"valid": False, "lat": 0.0, "overlap": 0.0, "width": 0.0, "center": 0.0, "y": 0.0}
    if lane is None:
        return out

    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx = 0.5 * (x1 + x2)
    y = y2
    out["y"] = y

    left_fresh = lane.left_line is not None and lane.left_conf >= FRESH_CONF
    right_fresh = lane.right_line is not None and lane.right_conf >= FRESH_CONF
    lx = x_at_y(lane.left_line, y) if left_fresh else None
    rx = x_at_y(lane.right_line, y) if right_fresh else None

    if lx is not None and rx is not None:
        if rx < lx:
            lx, rx = rx, lx
        w = rx - lx
        if not (0.10 * frame_w <= w <= 1.30 * frame_w):
            return out          # 宽度不合常理：两侧多半不是同一条车道
        center = 0.5 * (lx + rx)
    else:
        # 单边界模式：只对近场启用，否则宽度外推误差过大
        if y < 0.62 * frame_h:
            return out
        w_bottom = float(lane.lane_width_px or 0.0)
        yv = float(lane.vanish_y or 0.0) or 0.46 * frame_h
        if w_bottom > 1.0:
            # 透视外推：车道宽随「距地平线的行数」线性变化
            w = w_bottom * (y - yv) / max(1.0, frame_h - yv)
        elif rx is not None and rx > 0.5 * frame_w:
            w = 2.0 * (rx - 0.5 * frame_w)      # 无测宽记忆：假设本车居中
        elif lx is not None and lx < 0.5 * frame_w:
            w = 2.0 * (0.5 * frame_w - lx)
        else:
            return out
        if not (0.06 * frame_w <= w <= 1.30 * frame_w):
            return out
        if rx is not None:
            center = rx - 0.5 * w
        elif lx is not None:
            center = lx + 0.5 * w
        else:
            return out
        lx, rx = center - 0.5 * w, center + 0.5 * w

    inter = min(x2, rx) - max(x1, lx)
    out.update(
        valid=True,
        lat=(cx - center) / w,
        overlap=float(max(0.0, inter) / max(1.0, x2 - x1)),
        width=w,
        center=center,
    )
    return out


class FCWConfig:
    def __init__(self):
        # —— 制动物理模型：决定"什么时候该喊" ——
        self.a_warn = 3.0          # 舒适减速度 m/s²（松油门+轻刹）
        self.a_brake = 8.0         # 全力制动 m/s²（干沥青 ≈0.8g）
        self.t_react = 0.8         # 驾驶员反应时间 s
        self.d_gap = 3.0           # 停住后要留的余量（含前车车长）m
        # 预警不等于"必须马上刹"，而是"该抬头看了"：给舒适制动距离留 1.5 倍余量。
        # 1.0 倍正好是"再晚一点就刹不住"的那种临界，驾驶员来不及反应。
        self.warn_gain = 1.5
        # 距离可信范围的上限：框高换算在 55m 外已经不可信（h<20px），
        # 所以门限允许放远，但不会远到 150m 去喊。
        self.warn_max_dist = 55.0
        self.decel_max_dist = 45.0
        self.brake_max_dist = 25.0

        # —— 接近速度估计 ——
        self.closing_window_s = 0.6    # 拟合窗口（越短越及时，但越容易被抖动带偏）
        self.closing_min_span_s = 0.30 # 窗口最短跨度（3 帧 YOLO）
        self.closing_min_mps = 1.2     # 低于此值视为"同速跟随"，不告警
        self.min_close_frac = 0.03     # 窗口内距离至少缩短 3% 才算真接近
        self.max_closing_mps = 55.0    # 物理上限（200km/h）
        self.closing_ema = 0.70        # 单帧抖动抑制

        # —— 本车道判定（归一化横向偏移，单位 = 该行车道宽）——
        # 0.50 = 目标中心还在车道内；0.62 = 中心刚越线但仍有大半车身在本车道（骑线）
        self.lat_in_lane = 0.50
        self.lat_keep = 0.62       # 已在告警中的 track 放宽（迟滞）
        self.lat_cut_in = 0.62     # 骑线容忍上限
        self.overlap_cut_in = 0.35  # 骑线还要求框底边确实与本车道有实质重叠

        # —— 邻道车压线告警（受 ENABLE_SIDE_CROSS_WARN 控制）——
        # 15 米内邻道车往我这条道蹭，哪怕还没进来也值得提醒；但压一下不算，要持续。
        self.side_dist_m = 15.0      # 只在 15 米内关心
        self.side_hold_s = 1.0       # 持续压线超过 1 秒才报
        self.side_overlap_in = 0.10  # 框底边侵入本车道 >=10% 才算"压"
        self.side_overlap_out = 0.04 # 退出滞回：掉到 4% 以下才解除，防抖
        self.side_lat_max = 0.95     # 中心最多允许在邻道（<1 个车道宽），更远不算压线
        # 压线判据完全依赖"车道线在哪"。单侧丢线时边界是靠记忆宽度重建的，
        # 在 3~4 米这种极近距离误差会被放大，画出穿过大车的假边界 → 假报警。
        # 所以这里比 FCW 更严格：两侧线都得是当前帧真检测到的。
        self.side_require_both_lines = True

        # —— 目标几何自检（专治"车道前方啥都没有却报减速"）——
        # 1) 框被画面左右边缘截断：框中心必然偏向画面内侧（真实车宽有一半在画面外），
        #    lat 被系统性低估，"旁边的车 / 护栏"看起来像"正前方"。只有几乎铺满
        #    本车道时才认。实测那条误报（护栏）是 lat=-0.48 / overlap=0.55。
        self.clip_overlap = 0.70
        self.clip_lat = 0.30
        # 2) 近场必须"盖住我的行驶中心线"：12 米内如果真撞得上，本车道中心线
        #    必然落在它的横向范围内；中心线在它旁边 → 它在隔壁车道，再近也撞不上。
        self.near_path_m = 12.0
        self.near_path_margin = 0.12

        # —— 状态机 ——
        self.escalate_frames = 6     # 升级确认（30fps 下 ≈0.2s，再慢就晚了）
        self.deescalate_frames = 30  # 降级确认（≈1s 迟滞，防止 HUD 闪烁 / Brake 中掉回 SAFE）
        self.small_box_ratio = 0.045  # 框高 < 画面高 4.5% 时只允许到 WARN（远且不可信）
        # 极近距离硬规则：框已经贴满画面时距离换算饱和、v_rel 也可能被噪声打回 0，
        # 只要还在接近就直接给 BRAKE（原来是唯一的救命判据，现在只是兜底）。
        self.hard_close_m = 8.0
        self.close_closing_mps = 1.5


def closing_mps(track, cfg):
    """由距离序列估计接近速度（m/s，正 = 在接近）。

    返回三种值，调用方必须区分：
        None → 证据不足（刚出现、窗口太短、框高被量化卡住）——保持上一次的估计
        0.0  → 明确没有接近（同速跟随、正在远离）
        >0   → 接近速度
    为什么不是"估不出来就返回 0"
        YOLO 的框高会被量化：17.8m 处连着一串 59px，距离序列看起来是平的，
        但实际仍在以 10m/s 逼近。这时返回 0 会让 HUD 显示 CLOSING 0km/h、
        门限塌回 0 米，状态机在 Brake 中途掉档。保持上一次估计才对。
    """
    hist = list(track.hist)
    if len(hist) < 3:
        return None

    t_now = hist[-1][0]
    win = [s for s in hist if t_now - s[0] <= cfg.closing_window_s]
    if len(win) < 3:
        return None

    span = win[-1][0] - win[0][0]
    if span < cfg.closing_min_span_s:
        return None

    ds = [s[2] for s in win]
    ts = [s[0] for s in win]

    # 明确在远离：距离变长超过 1%
    if ds[-1] - ds[0] > 0.01 * max(1.0, ds[0]):
        return 0.0
    # 窗口内缩短不足 3%：看不清，不是"没有接近"
    if ds[0] - ds[-1] < cfg.min_close_frac * max(1.0, ds[0]):
        return None

    v = _fit_slope(ts, ds)
    if v is None or v <= 0:
        return 0.0
    return min(v, cfg.max_closing_mps)


def _fit_slope(ts, ds):
    """对距离序列做一次「最小二乘 + 剔除最大残差点」的稳健线性拟合。

    为什么不用 Theil-Sen（所有点对斜率取中位数）
        框高来自 YOLO，是**量化**的：17.8m 处可能连着四帧都是 59px。
        这时绝大多数点对的斜率恰好是 0，中位数就返回 0——把一段真实的
        10m/s 接近判成"完全没动"，门限塌回 0 米，状态机在 Brake 中途掉档。
        最小二乘对"整体趋势"敏感，量化平台也能拟合出正确的斜率；
        再剔掉一个残差最大的点，单帧检测跳变（比如箱体突然多出 15px）也带不偏。
    """
    n = len(ts)
    if n < 3:
        return None
    t = np.asarray(ts, dtype=float)
    d = np.asarray(ds, dtype=float)
    t = t - t[0]

    def _lsq(tt, dd):
        A = np.vstack([tt, np.ones_like(tt)]).T
        coef, *_ = np.linalg.lstsq(A, dd, rcond=None)
        return coef

    coef = _lsq(t, d)
    if n >= 5:
        resid = np.abs(d - (coef[0] * t + coef[1]))
        k = int(np.argmax(resid))
        keep = np.ones(n, dtype=bool)
        keep[k] = False
        if keep.sum() >= 3:
            coef = _lsq(t[keep], d[keep])
    return -float(coef[0])      # d 随时间减小 → 正数表示在接近


def need_dist(v_mps, a_mps2, cfg):
    """以减速度 a 从 v 刹到 0 所需距离，含反应时间与停车余量。"""
    if v_mps <= 0:
        return 0.0
    return v_mps * cfg.t_react + v_mps * v_mps / (2.0 * a_mps2) + cfg.d_gap


class FCW:
    def __init__(self, cfg=None, side_enabled=None):
        self.cfg = cfg or FCWConfig()
        self.stage = 0
        self._up = 0
        self._down = 0
        self._v_ema = {}       # track_id -> 接近速度 EMA
        self._locked = set()   # 上一帧判定为"本车道"的 track_id，用于迟滞
        # 宏开关优先；调用方可以显式传 False 覆盖（--no-side-warn）
        self.side_enabled = (ENABLE_SIDE_CROSS_WARN if side_enabled is None
                             else bool(side_enabled) and ENABLE_SIDE_CROSS_WARN)
        self._side_since = {}  # track_id -> 开始压线的时刻
        self._last = None      # 上一帧的有效读数，用于漏检时保持 HUD 稳定

    # ------------------------------------------------------------------
    def _side_crossing(self, tracks, lane, frame_h, frame_w):
        """邻道车压线检测：谁在 15m 内、车身压进我车道、且已持续 >= 1s。

        为什么和 FCW 分成两条通道
            FCW 只回答"我正前方会不会撞"，目标必须 |lat| <= 0.5（中心在我车道内）。
            本功能回答的是"旁边那辆车正在往我这条道上蹭"：它的中心还在邻道
            （lat_in_lane < |lat| <= 0.95），所以必须靠「框底边侵入本车道多少」
            这个额外的几何量来判断。混进 FCW 状态机里会互相干扰——
            压线车一旦真的并进来，|lat| 会落到 0.5 以内，自动交给 FCW 的
            cut-in 分支，这里就该退出，不需要两套逻辑抢同一个告警位。
        """
        if not self.side_enabled:
            self._side_since.clear()
            return {"active": False}

        seen = set()
        best = None

        for t in tracks:
            if t.cls not in VEHICLE_LIKE:
                continue
            if self.cfg.side_require_both_lines:
                if lane.left_conf < FRESH_CONF or lane.right_conf < FRESH_CONF:
                    continue

            m = lane_metrics(t.bbox, lane, frame_w, frame_h)
            if not m["valid"]:
                continue

            tid = t.id
            lat_abs = abs(m["lat"])
            was = tid in self._side_since
            # 进入/退出用不同阈值，避免在边界上反复开关
            ov_min = self.cfg.side_overlap_out if was else self.cfg.side_overlap_in
            lat_max = self.cfg.side_lat_max + (0.08 if was else 0.0)

            pressing = (t.dist_m <= self.cfg.side_dist_m
                        and m["overlap"] >= ov_min
                        and self.cfg.lat_in_lane < lat_abs <= lat_max)
            if not pressing:
                continue

            seen.add(tid)
            ts = t.hist[-1][0] if t.hist else 0.0
            if not was:
                self._side_since[tid] = ts
            hold = max(0.0, ts - self._side_since[tid])

            cand = (hold, m["overlap"], tid, t, m)
            if best is None or cand[:2] > best[:2]:
                best = cand

        # 不再压线的 track 立刻清掉计时，避免"压一下也算"
        for tid in list(self._side_since):
            if tid not in seen:
                self._side_since.pop(tid, None)

        if best is None:
            return {"active": False}

        hold, ov, tid, t, m = best
        return {
            "active": hold >= self.cfg.side_hold_s,
            "track_id": tid,
            "hold_s": hold,
            "dist_m": t.dist_m,
            "overlap": ov,
            "lat": m["lat"],
        }

    # ------------------------------------------------------------------
    def _smooth_closing(self, tid, v_raw, ts):
        """同一 track 的接近速度做 EMA：单帧跳变不该让门限跳变。

        只在**拿到新检测**时才更新。evaluate() 是每视频帧调一次（30Hz），
        而 YOLO 每 3 帧才跑一次；如果按调用次数衰减，同一个样本会被反复
        "冲淡"，框高暂时持平 0.3 秒就会把 9m/s 的接近速度抹成 0，
        状态机随即掉回 SAFE，再重新升级——Brake 过程中闪一下 SAFE，最要命。
        """
        prev = self._v_ema.get(tid)
        if prev is not None and prev[1] == ts:
            return prev[0]

        pv = 0.0 if prev is None else prev[0]
        hold = 0 if prev is None else prev[2]

        if v_raw is None:
            # 证据不足：保持上一次的估计，但最多保持 3 个样本（≈0.3s）
            if prev is None:
                return 0.0
            hold += 1
            if hold > 3:
                self._v_ema.pop(tid, None)
                return 0.0
            self._v_ema[tid] = (pv, ts, hold)
            return pv

        if v_raw <= 0.0:
            v = pv * 0.85          # 约 0.4s 半衰
            if v < self.cfg.closing_min_mps:
                self._v_ema.pop(tid, None)
                return 0.0
        else:
            a = self.cfg.closing_ema
            v = v_raw if prev is None else a * v_raw + (1 - a) * pv
        self._v_ema[tid] = (v, ts, 0)
        return v

    def thresholds(self, v_mps):
        """当前接近速度下的三级触发距离（米）。HUD 和状态机共用同一套数。

            WARN  = 1.5 × 舒适制动距离    该抬头看路、松油门
            DECEL = 1.0 × 舒适制动距离    现在不点刹就来不及了
            BRAKE = 1.0 × 全力制动距离    只剩全力刹这一条路
        """
        cfg = self.cfg
        comfort = need_dist(v_mps, cfg.a_warn, cfg)
        full = need_dist(v_mps, cfg.a_brake, cfg)
        return {
            "warn": min(cfg.warn_gain * comfort, cfg.warn_max_dist),
            "decel": min(comfort, cfg.decel_max_dist),
            "brake": min(full, cfg.brake_max_dist),
        }

    def _pick_target(self, tracks, lane, frame_h, frame_w):
        """选最该关注的目标：**本车道内最近的那辆车**。

        为什么是"最近"而不是"最急"
            试过按紧迫度（d_req/d）排序，结果邻道车 lat 因为车道线抖动被算成
            +0.37（还在 0.5 门限内），它的接近速度 15m/s 远高于正前方 19m 处
            真实前车的 5m/s，于是 27 米外那辆邻道车把目标抢走，直接误报 BRAKE。
            物理上也不该按紧迫度选：同车道里 19m 有车，那么 27m 处就不可能有
            另一辆同车道的车（被挡住了），说明它本来就不是本车道目标。
            真前车永远是「本车道内最近的那辆」，这是 FCW 的通行做法。
        """
        best = None
        accepted = set()
        cfg = self.cfg

        for t in tracks:
            if t.cls not in VEHICLE_LIKE:
                continue

            m = lane_metrics(t.bbox, lane, frame_w, frame_h)
            if not m["valid"]:
                continue

            x1, y1, x2, y2 = [float(v) for v in t.bbox]
            lat_abs = abs(m["lat"])
            limit = cfg.lat_keep if t.id in self._locked else cfg.lat_in_lane

            in_lane = lat_abs <= limit
            if not in_lane:
                # 骑线/正在并线：中心已越线，但框底边仍有实质部分压在本车道内
                in_lane = (lat_abs <= cfg.lat_cut_in
                           and m["overlap"] >= cfg.overlap_cut_in)
            if not in_lane:
                continue

            # —— 自检 1：框被画面左右边缘截断 ——
            if x1 <= 2 or x2 >= frame_w - 3:
                if not (m["overlap"] >= cfg.clip_overlap
                        and lat_abs <= cfg.clip_lat):
                    continue

            # —— 自检 2：近场必须盖住我的行驶中心线 ——
            if t.dist_m <= cfg.near_path_m:
                pad = cfg.near_path_margin * m["width"]
                if not (x1 - pad <= m["center"] <= x2 + pad):
                    continue

            accepted.add(t.id)
            v = self._smooth_closing(t.id, closing_mps(t, cfg),
                                     t.hist[-1][0] if t.hist else 0.0)
            th = self.thresholds(v)
            # 距离用近 3 次检测的中位数，避免单帧框高抖动导致目标来回切
            hs = [d for _, _, d in list(t.hist)[-3:]] or [t.dist_m]
            d = float(np.median(hs))

            # 主键：更近的优先（0.5m 分辨率内再比紧迫度）
            key = (-round(d * 2.0), th["warn"] / max(0.1, d), -lat_abs)
            if best is None or key > best[0]:
                hh = [h for _, h, _ in t.hist]
                h_px = float(np.median(hh[-3:])) if hh else 0.0
                best = (key, t, m, v, th, h_px, d)

        self._locked = accepted
        # 清理已经消失的 track 的 EMA
        for tid in list(self._v_ema):
            if tid not in accepted:
                self._v_ema.pop(tid, None)
        return None if best is None else best[1:]

    # ------------------------------------------------------------------
    def evaluate(self, tracks, lane, frame_h, frame_w):
        picked = self._pick_target(tracks, lane, frame_h, frame_w)
        cfg = self.cfg

        info = {"track_id": -1, "overlap": 0.0, "lat": 0.0, "ttc": float("inf"),
                "closing_kmh": 0.0, "dist_m": float("inf"), "small": False,
                "v_rel": 0.0, "need_warn": 0.0, "need_decel": 0.0, "need_brake": 0.0}
        target = 0

        if picked is not None:
            t, m, v, th, h_px, d = picked
            small = h_px < cfg.small_box_ratio * max(1, frame_h)
            # TTC 只用于 HUD 展示（d/v）；判据本身用的是制动距离
            ttc = (d / v) if v > 0.3 else float("inf")

            info.update(track_id=t.id, overlap=m["overlap"], lat=m["lat"], ttc=ttc,
                        closing_kmh=v * 3.6, dist_m=d, small=small, v_rel=v,
                        need_warn=th["warn"], need_decel=th["decel"], need_brake=th["brake"])

            if v >= cfg.closing_min_mps:
                if d <= th["brake"]:
                    target = 3
                elif d <= th["decel"]:
                    target = 2
                elif d <= th["warn"]:
                    target = 1
                # 远距离小框只能提示，不允许直接下达减速/急刹
                if small and target > 2:
                    target = 2

            # 兜底：贴脸且仍在接近（距离换算此时已饱和，只能靠几何硬判）
            if (d <= cfg.hard_close_m and abs(m["lat"]) <= cfg.lat_in_lane
                    and v >= cfg.close_closing_mps):
                target = 3

            self._last = dict(info)
        elif self.stage > 0 and self._last is not None:
            # 目标被漏检 1~3 次（YOLO 跳帧）时不要立刻把 HUD 打回 -1 / inf：
            # 距离读数、进度条、横幅会一起闪。沿用上一帧读数，但不再升级——
            # 升级必须有当帧证据。
            info = dict(self._last)

        # 迟滞：升级快、降级慢，避免一帧一变在 HUD 上闪
        if target > self.stage:
            self._up += 1
            self._down = 0
            if self._up >= cfg.escalate_frames:
                self.stage = target
                self._up = 0
        elif target < self.stage:
            self._down += 1
            self._up = 0
            if self._down >= cfg.deescalate_frames:
                self.stage = target
                self._down = 0
        else:
            self._up = 0
            self._down = 0

        info["stage"] = self.stage
        info["text"] = STAGE_TEXT[self.stage]
        info["action"] = STAGE_ACTION[self.stage]
        info["side"] = self._side_crossing(tracks, lane, frame_h, frame_w)
        return info
