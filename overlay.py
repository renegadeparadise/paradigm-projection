import cv2
import numpy as np

GREEN = (0, 255, 0)

# 叠加层全分辨率绘制——半分辨率放大会出现像素台阶，轨迹边缘不柔。
_SCALE = 1.0

# 轨迹插值步长（全分辨率像素）。采样点稀疏（60Hz），样条插值补齐为密集平滑路径。
_STEP = 3.0

# 彗星式轨迹（对照官方样式取色与剖面）：
# 亮度画布单通道（颜色恒定，内存/算力省 3 倍），最终合成时才上色；
# 宽度随亮度收窄、尾端收敛成笔尖尖点；外晕双层派生（贴身柔光 +
# 大范围环境辉光）；头部白热光球（叠加饱和到纯白）+ 独立大光晕。
_RAD_MIN = 0.8         # 尾端内芯半径（全分辨率像素，笔尖收敛近 0）
_RAD_MAX = 7.0         # 头部后方内芯半径（随亮度 b 线性插值收窄）
_HEAD_RAD = 20         # 头部光球半径（明显粗于身体）
_HEAD_HALO_RAD = 52    # 头部独立大光晕半径
_GLOW_SIGMA = 3.0      # 贴身柔光模糊半径（半分辨率下 ≈ 全分辨率 6px）
_GLOW_WIDE_W = 0.55    # 环境辉光相对强度（1/16 降采样天然宽模糊，免大核高斯）
_CORE_COLOR = (120.0, 250.0, 165.0)   # BGR 亮绿（官方色，不是白）
# 上色 LUT：基本线性保持亮绿；仅最顶端（>235）轻微提白一点，
# 让头部光球与身后轨迹有可辨的亮度层次，但绝不烧成白色
_LUTS = []


def _build_luts(color, brightness=1.0):
    luts = []
    ramp = np.arange(256)
    for c in color:
        base = ramp * (c / 255.0)
        boost = np.clip((ramp - 235) / 20.0, 0.0, 1.0) * (255.0 - c) * 0.5
        luts.append(np.clip((base + boost) * brightness, 0, 255).astype(np.uint8))
    return luts


_LUTS = _build_luts(_CORE_COLOR)


def configure(size=None, brightness=None, color=None):
    """运行时调整轨迹样式（config.json / 命令行）。
    size: 整体尺寸倍率（宽度、头部、光晕、辉光范围同步缩放）；
    brightness: 整体亮度倍率；color: (B,G,R) 轨迹主色。"""
    global _RAD_MIN, _RAD_MAX, _HEAD_RAD, _HEAD_HALO_RAD
    global _GLOW_SIGMA, _BBOX_MARGIN, _CORE_COLOR, _LUTS
    if color is not None:
        _CORE_COLOR = tuple(float(c) for c in color)
    if size is not None:
        _RAD_MIN = 0.8 * size
        _RAD_MAX = 7.0 * size
        _HEAD_RAD = int(20 * size)
        _HEAD_HALO_RAD = int(52 * size)
        _GLOW_SIGMA = 3.0 * size
        _BBOX_MARGIN = int(96 * size)
    _LUTS = _build_luts(_CORE_COLOR, brightness or 1.0)
    _stamp_cache.clear()

# 重活只落在轨迹包围盒（bbox）内：uint8 单通道画布 + ROI 衰减/模糊/混合。
# bbox 由盖章时增量扩张，每 15 帧用降采样收缩校准一次。
_BBOX_MARGIN = 96      # bbox 外扩（覆盖贴身柔光 + 环境辉光可见范围）
_BBOX_RECAL_EVERY = 15

# 持久累积画布（跨帧保留——复用先前轨迹，每帧只增量盖章 + 线性衰减）。
_canvas = {}   # key=(w,h) -> {"core": u8 gray, "empty", "bbox", "last_splat", "frame_i"}
_states = {}   # tid -> {"last_t": float, "last_xy": (x,y), "b": float}
_last_now = None
_stamp_cache = {}


def _get_canvas(w, h):
    key = (w, h)
    cv = _canvas.get(key)
    if cv is None:
        _canvas.clear()
        cv = {"core": np.zeros((h, w), dtype=np.uint8),
              "empty": True, "bbox": None, "last_splat": 0.0,
              "frame_i": 0}
        _canvas[key] = cv
    return cv


def _make_stamp(rad, peak=255.0):
    """预生成内芯剖面图章（uint8 单通道）：中心平坦全亮、边缘快速收敛。"""
    key = (rad, peak)
    s = _stamp_cache.get(key)
    if s is not None:
        return s
    ri = int(np.ceil(rad))
    yy, xx = np.meshgrid(np.arange(-ri, ri + 1), np.arange(-ri, ri + 1))
    d2 = (xx * xx + yy * yy) / float(rad * rad)
    prof = np.clip(1.35 * (1.0 - d2 * d2), 0.0, 1.0) ** 1.2
    s = np.clip(prof * peak, 0, 255).astype(np.uint8)
    _stamp_cache[key] = s
    return s


def _make_halo_stamp(rad, peak=140.0):
    """头部大光晕：宽域低峰值平滑剖面，边缘精确归零（无截断边界）。"""
    key = (rad, peak, "halo")
    s = _stamp_cache.get(key)
    if s is None:
        ri = int(np.ceil(rad))
        yy, xx = np.meshgrid(np.arange(-ri, ri + 1), np.arange(-ri, ri + 1))
        d2 = (xx * xx + yy * yy) / float(rad * rad)
        prof = np.clip(np.exp(-d2 * 2.5) - np.exp(-2.5), 0.0, None)
        prof /= prof.max()
        s = np.clip(prof * peak, 0, 255).astype(np.uint8)
        _stamp_cache[key] = s
    return s


def _splat_batch(acc, xs, ys, bs, stamp):
    """批量盖章：ROI maximum 累积（并集），相邻图章不互相覆盖变暗。
    bs 为每章亮度系数（0..1）——段内斜坡用。"""
    H, W = acc.shape[:2]
    rad = stamp.shape[0] // 2
    for k in range(len(xs)):
        cx = int(xs[k])
        cy = int(ys[k])
        x0 = max(0, cx - rad)
        x1 = min(W, cx + rad + 1)
        y0 = max(0, cy - rad)
        y1 = min(H, cy + rad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        s = stamp[y0 - (cy - rad):y0 - (cy - rad) + (y1 - y0),
                  x0 - (cx - rad):x0 - (cx - rad) + (x1 - x0)]
        b = bs[k]
        if b < 0.999:
            s = (s * b).astype(np.uint8)
        np.maximum(acc[y0:y1, x0:x1], s, out=acc[y0:y1, x0:x1])


def _add_splat(acc, xs, ys, stamp):
    """叠加盖章（uint8 饱和加）：头部光球亮过轨迹本体用。"""
    H, W = acc.shape[:2]
    rad = stamp.shape[0] // 2
    for k in range(len(xs)):
        cx = int(xs[k])
        cy = int(ys[k])
        x0 = max(0, cx - rad)
        x1 = min(W, cx + rad + 1)
        y0 = max(0, cy - rad)
        y1 = min(H, cy + rad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        s = stamp[y0 - (cy - rad):y0 - (cy - rad) + (y1 - y0),
                  x0 - (cx - rad):x0 - (cx - rad) + (x1 - x0)]
        acc[y0:y1, x0:x1] = cv2.add(acc[y0:y1, x0:x1], s)


def _resample_chain(chain, cap=600):
    """把稀疏采样链插值为密集平滑路径（Catmull-Rom 样条）。
    两点链（每帧最常见情况）直接线性插值——无端点曲率信息，
    样条无意义且更快。"""
    n = len(chain)
    if n < 2:
        return chain
    if n == 2:
        (t0, x0, y0), (t1, x1, y1) = chain
        dist = max(abs(x1 - x0), abs(y1 - y0))
        m = max(1, int(dist / _STEP))
        return [(t0 + (t1 - t0) * j / m, x0 + (x1 - x0) * j / m,
                 y0 + (y1 - y0) * j / m) for j in range(m + 1)]
    # 1) 细参数采样样条折线
    fine = []
    for i in range(1, n):
        t0, x0, y0 = chain[i - 1]
        t1, x1, y1 = chain[i]
        _, px0, py0 = chain[max(0, i - 2)]
        _, px3, py3 = chain[min(n - 1, i + 1)]
        m = max(4, int(max(abs(x1 - x0), abs(y1 - y0)) / (_STEP * 0.5)))
        ax = -px0 + x1
        bx = 2 * px0 - 5 * x0 + 4 * x1 - px3
        cx = -px0 + 3 * x0 - 3 * x1 + px3
        ay = -py0 + y1
        by = 2 * py0 - 5 * y0 + 4 * y1 - py3
        cy = -py0 + 3 * y0 - 3 * y1 + py3
        for j in range(m):
            u = (j + 1) / m
            u2 = u * u
            u3 = u2 * u
            fine.append((t0 + (t1 - t0) * u,
                         0.5 * (2 * x0 + ax * u + bx * u2 + cx * u3),
                         0.5 * (2 * y0 + ay * u + by * u2 + cy * u3)))
    # 2) 按弧长均匀重采样到 _STEP 间距
    out = [chain[0]]
    acc_d = 0.0
    lx, ly = chain[0][1], chain[0][2]
    for pt in fine:
        d = ((pt[1] - lx) ** 2 + (pt[2] - ly) ** 2) ** 0.5
        acc_d += d
        lx, ly = pt[1], pt[2]
        if acc_d >= _STEP:
            out.append(pt)
            acc_d = 0.0
        if len(out) >= cap:
            break
    if out[-1] != chain[-1]:
        out.append(chain[-1])
    return out


def _release_stamp(core, cv, hx, hy, now, W, H):
    """松手球：头部光球+光晕一次性盖进持久画布，随轨迹线性淡出。"""
    _splat_batch(core, [hx], [hy], [1.0], _make_halo_stamp(_HEAD_HALO_RAD))
    _splat_batch(core, [hx], [hy], [1.0], _make_stamp(_HEAD_RAD))
    cv["bbox"] = _bbox_union(cv["bbox"],
                             hx - _HEAD_HALO_RAD - 2, hy - _HEAD_HALO_RAD - 2,
                             hx + _HEAD_HALO_RAD + 3, hy + _HEAD_HALO_RAD + 3,
                             W, H)
    cv["empty"] = False
    cv["last_splat"] = now


def gpu_available():
    return cv2.ocl.useOpenCL()


def _decay(cv, s):
    """线性（减法）衰减：单通道画布减 255*s——亮度随时间严格线性降到 0，
    轨迹尾端随距离线性变淡，且软剖面边缘先跌破阈值 -> 宽度同步收窄。"""
    core = cv["core"]
    if s >= 0.999:
        core[:] = 0
        cv["empty"] = True
        cv["bbox"] = None
        return
    d = min(255, int(round(255 * s)))
    bb = cv["bbox"]
    if bb is None:
        cv2.subtract(core, d, dst=core)
    else:
        x0, y0, x1, y1 = bb
        cv2.subtract(core[y0:y1, x0:x1], d, dst=core[y0:y1, x0:x1])


def _bbox_union(bb, x0, y0, x1, y1, W, H):
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(W, x1); y1 = min(H, y1)
    if bb is None:
        return [x0, y0, x1, y1]
    bb[0] = min(bb[0], x0); bb[1] = min(bb[1], y0)
    bb[2] = max(bb[2], x1); bb[3] = max(bb[3], y1)
    return bb


def _bbox_recal(cv, W, H):
    """降采样求非零包围盒（AREA 平均保留细线），收缩 bbox。"""
    small = cv2.resize(cv["core"], (max(1, W // 4), max(1, H // 4)),
                       interpolation=cv2.INTER_AREA)
    nz = cv2.findNonZero(cv2.threshold(small, 3, 255,
                                       cv2.THRESH_BINARY)[1])
    if nz is None:
        cv["bbox"] = None
        cv["empty"] = True
        return
    x, y, w, h = cv2.boundingRect(nz)
    cv["bbox"] = [x * 4, y * 4, min(W, (x + w) * 4 + 4),
                  min(H, (y + h) * 4 + 4)]


def draw_touch_overlay(frame, touches, now, trail_seconds, sx=1.0, sy=1.0,
                       ripple_seconds=0.12):
    """持久累积画布的触摸指示（复用先前轨迹，增量绘制）。

    1) 平滑连线：新增采样点经 Catmull-Rom 样条补齐为密集路径；
    2) 内芯一整条、随距离线性衰减：画布每帧做减法衰减；新增段按
       弧长从"接缝处衰减后亮度"线性坡到头部全亮——接缝两侧亮度相等，
       无一节一节的色条；宽度随亮度收窄成笔尖；外晕双层派生；
    3) 画布跨帧保留：每帧只做 衰减 + 新增段盖章 + bbox 内合成，不重算。
    ripple_seconds 保留兼容，未使用。
    """
    global _last_now
    h, w = frame.shape[:2]
    hsx, hsy = sx * _SCALE, sy * _SCALE
    cv = _get_canvas(w, h)
    W, H = w, h
    core = cv["core"]

    # 每帧线性衰减量：trail_seconds 内从全亮降到 0
    s = 0.0
    if _last_now is not None and trail_seconds > 0:
        dt = max(0.0, min(0.2, now - _last_now))
        s = dt / trail_seconds
        if not cv["empty"] and s > 0.0:
            _decay(cv, s)
    _last_now = now

    # 汇总全部手指的图章作业（按量化半径分桶——宽度随亮度收窄的锥形带）
    jobs = {}
    live = set()
    heads = []
    for t in touches:
        tid = t["tid"]
        live.add(tid)
        st = _states.get(tid)
        pts = t["points"]
        if st is None and not t["active"]:
            # 已结算的松手帧：snapshot 在 ripple 窗口内仍携带该手指的轨迹
            # 尾巴，若照常重画会把尾端反复刷回全亮、对抗线性衰减——跳过
            continue
        if st is None:
            chain = [(p[0], p[1] * hsx, p[2] * hsy) for p in pts]
            b0 = 0.0
        else:
            chain = [(st["last_t"], st["last_xy"][0], st["last_xy"][1])]
            chain += [(p[0], p[1] * hsx, p[2] * hsy) for p in pts
                      if p[0] > st["last_t"]]
            # 接缝处亮度：上一帧头部盖章亮度经本帧衰减后的值
            b0 = max(0.0, st["b"] - s)
        if not chain:
            continue
        path = _resample_chain(chain)
        start = 1 if st is not None and len(path) > 1 else 0
        # 弧长斜坡：接缝 b0 -> 头部 1.0，线性过渡，消除节缝
        arc = [0.0]
        for i in range(1, len(path)):
            arc.append(arc[-1] + ((path[i][1] - path[i - 1][1]) ** 2 +
                                  (path[i][2] - path[i - 1][2]) ** 2) ** 0.5)
        total = arc[-1] if arc[-1] > 1e-6 else 1.0
        n_new = len(path) - start
        if n_new > 0:
            max_rq = 0.0
            for i in range(start, len(path)):
                b = b0 + (1.0 - b0) * (arc[i] / total)
                rad = _RAD_MIN + (_RAD_MAX - _RAD_MIN) * b
                rq = round(rad * 2) / 2.0
                if rq > max_rq:
                    max_rq = rq
                bucket = jobs.get(rq)
                if bucket is None:
                    bucket = jobs[rq] = ([], [], [], _make_stamp(rq))
                bucket[0].append(path[i][1])
                bucket[1].append(path[i][2])
                bucket[2].append(b)
            m = int(np.ceil(max_rq)) + 1
            seg = path[start:]
            cv["bbox"] = _bbox_union(
                cv["bbox"],
                int(min(p[1] for p in seg)) - m,
                int(min(p[2] for p in seg)) - m,
                int(max(p[1] for p in seg)) + m + 1,
                int(max(p[2] for p in seg)) + m + 1, W, H)
        last = chain[-1]
        _states[tid] = {"last_t": last[0], "last_xy": (last[1], last[2]),
                        "b": 1.0}
        # 头部：按住时光球（瞬态层，不进累积画布——否则旧头部衰减留鼓包）；
        # 松手立刻把光球+光晕盖进持久画布，随轨迹线性淡出。一次按下-松开
        # 只盖一次：以"本帧开始时是否有该手指状态"为准（state 在本帧上面
        # 刚被刷新过，必须用进入分支前取的 st 判断），盖完即弹出状态，
        # 后续 lingering 帧被上面的 guard 跳过——不依赖冷却时间，
        # 音游里同 tid 快速连点的第二次松手也能正常盖球。
        if t["active"]:
            heads.append((int(last[1]), int(last[2])))
        elif st is not None:
            _states.pop(tid, None)
            _release_stamp(core, cv, int(last[1]), int(last[2]), now, W, H)

    # 从列表里彻底消失的手指（没收到 active=False 就断了的情况）：
    # 同样立刻盖松手球（state 已随上面分支弹出，不会重复盖）
    for tid in list(_states):
        if tid not in live:
            st = _states.pop(tid)
            _release_stamp(core, cv, int(st["last_xy"][0]),
                           int(st["last_xy"][1]), now, W, H)

    # 批量盖章：整帧一次成型（分桶并集，相邻章不互相覆盖变暗）
    had_splat = False
    for xs, ys, bs, stamp in jobs.values():
        _splat_batch(core, xs, ys, bs, stamp)
        had_splat = True
    if had_splat:
        cv["empty"] = False
        cv["last_splat"] = now

    # 超过 trail 时长没有任何新盖章 -> 画布必然已衰减干净
    if not cv["empty"] and trail_seconds > 0 and \
            now - cv["last_splat"] > trail_seconds + 0.05:
        cv["empty"] = True
        cv["bbox"] = None

    # 周期性收缩 bbox（衰减让旧区域归零后不必再处理）
    cv["frame_i"] += 1
    if not cv["empty"] and cv["frame_i"] % _BBOX_RECAL_EVERY == 0:
        _bbox_recal(cv, W, H)

    if cv["empty"] and not heads:
        return frame
    return _blend(frame, cv, heads)


def _blend(frame, cv, heads):
    """bbox 内合成：内芯（含头部光球+光晕） + 双层柔光 -> 上色 -> 加回原图。"""
    H, W = frame.shape[:2]
    core = cv["core"]
    bb = cv["bbox"]
    for hx, hy in heads:
        bb = _bbox_union(bb, hx - _HEAD_HALO_RAD - 2, hy - _HEAD_HALO_RAD - 2,
                         hx + _HEAD_HALO_RAD + 3, hy + _HEAD_HALO_RAD + 3,
                         W, H)
    if bb is None:
        return frame
    x0 = max(0, bb[0] - _BBOX_MARGIN)
    y0 = max(0, bb[1] - _BBOX_MARGIN)
    x1 = min(W, bb[2] + _BBOX_MARGIN)
    y1 = min(H, bb[3] + _BBOX_MARGIN)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return frame

    roi = core[y0:y1, x0:x1].copy()
    if heads:
        # 头部盖进 ROI 副本（瞬态，不污染持久画布）：
        # 光晕并集 + 光球叠加（灰度顶到 255，经白热 LUT 弯曲成纯亮）
        hx = [p[0] - x0 for p in heads]
        hy = [p[1] - y0 for p in heads]
        n1 = [1.0] * len(heads)
        _splat_batch(roi, hx, hy, n1, _make_halo_stamp(_HEAD_HALO_RAD))
        _add_splat(roi, hx, hy, _make_stamp(_HEAD_RAD))

    # 灰度合并（内芯 + 柔光）后一次 LUT 上色加回——LUT 高亮段向白热弯曲
    roi = cv2.add(roi, _glow_from_core(roi))
    lay = cv2.merge([cv2.LUT(roi, lut) for lut in _LUTS])
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], lay)
    return frame


def _glow_from_core(gray):
    """双层柔光（单通道小尺寸处理再放大，形状跟随内芯，柔和无台阶）：
    贴身层 = 半分辨率高斯模糊；环境层 = 1/16 降采样（AREA 平均即宽域
    模糊，免大核高斯）。两层在半分辨率合成后一次放大。"""
    h, w = gray.shape[:2]
    hw, hh = max(1, w // 2), max(1, h // 2)
    t = cv2.resize(gray, (hw, hh), interpolation=cv2.INTER_AREA)
    t = cv2.GaussianBlur(t, (0, 0), _GLOW_SIGMA)
    q = cv2.resize(gray, (max(1, w // 16), max(1, h // 16)),
                   interpolation=cv2.INTER_AREA)
    q = cv2.resize(q, (hw, hh), interpolation=cv2.INTER_LINEAR)
    glow = cv2.addWeighted(t, 1.0, q, _GLOW_WIDE_W, 0)
    return cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)


def draw_hud(frame, lines, color=(0, 255, 0)):
    y = 28
    for line in lines:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 1, cv2.LINE_AA)
        y += 26
    return frame
