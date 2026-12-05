# -*- coding: utf-8 -*-
"""AI 补帧（RIFE ncnn-Vulkan，独立进程隔离）：采集缺口的中间帧合成。

原理：缓冲模式下每帧在采集后 buffer 秒才上屏——缺口出现时，缺口后面
的帧已在队列里。在它们上屏之前，用缺口前后两帧经 RIFE 按理想时刻
直接插出中间帧（timestep 任意），塞回队列。赶不上就退回主循环的
“定格+活轨迹”，无风险。

必须跑在独立进程：SWIG 扩展推理时持有 GIL，同进程调用会把到点放送的
主循环冻结数百毫秒（画面表现为卡一下然后连播——忽快忽慢）。

依赖：pip 包 rife-ncnn-vulkan-python-tntwise（ncnn/Vulkan，核显可跑）
+ tools/rife_models/rife-v4.6/ 模型目录。
"""

import multiprocessing as mp
import os
import threading
import time

# 缺口判定：相邻帧 PTS 差超过此值视为缺帧。
# 90Hz 屏采 60fps 的正常节拍是 11/22ms 交替；漏一个采集槽 = 33.3ms，
# 阈值必须落在 (22.2, 33.3) 之间——之前定 34ms 恰好把最常见的
# "漏一拍"全部漏检，只有更严重的中断才会触发补帧
GAP_MIN_S = 0.026
# 超过此时长的缺口不补（内容变化太大，插值必糊）——交给定格兜底
GAP_MAX_S = 0.50
# 单缺口最多补几帧（长缺口用半分辨率推理，核显每次 ~40-60ms，缓冲期 3s 内算完）
MAX_FILL = 10
# 短缺口（<=3 帧）全分辨率推理保画质；长缺口半分辨率换速度（补的是
# 本来要定格的帧，稍糊远好于冻结）
FULL_RES_MAX_K = 3


def _rife_worker(conn, model_dir):
    """子进程：加载 RIFE 模型，循环收 (img_a, img_b, [时刻...], scale) 返回合成帧。"""
    try:
        import cv2
        from rife_ncnn_vulkan_python import Rife
        rife = Rife(gpuid=0, model=os.path.abspath(model_dir), num_threads=2)
        conn.send(("ready", None))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            img_a, img_b, fracs, scale = msg
            if scale > 1:
                h, w = img_a.shape[:2]
                sw, sh = w // scale, h // scale
                a = cv2.resize(img_a, (sw, sh), interpolation=cv2.INTER_AREA)
                b = cv2.resize(img_b, (sw, sh), interpolation=cv2.INTER_AREA)
                outs = [cv2.resize(rife.process_cv2(a, b, f), (w, h),
                                   interpolation=cv2.INTER_LINEAR)
                        for f in fracs]
            else:
                outs = [rife.process_cv2(img_a, img_b, f) for f in fracs]
            conn.send(("ok", outs))
    except Exception as e:
        try:
            conn.send(("error", str(e)))
        except Exception:
            pass


class GapFiller(threading.Thread):
    """后台线程：扫描缓冲队列尾部，发现缺口就交给 RIFE 子进程补帧塞回。"""

    def __init__(self, cap, model_dir, fps=60):
        super().__init__(daemon=True)
        self.cap = cap
        self.model_dir = model_dir
        self.fps = fps
        self.filled = 0        # 已塞回的合成帧总数（统计）
        self.too_late = 0      # 算完时已错过上屏时刻的次数
        self.init_error = None
        self._dead = False     # 子进程推理出错后封禁：不再向死管道发数据
        self._seen = set()     # 已处理缺口的左端 seq
        self._stop = threading.Event()
        self._proc = None
        self._conn = None
        self._ready = False

    def stop(self):
        self._stop.set()
        try:
            if self._conn is not None:
                self._conn.send(None)   # 通知子进程退出循环
        except Exception:
            pass
        if self._proc is not None:
            try:
                self._proc.join(timeout=3)
            except Exception:
                pass
            if self._proc.is_alive():
                try:
                    self._proc.terminate()   #  graceful 失败再强杀
                except Exception:
                    pass

    def _ensure_proc(self):
        if self._ready:
            return True
        if self._proc is None:
            self._conn, child = mp.Pipe()
            self._proc = mp.Process(target=_rife_worker,
                                    args=(child, self.model_dir), daemon=True)
            self._proc.start()
        if self._conn.poll(0):
            tag, payload = self._conn.recv()
            if tag == "ready":
                self._ready = True
            else:
                self.init_error = payload
                self._dead = True      # 模型加载失败：不再重试
        return self._ready

    def run(self):
        while not self._stop.is_set():
            try:
                self._scan_once()
            except Exception:
                pass
            self._stop.wait(0.05)

    def _scan_once(self):
        cap = self.cap
        if self._dead:
            self._stop.wait(1.0)
            return
        if not self._ensure_proc():
            self._stop.wait(1.0)
            return
        # seq 单调递增且只扫尾部，旧的不会再出现：定期清空防缓慢泄漏
        if len(self._seen) > 20000:
            self._seen.clear()
        with cap._cond:
            q = list(cap._queue)
        if len(q) < 2:
            return
        # 扫整条队列（几百项比较，开销可忽略）：越靠尾部离上屏越远，
        # 补帧时间越充裕；队首附近的缺口若还没处理也已临近死线
        tail = q[-240:]
        for (seq_a, ts_a, img_a), (seq_b, ts_b, img_b) in zip(tail, tail[1:]):
            gap = ts_b - ts_a
            if not (GAP_MIN_S < gap < GAP_MAX_S) or seq_a in self._seen:
                continue
            self._seen.add(seq_a)
            k = int(round(gap * self.fps)) - 1
            # 算力配额：单进程推理吞吐有限，目标有效 ~30fps（每缺口 1-3 帧），
            # 持续断流时保证每次补帧都赶得上死线，而不是补一堆全迟到
            # （round 而非 int：0.1*30=2.9999… 被 int 截断会少补一帧）
            k = min(MAX_FILL, k, max(1, int(round(gap * 30))))
            if k < 1:
                continue
            # 上屏死线：左端帧的放送时刻；算完必须早于此
            deadline = ts_a + cap.buffer_s
            self._fill(seq_a, ts_a, img_a, ts_b, img_b, k, deadline)

    def _fill(self, seq_a, ts_a, img_a, ts_b, img_b, k, deadline):
        fracs = [i / (k + 1) for i in range(1, k + 1)]  # 理想相对时刻
        scale = 1 if k <= FULL_RES_MAX_K else 2
        try:
            self._conn.send((img_a, img_b, fracs, scale))
        except (BrokenPipeError, OSError):
            # 子进程已死（推理异常退出）：封禁补帧，别每 50ms 向死管道发数据
            self._dead = True
            self.init_error = "RIFE 子进程连接中断"
            return
        # 死线前等结果；子进程推理期间主循环完全不受影响（GIL 隔离）
        while time.time() < deadline:
            if self._conn.poll(0.05):
                tag, outs = self._conn.recv()
                if tag != "ok":
                    self.init_error = outs
                    self._dead = True
                    return
                break
        else:
            self.too_late += 1
            return
        if time.time() > deadline:
            self.too_late += 1
            return
        frames = [(ts_a + (ts_b - ts_a) * f, img) for f, img in zip(fracs, outs)]
        with self.cap._cond:
            # 找到左端帧的位置插到其后；已被消费（太晚）则丢弃
            for idx, (seq, ts, _) in enumerate(self.cap._queue):
                if seq == seq_a:
                    for off, (ts, img) in enumerate(frames, 1):
                        self.cap._queue.insert(idx + off, (seq_a, ts, img))
                    self.filled += len(frames)
                    break
            else:
                self.too_late += 1


def find_model(model_dir=None):
    """定位 RIFE 模型目录；找不到返回 None。"""
    if model_dir and os.path.isdir(model_dir):
        return model_dir
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "tools", "rife_models", "rife-v4.6")
    if os.path.isdir(cand) and any(f.endswith(".param") for f in os.listdir(cand)):
        return cand
    return None
