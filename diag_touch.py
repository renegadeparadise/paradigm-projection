# -*- coding: utf-8 -*-
"""被动诊断：真实手指触摸 -> 画面响应 的端到端延迟。

绝不向设备发送任何输入命令（不用 input tap/swipe），只读取：
  - getevent 真实触摸事件（内核时间戳）
  - scrcpy 视频帧（到达时间 / 采集时间 / 帧间 diff）

用法：运行后，用手指在屏幕上点击/滑动（可在游戏里正常打歌），
每次动作间隔约 2 秒，持续 20 秒后自动输出统计。
"""
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, ".")
import adbtool
from scrcpy_client import ScrcpyClient
from touchcap import TouchListener, TouchMapper, TouchStore

adb = adbtool.find_adb(None)
dev = adbtool.list_devices(adb)[0]
nat_w, nat_h = adbtool.screen_size(adb, dev)
tp, rmx, rmy = adbtool.detect_touchscreen(adb, dev)
rot = adbtool.rotation(adb, dev) or 0
print(f"[diag] 设备 {dev} {nat_w}x{nat_h} rot={rot}")

touch_events = deque(maxlen=4000)  # (t_wall, x, y)

class LogStore(TouchStore):
    def move(self, tid, x, y, t=None):
        super().move(tid, x, y, t)
        touch_events.append((time.time() if t is None else t, x, y))

store = LogStore()
mapper = TouchMapper(nat_w, nat_h, rmx, rmy, rotation_fn=lambda: rot)
listener = TouchListener(adb, dev, tp, rmx, rmy, store, mapper)
listener.start()

cap = ScrcpyClient(adb, dev, "tools/scrcpy-server.jar",
                   max_size=1280, max_fps=60, bitrate=8_000_000, audio=False)
cap.start()
t0 = time.time()
while time.time() - t0 < 12:
    f, ts, seq = cap.latest
    if f is not None:
        break
    time.sleep(0.05)
else:
    listener.stop()
    raise SystemExit("[diag] scrcpy 无画面: " + str(cap.last_error))
print(f"[diag] 画面已连接 {cap.size}")
print("[diag] 开始采集 25 秒：请用手指在屏幕上做几次点击/滑动（间隔约 2 秒）...")

frames = deque(maxlen=6000)  # (arrival, frame_ts, diff)
seq = -1
prev = None
end = time.time() + 25
while time.time() < end:
    f, ts, s = cap.wait_frame(seq, 0.5)
    if s == seq or f is None:
        continue
    seq = s
    small = cv2.resize(f, (192, 120), interpolation=cv2.INTER_AREA)
    d = None
    if prev is not None:
        d = float(np.mean(np.abs(small.astype(np.float32) - prev.astype(np.float32))))
    frames.append((time.time(), ts if ts else time.time(), d))
    prev = small

listener.stop()
cap.stop()

recs = list(frames)
ages = [(a - f) * 1000 for a, f, _ in recs if f]
diffs = np.array([d for _, _, d in recs if d is not None])
base = float(np.median(diffs)) if diffs.size else 0.0
thresh = max(2.0, base + 1.5)

# 触摸事件聚类：间隔 >1.2s 视为新动作
evs = sorted(touch_events)
clusters = []
cur = []
for e in evs:
    if cur and e[0] - cur[-1][0] > 1.2:
        clusters.append(cur)
        cur = []
    cur.append(e)
if cur:
    clusters.append(cur)

print(f"\n[diag] 采集 {len(recs)} 帧 fps={len(recs)/25:.0f}，"
      f"帧age 中位={np.median(ages):.0f} p95={np.percentile(ages,95):.0f} max={max(ages):.0f} ms")
print(f"[diag] 检测到 {len(clusters)} 次触摸动作，diff 基线={base:.2f} 阈值={thresh:.2f}")

lats = []
for i, cl in enumerate(clusters):
    t_touch = cl[0][0]
    t_change = None
    for arr, fts, d in recs:
        if arr >= t_touch and d is not None and d > thresh:
            t_change = arr
            break
    if t_change is not None:
        lat = (t_change - t_touch) * 1000
        lats.append(lat)
        print(f"  动作{i+1}: 触摸 -> 画面响应 {lat:.0f} ms（{len(cl)} 个事件）")
    else:
        print(f"  动作{i+1}: 未检测到明显画面变化（该位置点击可能无视觉反馈）")

if lats:
    print(f"\n[diag] 触摸->画面响应: 中位={np.median(lats):.0f} "
          f"min={min(lats):.0f} max={max(lats):.0f} ms")
    print("[diag] 解读：此值≈游戏渲染+编码+传输+解码的总延迟；"
          "叠加层与此值同步。若 >100ms 说明设备编码器/解码端有积压。")
print("[diag] 完成")
