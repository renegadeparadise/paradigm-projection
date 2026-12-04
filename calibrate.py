"""四角校准：在平板上依次点击画面四个角，自动算 raw -> 显示像素 的透视变换。

用法：python calibrate.py
校准结果写入 calibration.json，main.py 启动时自动加载。
"""

import argparse
import json
import threading
import time

import cv2
import numpy as np

import adbtool
from scrcpy_client import ScrcpyClient
from touchcap import TouchListener, TouchStore

CORNER_NAMES = ["左上角", "右上角", "右下角", "左下角"]


class RotThread(threading.Thread):
    def __init__(self, adb_path, serial):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self.value = 0
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            v = adbtool.rotation(self.adb_path, self.serial)
            if v is not None:
                self.value = v
            self._stop.wait(0.5)


def display_corners(rot, nat_w, nat_h):
    dw, dh = (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)
    return [(0, 0), (dw, 0), (dw, dh), (0, dh)]


def compute_matrix(raw_points, disp_points):
    src = np.float32(raw_points)
    dst = np.float32(disp_points)
    return cv2.getPerspectiveTransform(src, dst)


def main():
    ap = argparse.ArgumentParser(description="触摸四角校准")
    ap.add_argument("--adb")
    ap.add_argument("--source")
    ap.add_argument("--display-width", type=int, default=1600)
    ap.add_argument("--output", default="calibration.json")
    args = ap.parse_args()

    adb_path = adbtool.find_adb(args.adb)
    devices = adbtool.list_devices(adb_path)
    if not devices:
        raise SystemExit("没有已连接设备")
    source = args.source or devices[0]

    nat_w, nat_h = adbtool.screen_size(adb_path, source)
    touch_path, raw_max_x, raw_max_y = adbtool.detect_touchscreen(adb_path, source)
    rot = adbtool.rotation(adb_path, source)
    disp_w, disp_h = (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)
    print(f"[i] 设备 {source}，屏幕 {nat_w}x{nat_h}，当前旋转 {rot}，触摸 {touch_path}")
    rots = RotThread(adb_path, source)
    rots.value = rot
    rots.start()

    store = TouchStore(keep_seconds=30)
    # 校准阶段用恒等映射，直接拿 raw 坐标
    listener = TouchListener(adb_path, source, touch_path, raw_max_x, raw_max_y,
                             store, mapper=lambda rx, ry: (rx, ry))
    listener.start()

    cap = ScrcpyClient(adb_path, source, "tools/scrcpy-server.jar",
                       port=27183, max_size=args.display_width,
                       max_fps=60, audio=False)
    cap.start()

    win = "calibrate"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    taps = []          # [(rx, ry)]
    session_rot = None
    seen = set()
    waiting_release = False
    current_tid = None

    print("[i] 按提示依次点击画面四个角")
    try:
        while True:
            frame, ts, seq = cap.wait_frame(-1, 1.0)
            if frame is None:
                if cap.last_error:
                    print(f"[!] {cap.last_error}")
                    break
                continue

            now = time.time()
            if rots.value != rot:
                rot = rots.value
                disp_w, disp_h = (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)
                taps.clear()
                seen.clear()
                waiting_release = False
                print("[i] 旋转变化，重新开始校准")

            # 采集点击
            for t in store.snapshot(now, 30.0):
                tid = t["tid"]
                if t["active"]:
                    if tid not in seen:
                        seen.add(tid)
                        current_tid = tid
                        waiting_release = True
                else:
                    if tid in seen and waiting_release and current_tid == tid:
                        pts = t["points"]
                        if pts:
                            n = min(len(pts), 8)
                            rx = sum(p[1] for p in pts[:n]) / n
                            ry = sum(p[2] for p in pts[:n]) / n
                            taps.append((rx, ry))
                            if session_rot is None:
                                session_rot = rot
                            print(f"[i] 已记录 {CORNER_NAMES[len(taps)-1]}: raw=({rx:.0f},{ry:.0f})")
                        waiting_release = False
                        current_tid = None

            if len(taps) >= 4:
                if rots.value != session_rot:
                    print("[!] 校准过程中屏幕方向变了，已作废，请重来")
                    taps.clear()
                    seen.clear()
                    waiting_release = False
                    session_rot = None
                    continue
                m = compute_matrix(taps, display_corners(rot, nat_w, nat_h))
                # 校验：四个点击本身必须靠近 raw 空间的四个角（否则是误点）
                mx, my = raw_max_x, raw_max_y
                edge_x, edge_y = 0.18 * mx, 0.18 * my
                quads = set()
                ok = True
                for rx, ry in taps:
                    if not (min(rx, mx - rx) <= edge_x and min(ry, my - ry) <= edge_y):
                        ok = False
                        break
                    quads.add((rx < mx / 2, ry < my / 2))
                if ok and len(quads) < 4:
                    ok = False
                if not ok:
                    print("[!] 四个点不像画面四角，未保存。请按顺序点击画面左上、右上、右下、左下。")
                    taps.clear()
                    seen.clear()
                    waiting_release = False
                    continue
                data = {
                    "rotation": rot,
                    "nat_w": nat_w,
                    "nat_h": nat_h,
                    "matrix": m.tolist(),
                }
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                print(f"[i] 校准完成，已写入 {args.output}")
                taps.clear()
                seen.clear()
                waiting_release = False

            # 画面提示
            out = frame.copy()
            if len(taps) >= 4:
                cv2.putText(out, "Calibrated! ESC to exit, or tap 4 corners again",
                            (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
            else:
                msg = f"Tap {CORNER_NAMES[len(taps)]}  ({len(taps)}/4)"
                cv2.putText(out, msg, (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, (0, 255, 0), 3)
                for i, name in enumerate(CORNER_NAMES):
                    color = (0, 255, 0) if i < len(taps) else (0, 200, 255)
                    cv2.circle(out, (30 + i * 40, 100), 10, color, -1)
            cv2.imshow(win, out)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        listener.stop()
        cap.stop()
        rots.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
