"""方向自检：画面里画一个绿点，点它一下，自动判断横屏方向是否差了 180°。

原理：画面纵横比决定只可能是 1 或 3（横屏），所以只需在两种候选映射里
比较“触摸落在画面上的像素位置”与目标点的距离。结果写入 mapping.json。

用法：python 方向检测.py
"""

import argparse
import json
import threading
import time

import cv2

import adbtool
from scrcpy_client import ScrcpyClient
from touchcap import TouchListener, TouchMapper, TouchStore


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


def dims_of(rot, nat_w, nat_h):
    return (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)


def main():
    ap = argparse.ArgumentParser(description="触摸方向自检（点一下绿点）")
    ap.add_argument("--adb")
    ap.add_argument("--source")
    ap.add_argument("--display-width", type=int, default=1600)
    ap.add_argument("--output", default="mapping.json")
    args = ap.parse_args()

    adb_path = adbtool.find_adb(args.adb)
    devices = adbtool.list_devices(adb_path)
    if not devices:
        raise SystemExit("没有已连接设备")
    source = args.source or devices[0]

    nat_w, nat_h = adbtool.screen_size(adb_path, source)
    touch_path, raw_max_x, raw_max_y = adbtool.detect_touchscreen(adb_path, source)
    rots = RotThread(adb_path, source)
    rots.start()
    time.sleep(0.6)

    store = TouchStore(keep_seconds=30)
    listener = TouchListener(adb_path, source, touch_path, raw_max_x, raw_max_y,
                             store, mapper=lambda rx, ry: (rx, ry))
    listener.start()

    cap = ScrcpyClient(adb_path, source, "tools/scrcpy-server.jar",
                       port=27183, max_size=args.display_width,
                       max_fps=60, audio=False)
    cap.start()

    win = "direction-check"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    result = None
    seen = set()
    waiting_release = False
    cur_tid = None
    tap_raw = None

    print("[i] 画面上有一个绿点，请用手指点它一下")
    try:
        while True:
            frame, ts, seq = cap.wait_frame(-1, 1.0)
            if frame is None:
                if cap.last_error:
                    print(f"[!] {cap.last_error}")
                    break
                continue
            now = time.time()
            fh, fw = frame.shape[:2]
            rot = rots.value

            for t in store.snapshot(now, 30.0):
                tid = t["tid"]
                if t["active"]:
                    if tid not in seen:
                        seen.add(tid)
                        cur_tid = tid
                        waiting_release = True
                elif tid in seen and waiting_release and cur_tid == tid:
                    pts = t["points"]
                    if pts:
                        n = min(len(pts), 8)
                        tap_raw = (sum(p[1] for p in pts[:n]) / n,
                                   sum(p[2] for p in pts[:n]) / n)
                    waiting_release = False
                    cur_tid = None

            # 绿点画在画面像素 (22%, 28%)，比较也在画面像素空间进行
            tx, ty = int(fw * 0.22), int(fh * 0.28)

            if tap_raw is not None and result is None:
                # 横屏只有两种可能：rot 或 rot+180°
                candidates = [rot, (rot + 2) % 4]
                errors = {}
                for cand in candidates:
                    m = TouchMapper(nat_w, nat_h, raw_max_x, raw_max_y,
                                    rotation_fn=lambda c=cand: c)
                    dx, dy = m(*tap_raw)
                    dw, dh = dims_of(cand, nat_w, nat_h)
                    fx, fy = dx * fw / dw, dy * fh / dh
                    errors[cand] = ((fx - tx) ** 2 + (fy - ty) ** 2) ** 0.5
                best = min(candidates, key=lambda c: errors[c])
                diag = (fw ** 2 + fh ** 2) ** 0.5
                print("[i] 候选误差(画面像素): " +
                      ", ".join(f"rot{c}:{errors[c]:.0f}" for c in candidates))
                if errors[best] > 0.15 * diag:
                    print(f"[!] 没点准绿点（误差 {errors[best]:.0f}px），请重试")
                    tap_raw = None
                    seen.clear()
                    continue
                result = best
                with open(args.output, "w", encoding="utf-8") as f:
                    json.dump({"rotation_override": best,
                               "detected_rotation": rot}, f,
                              ensure_ascii=False, indent=2)
                print(f"[i] 判定：实际方向应为 rot{best}（检测值 rot{rot}）")
                print(f"[i] 已写入 {args.output}")

            out = frame.copy()
            if result is None:
                cv2.circle(out, (tx, ty), 46, (0, 255, 0), 4)
                cv2.circle(out, (tx, ty), 6, (0, 255, 0), -1)
                cv2.putText(out, "Tap the green dot", (tx - 150, ty - 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            else:
                cv2.putText(out, f"Direction fixed to rot{result}. ESC to exit",
                            (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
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
