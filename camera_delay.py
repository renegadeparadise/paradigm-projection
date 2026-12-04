# -*- coding: utf-8 -*-
"""镜头延迟窗口：采集卡/摄像头画面延迟 N 秒后显示，供直播姬窗口捕获。

用途：游戏画面经 main.py 缓冲 3 秒上屏，镜头（如绿联采集卡）直连直播姬
是实时的，音画/手部动作对不上。本窗口把镜头画面延迟同样的秒数，
直播姬改用『窗口捕获』选 camera-delay 即可三路同步。

配置：config.json 里
  "camera_index": 摄像头序号（0/1/2...，-1 关闭；--list 可查看）
  "camera_delay": 3.0     延迟秒数（和游戏 buffer 一致）
  "camera_width": 1280    窗口宽度（高度按比例）
  "camera_fps": 60        采集帧率（设备支持才行，UVC 一般 MJPG 才能 60）
"""

import argparse
import json
import os
import sys
import time
from collections import deque

import cv2

WINDOW = "camera-delay"


def load_cfg():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "config.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def list_cameras():
    try:
        from pygrabber.dshow_graph import FilterGraph
        for i, name in enumerate(FilterGraph().get_input_devices()):
            print(f"  [{i}] {name}")
        return
    except ImportError:
        pass
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  camera_index={i}: {w}x{h}")
            cap.release()


def resolve_index(cfg):
    """优先按名称匹配（pygrabber 枚举 DirectShow 顺序即 cv2 序号）。"""
    name = cfg.get("camera_name")
    if name:
        try:
            from pygrabber.dshow_graph import FilterGraph
            devs = FilterGraph().get_input_devices()
            for i, n in enumerate(devs):
                if str(name).lower() in n.lower():
                    print(f"[i] 按名称匹配镜头: [{i}] {n}")
                    return i
            print(f"[!] 没有名称含 '{name}' 的镜头，现有设备: {devs}")
        except ImportError:
            print("[!] 未安装 pygrabber，退回 camera_index 序号")
    return int(cfg.get("camera_index", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="列出可用摄像头后退出")
    args = ap.parse_args()
    if args.list:
        list_cameras()
        return

    cfg = load_cfg()
    idx = resolve_index(cfg)
    delay = float(cfg.get("camera_delay", 3.0))
    width = int(cfg.get("camera_width", 1280))
    fps = int(cfg.get("camera_fps", 60))

    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(
            f"打不开镜头 {idx}——设备同一时刻只能被一个程序占用，"
            f"请先在直播姬里删除采集卡/摄像头源（改用本窗口的捕获）；"
            f"或用 --list 确认序号/名称")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(width * 9 / 16))
    cap.set(cv2.CAP_PROP_FPS, fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[i] 镜头 {idx}: {w}x{h}@{fps}，延迟 {delay}s，窗口名 {WINDOW}")
    print(f"[i] 直播姬：添加『窗口捕获』，窗口选 {WINDOW}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, w, h)

    buf = deque()          # (采集时刻, 帧)
    shown = None
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.005)
            continue
        now = time.perf_counter()
        buf.append((now, frame))
        # 到点放送：显示 delay 秒前采集的帧
        while buf and buf[0][0] <= now - delay:
            shown = buf.popleft()[1]
        # 缓冲上限：delay+1s，防内存膨胀
        while len(buf) > int((delay + 1.0) * fps):
            buf.popleft()
        if shown is not None:
            cv2.imshow(WINDOW, shown)
        if cv2.waitKey(1) == 27:
            break


if __name__ == "__main__":
    main()
