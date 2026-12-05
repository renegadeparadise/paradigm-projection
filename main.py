"""范式：起源 · 触摸投影直播

USB(adb) 采集：scrcpy 60fps 画面 + 可选设备音频；getevent 采集触摸位置。
电脑端合成彩色延时滑动指示（默认 100ms 消失），输出干净窗口供哔哩哔哩直播姬窗口捕获。
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque

import cv2

import adbtool
import gapfill
from overlay import configure as overlay_configure
from overlay import draw_hud, draw_touch_overlay, gpu_available
from scrcpy_client import ScrcpyClient
from screencap import ScreenCapture
from server import StreamServer
from touchcap import TouchListener, TouchMapper, TouchStore, load_calibration


class DrawWorker:
    """绘制流水线：轨迹叠加（~10ms）放工作线程，主线程只定速展示成品。

    主循环耗时从 绘制+显示(~14ms) 降到 仅显示(~4ms)，两边都宽松地
    落在 16.6ms 帧预算内；代价是显示滞后一帧（在视频缓冲里无感）。"""

    def __init__(self):
        self._cond = threading.Condition()
        self._job = None
        self._result = None
        self.done = 0          # 完成帧计数（统计绘制线程吞吐）
        self.busy_ms = 0.0     # 绘制耗时累计

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, seq, frame, touches, t_view, trail, sx, sy):
        with self._cond:
            self._job = (seq, frame, touches, t_view, trail, sx, sy)
            self._cond.notify()

    def get(self):
        """非阻塞取最新成品：没好就返回 None，主线程绝不被工作线程拖慢。"""
        with self._cond:
            r, self._result = self._result, None
            return r

    def _run(self):
        # 降优先级：绘制慢一拍只多播一帧旧画面，音频断和节拍乱才是事故
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadPriority(
                ctypes.windll.kernel32.GetCurrentThread(), -1)
        except Exception:
            pass
        while True:
            with self._cond:
                while self._job is None:
                    self._cond.wait()
                job, self._job = self._job, None
            seq, frame, touches, t_view, trail, sx, sy = job
            t0 = time.perf_counter()
            out = draw_touch_overlay(frame, touches, t_view, trail, sx, sy)
            with self._cond:
                self.busy_ms += (time.perf_counter() - t0) * 1000
                self.done += 1
                self._result = (seq, out)
                self._cond.notify()


class RotationPoller(threading.Thread):
    """后台轮询屏幕旋转，避免阻塞主循环。"""

    def __init__(self, adb_path, serial):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self.value = 0
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        # 5s 轮询：每 0.5s 一次 adb shell dumpsys 会在设备上持续 spawn
        # 进程+跑 dumpsys，是纯浪费的设备负载。直播时方向基本不变，5s 足够。
        while not self._stop.is_set():
            v = adbtool.rotation(self.adb_path, self.serial)
            if v is not None:
                self.value = v
            self._stop.wait(5.0)


class DeviceMonitor(threading.Thread):
    """设备端负载监控：每 2s 通过 adb 读 /proc/stat 和 scrcpy 服务端进程。

    用来回答“采集断帧时设备在忙什么”：总 CPU、内核态（驱动/编码/
    SurfaceFlinger 等）、scrcpy 服务端自身占用三路分开看。读数失败
    （拔线等）保持 None，绝不影响采集主链路。"""

    def __init__(self, adb_path, serial):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self.cpu_busy = None    # 整机 CPU 占用 %
        self.cpu_kernel = None  # 其中内核态（system+irq+softirq）%
        self.server_cpu = None  # scrcpy 服务端进程占整机算力 %
        self._prev = None       # (total, idle, kernel) jiffies
        self._prev_srv = None   # (pid, jiffies, total) 进程与整机
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def _sh(self, cmd):
        r = subprocess.run([self.adb_path, "-s", self.serial, "shell", cmd],
                           capture_output=True, timeout=5)
        return r.stdout.decode("utf-8", "ignore")

    def run(self):
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception:
                pass
            self._stop.wait(2.0)

    def _sample(self):
        out = self._sh("cat /proc/stat")
        line = next((l for l in out.splitlines() if l.startswith("cpu ")), None)
        if not line:
            return
        p = [float(x) for x in line.split()[1:8]]
        total = sum(p)
        idle = p[3] + p[4]           # idle + iowait
        kern = p[2] + p[5] + p[6]    # system + irq + softirq
        if self._prev is not None:
            dt = total - self._prev[0]
            if dt > 0:
                self.cpu_busy = 100.0 * (1.0 - (idle - self._prev[1]) / dt)
                self.cpu_kernel = 100.0 * (kern - self._prev[2]) / dt
        self._prev = (total, idle, kern)
        # scrcpy 服务端（设备上名为 app_process）的 CPU 占整机比重
        pid = self._sh("pidof app_process").strip().split()
        if pid:
            s = self._sh(f"cat /proc/{pid[0]}/stat")
            try:
                rest = s[s.rindex(")") + 2:].split()
                srv = float(rest[11]) + float(rest[12])  # utime + stime
                if self._prev_srv is not None:
                    ppid, psrv, ptotal = self._prev_srv
                    dt = total - ptotal
                    if ppid == pid[0] and dt > 0 and srv >= psrv:
                        self.server_cpu = 100.0 * (srv - psrv) / dt
                    # pid 变了（服务端重启）或计数回退：只重建基线
                self._prev_srv = (pid[0], srv, total)
            except (ValueError, IndexError):
                pass


class Pusher(threading.Thread):
    """后台 JPEG 编码 + 推流，避免占用渲染循环导致掉帧。"""

    def __init__(self, server, fps, max_width=1080, quality=75):
        super().__init__(daemon=True)
        self.server = server
        self.fps = fps
        self.max_width = max_width
        self.quality = quality
        self._cond = threading.Condition()
        self._frame = None
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def submit(self, frame):
        with self._cond:
            self._frame = frame
            self._cond.notify()

    def run(self):
        interval = 1.0 / self.fps
        last = 0.0
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait_for(lambda: self._frame is not None or self._stop.is_set(), timeout=0.2)
                frame, self._frame = self._frame, None
            if frame is None:
                continue
            now = time.time()
            wait = last + interval - now
            if wait > 0:
                time.sleep(wait)
            last = time.time()
            h, w = frame.shape[:2]
            scale = min(1.0, self.max_width / w)
            src = frame if scale >= 1.0 else cv2.resize(
                frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                self.server.push(jpeg.tobytes())


def _boost_priority():
    """进程提到 HIGH 优先级：减少与直播姬等进程的调度争抢，稳定 60Hz 节拍。"""
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x80)
    except Exception:
        pass


def main():
    _boost_priority()
    ap = argparse.ArgumentParser(description="范式：起源 触摸投影直播")
    ap.add_argument("--adb", help="adb.exe 路径（默认自动查找）")
    ap.add_argument("--source", help="游戏设备序列号（默认自动选择）")
    ap.add_argument("--tablet", help="观看用平板序列号；给定后自动 adb reverse")
    ap.add_argument("--source-mode", choices=["scrcpy", "screencap"], default="scrcpy",
                    help="画面来源：scrcpy(60fps) 或 screencap(低帧率兜底)")
    ap.add_argument("--max-fps", type=int, default=60)
    ap.add_argument("--max-size", type=int, default=1920, help="无窗口/全屏时的画面长边像素")
    ap.add_argument("--display-width", type=int, default=1600,
                    help="本地预览窗口宽度（1:1 显示，60fps 关键）")
    ap.add_argument("--bitrate", type=int, default=16_000_000, help="视频码率 bps")
    ap.add_argument("--trail", type=float, default=0.1, help="滑动轨迹保留秒数")
    ap.add_argument("--ripple", type=float, default=0.12, help="松手涟漪时长秒")
    ap.add_argument("--av-offset", type=int, default=0,
                    help="游戏内“音频延迟”值(ms)；直播时给音频加同样的延迟即可对齐")
    ap.add_argument("--buffer", type=float, default=0.0,
                    help="视频缓冲秒数：按采集时间戳平滑放送，吸收采集抖动、给渲染留余量；"
                    "音频自动增加同样的延迟保持音画同步（观众侧延迟等量增大，无感）")
    ap.add_argument("--ai-fill", action="store_true", default=False,
                    help="AI 补帧：采集缺口用 RIFE 在缓冲期内插出中间帧（需 tools/rife_models）；"
                    "赶不上上屏时刻自动退回定格+轨迹")
    ap.add_argument("--audio", action="store_true", default=False,
                    help="回放设备音频（默认关；scrcpy 采集可能切换音频路由，建议音频交给直播姬投屏）")
    ap.add_argument("--no-audio", dest="audio", action="store_false")
    ap.add_argument("--audio-source", choices=["output", "playback", "mic"],
                    default="playback",
                    help="音源：playback=应用播放捕获（实测可采集，推荐）, "
                    "output=REMOTE_SUBMIX（本机实测无声）, mic=麦克风")
    ap.add_argument("--audio-device", default=None,
                    help="音频输出设备名称片段（如 CABLE 输入）；不传则用系统默认扬声器，"
                    "直播姬用“系统声音”即可捕获。可用 python -m sounddevice 查看列表")
    ap.add_argument("--touch-lag", type=int, default=30,
                    help="触摸指示相对画面延后毫秒数（贴合游戏输入-渲染延迟，默认 30）")
    ap.add_argument("--touch-transport", choices=["wifi", "usb"], default="wifi",
                    help="触摸数据传输通道：wifi=局域网直连TCP（与视频流隔离，默认），"
                    "usb=adb 管道兜底（失败自动回退）")
    ap.add_argument("--no-touch", action="store_true",
                    help="关闭触摸采集（A/B 测试用：验证触摸通道是否引起视频抖动）")
    ap.add_argument("--fake-touch", type=int, default=0,
                    help="注入 N 个合成手指（高速大位移滑动）做渲染压力测试")
    ap.add_argument("--serve-fps", type=int, default=10, help="网页推流帧率，0 关闭")
    ap.add_argument("--no-serve", action="store_true")
    ap.add_argument("--serve-port", type=int, default=8123)
    ap.add_argument("--hud", action="store_true", help="画面上叠加运行信息（默认关，保持画面干净）")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--window-title", default="paradigm-projection",
                    help="窗口标题，直播姬窗口捕获时用它定位")
    ap.add_argument("--no-local", action="store_true")
    # 配置表：与 main.py 同目录的 config.json，键名即参数名，作为默认值
    # （命令行传入时仍可覆盖；trail_size/trail_brightness/trail_color_bgr 为轨迹样式）
    cfg = {}
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            cfg.pop("说明", None)
            style_keys = {"trail_size", "trail_brightness", "trail_color_bgr"}
            ap.set_defaults(**{k: v for k, v in cfg.items()
                               if k not in style_keys})
            print(f"[i] 已读取配置表 {cfg_path}")
        except Exception as e:
            print(f"[!] config.json 读取失败，已忽略：{e}")
    args = ap.parse_args()

    if cfg:
        overlay_configure(size=cfg.get("trail_size"),
                          brightness=cfg.get("trail_brightness"),
                          color=cfg.get("trail_color_bgr"))
        print(f"[i] 轨迹样式: 尺寸x{cfg.get('trail_size', 1.0)} "
              f"亮度x{cfg.get('trail_brightness', 1.0)} "
              f"颜色{cfg.get('trail_color_bgr', '默认')}")

    adb_path = adbtool.find_adb(args.adb)
    devices = adbtool.list_devices(adb_path)
    if not devices:
        raise SystemExit("没有已连接且已授权的设备，请检查 USB 调试。")
    source = args.source or devices[0]
    if source not in devices:
        raise SystemExit(f"设备 {source} 不在已连接列表中: {devices}")
    print(f"[i] 采集设备: {source}" + (" (自动选择)" if not args.source else ""))

    nat_w, nat_h = adbtool.screen_size(adb_path, source)
    touch_path, raw_max_x, raw_max_y = adbtool.detect_touchscreen(adb_path, source)
    print(f"[i] 屏幕 {nat_w}x{nat_h}，触摸节点 {touch_path} (max {raw_max_x}x{raw_max_y})")

    if args.av_offset:
        print(f"[AV] 游戏内“音频延迟”= {args.av_offset} ms。")
        print(f"[AV] 采集端已自动把音频延迟 {args.av_offset} ms 播放；直播姬里音视频延迟保持 0 即可。")
        print(f"[AV] 若方向感觉反了（画面慢半拍），把 --av-offset 填反的绝对值告诉我，我加视频延迟。")
    else:
        print("[AV] 未设置 --av-offset：如游戏内音频延迟非 0，请填入该值以自动对齐。")
    if args.buffer > 0:
        print(f"[i] 视频缓冲 {args.buffer}s：平滑放送，音频同步延迟同等增加，音画对齐不变。")

    # 镜头延迟窗口（绿联采集卡等）：config.json 里 camera_index >= 0 时
    # 自动拉起独立进程，画面延迟 camera_delay 秒，直播姬窗口捕获 camera-delay
    cam_idx = cfg.get("camera_index", -1)
    cam_name = cfg.get("camera_name", "")
    if cam_name or (isinstance(cam_idx, int) and cam_idx >= 0):
        cam_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "camera_delay.py")
        subprocess.Popen([sys.executable, cam_script],
                         cwd=os.path.dirname(cam_script))
        print(f"[i] 镜头延迟窗口已启动（延迟 {cfg.get('camera_delay', 3.0)}s），"
              f"直播姬添加『窗口捕获』选 camera-delay")

    server = None
    pusher = None
    if not args.no_serve and args.serve_fps > 0:
        server = StreamServer(port=args.serve_port)
        server.start()
        pusher = Pusher(server, args.serve_fps)
        pusher.start()
        url = f"http://127.0.0.1:{args.serve_port}"
        print(f"[i] 平板页面: {url}（局域网: http://<电脑IP>:{args.serve_port}）")
        tablet = args.tablet
        if tablet is None and len(devices) >= 2:
            tablet = [d for d in devices if d != source][0]
        if tablet:
            try:
                adbtool.adb(adb_path, tablet, "reverse",
                            f"tcp:{args.serve_port}", f"tcp:{args.serve_port}")
                print(f"[i] 已为平板 {tablet} 建立 adb reverse，浏览器打开 {url}")
            except Exception as e:
                print(f"[!] 平板 adb reverse 失败: {e}")

    store = TouchStore(keep_seconds=max(args.trail + args.buffer + 0.5, 1.0))
    poller = RotationPoller(adb_path, source)
    poller.start()
    devmon = DeviceMonitor(adb_path, source)
    devmon.start()

    calib = load_calibration(nat_w=nat_w, nat_h=nat_h,
                             rotation=adbtool.rotation(adb_path, source))
    override = None
    override_for = None
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "mapping.json"), "r", encoding="utf-8") as f:
            d = json.load(f)
        override = int(d["rotation_override"])
        override_for = int(d.get("detected_rotation", -1))
        print(f"[i] 已加载方向修正 mapping.json：rot{override_for} 按 rot{override} 处理")
    except Exception:
        pass
    if calib is not None:
        print("[i] 已加载四角校准 calibration.json")
    else:
        print("[i] 未找到校准；如轨迹位置有偏差，先跑 方向检测.bat / 校准.bat")

    def eff_rot():
        r = poller.value
        if override is not None and r == override_for:
            return override
        return r

    mapper = TouchMapper(nat_w, nat_h, raw_max_x, raw_max_y,
                         rotation_fn=eff_rot, calib=calib,
                         calib_rotation=poller.value)
    listener = TouchListener(adb_path, source, touch_path, raw_max_x, raw_max_y,
                             store, mapper, transport=args.touch_transport)
    if args.no_touch:
        print("[i] 触摸采集: 关闭（--no-touch A/B 测试）")
    else:
        listener.start()
        print(f"[i] 触摸通道: {args.touch_transport}"
              + ("（WiFi 直连，与视频流隔离）" if args.touch_transport == "wifi" else ""))

    if args.fake_touch:
        import math
        def _fake():
            # 横屏显示坐标（与 sx/sy 映射同一坐标系），覆盖全屏范围
            fw, fh = nat_h, nat_w
            tids = list(range(900000, 900000 + args.fake_touch))
            for tid in tids:
                store.begin(tid)
            while True:
                now = time.time()
                for i, tid in enumerate(tids):
                    # 高频大位移往返滑动：模拟最坏情况的多指横扫
                    x = fw * (0.5 + 0.45 * math.sin(now * 7.0 + i * 0.9))
                    y = fh * (0.5 + 0.45 * math.cos(now * 11.0 + i * 1.7))
                    store.move(tid, int(x), int(y), now)
                time.sleep(1.0 / 120)
        threading.Thread(target=_fake, daemon=True).start()
        print(f"[i] 合成触摸压测: {args.fake_touch} 指高速滑动（仅用于压力测试）")

    if args.source_mode == "scrcpy":
        decode_size = args.max_size if (args.no_local or args.fullscreen) else args.display_width
        cap = ScrcpyClient(adb_path, source, "tools/scrcpy-server.jar",
                           port=27183, max_size=decode_size,
                           max_fps=args.max_fps, bitrate=args.bitrate,
                           audio=args.audio,
                           audio_delay=args.av_offset / 1000.0 + args.buffer,
                           audio_source=args.audio_source,
                           audio_device=args.audio_device,
                           buffer_s=args.buffer)
    else:
        cap = ScreenCapture(adb_path, source)
    cap.start()
    print(f"[i] 画面源: {args.source_mode}")
    filler = None
    if args.ai_fill and args.source_mode == "scrcpy" and args.buffer > 0:
        model = gapfill.find_model()
        if model:
            filler = gapfill.GapFiller(cap, model, fps=max(1, args.max_fps))
            filler.start()
            print(f"[i] AI 补帧已启用: {model}")
        else:
            print("[!] --ai-fill 指定了但找不到 RIFE 模型（tools/rife_models/），退回定格兜底")

    win = args.window_title
    screen_wh = None
    if not args.no_local:
        if args.fullscreen:
            import ctypes
            user32 = ctypes.windll.user32
            screen_wh = (user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    print(f"[i] 生效配置: 合成 {'GPU(核显OpenCL)' if gpu_available() else 'CPU'} / "
          f"触摸lag {args.touch_lag}ms / 缓冲 {args.buffer}s / "
          f"音频 {'开(' + args.audio_source + ', 延迟 ' + str(args.av_offset + int(args.buffer * 1000)) + 'ms)' if args.audio else '关'}")
    print("[i] 运行中：开始游玩即可，ESC 退出")
    print(f"[i] 屏幕方向: rot{adbtool.rotation(adb_path, source)}（1/3=横屏，0/2=竖屏）")
    last_seq = -1
    last_stat = time.time()
    rendered = 0
    audio_warned = False
    draw_ms = 0.0
    show_ms = 0.0
    # 持续轨迹：新点按 (上一帧时刻, 本帧时刻] 增量并入，按 trail 过期。
    # 帧率波动（掉帧导致帧间隔 > trail）时轨迹依旧连续完整，不会断成一截截。
    trails = {}  # tid -> deque[(t, x, y)]
    last_t_view = None

    def collect_touches(t_view):
        """聚合 t_view 时刻的触摸与持续轨迹（正常帧与缺口补绘共用）。"""
        nonlocal last_t_view
        window = args.trail if last_t_view is None else max(args.trail, t_view - last_t_view)
        touches = store.snapshot(t_view, window, ripple_seconds=args.ripple)
        cutoff = t_view - args.trail
        live_tids = set()
        for t in touches:
            tid = t["tid"]
            live_tids.add(tid)
            dq = trails.get(tid)
            if dq is None:
                dq = deque()
                trails[tid] = dq
            new_pts = (t["points"] if last_t_view is None
                       else [p for p in t["points"] if p[0] > last_t_view])
            if dq and new_pts and new_pts[0][0] < dq[-1][0]:
                dq.clear()  # tid 复用/时间回退保护
            dq.extend(new_pts)
            while dq and dq[0][0] < cutoff:
                dq.popleft()
            t["points"] = list(dq)
        for tid in list(trails):
            if tid not in live_tids:
                del trails[tid]
        last_t_view = t_view
        return touches

    # 缓冲模式：轨迹叠加放工作线程（绘制流水线）
    buffered = args.source_mode == "scrcpy" and args.buffer > 0
    worker = DrawWorker() if buffered else None
    if worker is not None:
        worker.start()
    last_out = None
    last_raw = None     # 最后一帧采集原图（缺口期补绘底图）
    gap_frames = 0      # 缺口期补绘计数（统计用）
    # 缓冲模式不需要输出节拍器：每帧的放送时刻就是采集时刻+buffer，
    # 到点即播——节奏天然跟随采集端，延迟恒定等于 buffer。

    try:
        while True:
            if args.source_mode == "scrcpy" and args.buffer > 0:
                # 缓冲模式：由每帧自己的放送时刻（采集时刻+buffer）驱动输出。
                # 设备 90Hz 屏的 11/22ms 采集节拍原样保留，每帧严格在采集后
                # 恰好 buffer 秒上屏：不丢帧、不重帧，延迟恒定、音画偏移为零。
                # 采集停顿时窗口保持最后画面，每 50ms 泵一次按键保证可退出。
                res = cap.pop_due(timeout=0.035)
                # 等待窗口 35ms：90Hz 屏 11/22ms 采集节拍的最大正常间隔 ~25ms，
                # 不会误触发补绘；只有 >34ms 的真缺口才走下面的重绘分支。
                if res is None:
                    if cap.last_error:
                        print(f"[!] {cap.last_error}")
                        break
                    # 采集缺口（设备高负载瞬间少给了帧）：整窗定格观众一眼
                    # 就看出。游戏画面变不出来，但轨迹是本地实时算的——用
                    # 最后一帧原图 + 当前真实触摸继续 60Hz 重新合成：底图
                    # 定格 ≤0.1s，轨迹始终流动，缺口几乎不可见，且完全如实。
                    if worker is not None and last_raw is not None and not args.no_local:
                        t_view = time.time() - args.buffer - args.touch_lag / 1000.0
                        touches = collect_touches(t_view)
                        rot = eff_rot()
                        disp_w, disp_h = (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)
                        fh, fw = last_raw.shape[:2]
                        worker.submit(-1, last_raw, touches, t_view, args.trail,
                                      fw / disp_w, fh / disp_h)
                        r = worker.get()
                        if r is not None:
                            last_out = r[1]
                        if last_out is not None:
                            if screen_wh and (last_out.shape[1], last_out.shape[0]) != screen_wh:
                                cv2.imshow(win, cv2.resize(last_out, screen_wh,
                                                           interpolation=cv2.INTER_LINEAR))
                            else:
                                cv2.imshow(win, last_out)
                            gap_frames += 1
                    if not args.no_local:
                        key = cv2.waitKey(1) & 0xFF
                        if key == 27:
                            break
                        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    continue
                frame, ts, seq = res
                last_raw = frame
            elif args.source_mode == "scrcpy":
                frame, ts, seq = cap.wait_frame(last_seq, 1.0)
                if seq == last_seq or frame is None:
                    if cap.last_error:
                        print(f"[!] {cap.last_error}")
                        break
                    time.sleep(0.002)
                    continue
                last_seq = seq
            else:
                frame, ts = cap.latest
                seq = int(ts * 1000)
                if frame is None or seq == last_seq:
                    if cap.last_error:
                        print(f"[!] {cap.last_error}")
                        break
                    time.sleep(0.002)
                    continue
                last_seq = seq

            rot = eff_rot()
            disp_w, disp_h = (nat_w, nat_h) if rot in (0, 2) else (nat_h, nat_w)
            fh, fw = frame.shape[:2]
            sx, sy = fw / disp_w, fh / disp_h

            t0 = time.perf_counter()
            now = time.time()
            frame_ts = ts if ts else now
            frame_age_ms = (now - frame_ts) * 1000
            t_view = frame_ts - args.touch_lag / 1000.0
            # 取点窗口至少覆盖距上一帧的间隔，保证持续轨迹无缺口
            touches = collect_touches(t_view)
            if worker is not None:
                # 流水线：本帧交给工作线程绘制，展示上一帧已完成的成品；
                # 成品未就绪（绘制超一拍）时复用上一帧，窗口内容不变、节奏不乱。
                worker.submit(seq, frame, touches, t_view, args.trail, sx, sy)
                res = worker.get()
                if res is not None:
                    last_out = res[1]
                if last_out is None:
                    out = draw_touch_overlay(frame, touches, t_view, args.trail,
                                             sx, sy, ripple_seconds=args.ripple)
                    last_out = out
                else:
                    out = last_out
            else:
                out = draw_touch_overlay(frame, touches, t_view, args.trail, sx, sy,
                                         ripple_seconds=args.ripple)
            t1 = time.perf_counter()
            if args.hud:
                draw_hud(out, [
                    f"cap {cap.fps:.0f}fps  rot {rot}  {rendered}f",
                    f"latency {frame_age_ms:.0f}ms",
                    f"fingers {sum(1 for t in touches if t['active'])}",
                ])

            if pusher is not None:
                pusher.submit(out)

            if not args.no_local:
                if screen_wh and (out.shape[1], out.shape[0]) != screen_wh:
                    if gpu_available():
                        out = cv2.resize(cv2.UMat(out), screen_wh,
                                         interpolation=cv2.INTER_LINEAR).get()
                    else:
                        out = cv2.resize(out, screen_wh, interpolation=cv2.INTER_LINEAR)
                cv2.imshow(win, out)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break

            t2 = time.perf_counter()
            draw_ms += (t1 - t0) * 1000
            show_ms += (t2 - t1) * 1000
            rendered += 1
            if time.time() - last_stat >= 3.0:
                n = max(1, rendered)
                dt_stat = time.time() - last_stat
                wstat = (f"  绘制线程 {worker.done / dt_stat:.1f}fps {worker.busy_ms / max(1, worker.done):.1f}ms"
                         if worker is not None else "")
                if worker is not None:
                    worker.done = 0
                    worker.busy_ms = 0.0
                dstat = ""
                if devmon.cpu_busy is not None:
                    dstat = (f"  设备CPU {devmon.cpu_busy:.0f}% 内核 {devmon.cpu_kernel:.0f}%"
                             f" 服务端 {devmon.server_cpu if devmon.server_cpu is not None else 0:.0f}%")
                fstat = (f"  真缺口 {getattr(cap, 'pts_gaps', 0)}"
                         f"  AI补 {filler.filled} 迟 {filler.too_late}" if filler else
                         f"  真缺口 {getattr(cap, 'pts_gaps', 0)}")
                print(f"[i] 采集 {cap.fps:.1f}fps / 合成 {n / dt_stat:.1f}fps"
                      f"  绘制 {draw_ms / n:.1f}ms 显示 {show_ms / n:.1f}ms 解码 {cap.decode_ms:.1f}ms"
                      f"  帧延迟 {frame_age_ms:.0f}ms 触摸延迟 {listener.last_delay_ms:.0f}ms"
                      f"  缓冲队列 {getattr(cap, 'queue_len', 0)}"
                      f"  丢弃 {getattr(cap, 'dropped', 0)}"
                      f"  最差秒 {cap.worst_second()}帧 缺拍 {cap.gap_events} 补绘 {gap_frames}"
                      f"{fstat}{wstat}{dstat}"
                      f"  音频RMS {getattr(cap, 'audio_rms', 0.0):.4f}"
                      f"  音频丢 {getattr(cap, 'audio_dropped', 0)}")
                try:
                    cap.audio_dropped = 0
                except Exception:
                    pass
                if frame_age_ms > args.buffer * 1000 + 400:
                    print("[!] 帧延迟偏高：检查预览窗口是否被遮挡、USB 是否掉速，或降低 DISPLAY_WIDTH。")
                # 缓冲队列接近满才开始判：启动爬坡期的缺拍不算断帧
                if cap.worst_second() < 57 and cap.queue_len >= int(args.buffer * args.max_fps * 0.8):
                    print(f"[!] 采集断帧：最差一秒只出 {cap.worst_second()} 帧"
                          f"（大间隔峰值 {cap.max_gap_ms:.0f}ms）。"
                          + (f"此时设备 CPU {devmon.cpu_busy:.0f}% 内核 {devmon.cpu_kernel:.0f}%"
                             if devmon.cpu_busy is not None else "设备监控无读数。"))
                if not audio_warned and args.audio and getattr(cap, "audio_rms", 0.0) == 0.0:
                    audio_warned = True
                    print("[!] 音频 RMS=0：设备端没有可采集的声音。若游戏正在播放，说明游戏禁止了播放捕获；")
                    print("    可试 --audio-source mic（走麦克风），或检查直播姬是否添加了“系统声音”音频源。")
                last_stat = time.time()
                rendered = 0
                gap_frames = 0
                draw_ms = show_ms = 0.0
                try:
                    cap.dropped = 0
                    cap.gap_events = 0
                    cap.max_gap_ms = 0.0
                except Exception:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        cap.stop()
        poller.stop()
        if filler is not None:
            filler.stop()   # 通知 RIFE 子进程退出，避免 daemon 强杀残留/报错
        if pusher is not None:
            pusher.stop()
        if not args.no_local:
            cv2.destroyAllWindows()
        print("\n[i] 已退出")


if __name__ == "__main__":
    main()
