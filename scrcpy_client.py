"""最小 scrcpy-server 客户端：走 USB（adb forward）拿 60fps H.264 画面与音频。

只实现本项目需要的部分：视频流解码为 BGR 帧、音频流解码后直接用 sounddevice 播放。
协议依据 scrcpy v5.0.1 源码（Streamer/DesktopConnection）。
"""

import socket
import struct
import subprocess
import threading
import time
from collections import deque

import av
import cv2
import numpy as np

SERVER_VERSION = "5.0.1"
REMOTE_JAR = "/data/local/tmp/scrcpy-server.jar"

# 解码线程配置：(thread_type, thread_count)。
# 游玩高负载时单线程解码实测 15-21ms/帧，成为采集瓶颈（采集掉到 30-50fps）。
# 帧级多线程解码把有效耗时降到 ~5ms；多出的 1-2 帧流水线延迟由视频缓冲吸收。
CODEC_CFG = ("FRAME", 4)

PACKET_FLAG_CONFIG = 1 << 62
PACKET_FLAG_KEY = 1 << 61
PTS_MASK = (1 << 61) - 1


def _read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf += chunk
    return buf


def _set_thread_prio(level):
    """设置当前线程优先级（Windows）：-1=低于正常, +1=高于正常。
    音频播放线程抬优先级，解码/绘制线程降优先级——CPU 争抢时
    音频和主循环节拍优先拿到核。"""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadPriority(
            ctypes.windll.kernel32.GetCurrentThread(), level)
    except Exception:
        pass


class ScrcpyClient(threading.Thread):
    """启动 scrcpy-server，解码视频帧（self.latest），可选播放设备音频。"""

    def __init__(self, adb_path, serial, jar_path, port=27183,
                 max_size=1920, max_fps=60, bitrate=16_000_000,
                 audio=False, audio_delay=0.0, audio_source="playback",
                 audio_device=None, on_size=None, buffer_s=0.0):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self.jar_path = jar_path
        self.port = port
        self.max_size = max_size
        self.max_fps = max_fps
        self.bitrate = bitrate
        self.audio = audio
        self.audio_delay = max(0.0, audio_delay)
        self.audio_source = audio_source
        self.audio_device = audio_device
        self.on_size = on_size
        self.buffer_s = buffer_s

        self._cond = threading.Condition()
        self._audio_cond = threading.Condition()
        self._audio_queue = deque()
        self.audio_dropped = 0   # 彻底过期丢弃的音频块计数
        self._frame = None       # BGR ndarray
        self._seq = 0
        self._ts = 0.0
        self._size = None        # (w, h) 当前视频尺寸
        # 帧缓冲队列：按采集时间戳平滑放送，吸收采集端不规则到达的抖动。
        # buffer_s>0 时启用；深度上限兜底防内存膨胀。
        self._queue = deque()
        self._queue_max = max(10, int((buffer_s + 1.0) * max_fps)) if buffer_s > 0 else 0
        self.dropped = 0   # 定速放送丢弃的中间帧计数
        # 读包/解码分离：socket 读取线程只收包入队，解码线程消化——
        # 解码耗时不再阻塞收包（否则包在设备端积压成串，帧率大幅摆动）。
        self._pkt_queue = deque()
        self._pkt_cond = threading.Condition()

        self.fps = 0.0
        self.last_error = None
        self.audio_error = None
        self.audio_rms = 0.0
        self.frame_times = deque(maxlen=240)
        self._dec_times = deque(maxlen=240)
        # 采集连续性：相邻帧大间隔（>34ms）计数与最大值，以及逐秒帧数滑窗
        self.gap_events = 0
        self.max_gap_ms = 0.0
        self._last_frame_wall = None
        # PTS 域真缺口（>26ms）：设备采集时刻轴上的缺帧，与网络/解码抖动无关，
        # 是 AI 补帧应该覆盖的目标；与 gap_events（到达时刻）对照可区分
        # "设备没采到"和"路上堵了"
        self.pts_gaps = 0
        self._last_frame_pts = None
        self.server_log = deque(maxlen=200)
        self._pts_delay = None
        self._stop = threading.Event()
        self._proc = None
        self._video_sock = None
        self._audio_sock = None
        self._audio_stream = None

    # ---------------- 对外接口 ----------------
    def stop(self):
        self._stop.set()
        try:
            if self._video_sock:
                self._video_sock.close()
            if self._audio_sock:
                self._audio_sock.close()
        except Exception:
            pass
        if self._proc:
            try:
                self._proc.kill()
            except Exception:
                pass
        # 兜底杀设备端服务端：PC 侧 adb 进程被杀不保证设备侧 app_process 退出，
        # 残留进程会占用 localabstract:scrcpy 导致下次启动采集 0fps
        try:
            subprocess.run([self.adb_path, "-s", self.serial, "shell",
                            "pkill -f 'com.genymobile.scrcpy.Serve[r]' || true"],
                           capture_output=True, timeout=10)
        except Exception:
            pass
        try:
            subprocess.run([self.adb_path, "-s", self.serial, "forward",
                            "--remove", f"tcp:{self.port}"],
                           capture_output=True, timeout=5)
        except Exception:
            pass

    @property
    def latest(self):
        """返回 (frame, ts, seq)：帧 + 时间戳 + 序号（用于去重）。"""
        with self._cond:
            return self._frame, self._ts, self._seq

    @property
    def size(self):
        with self._cond:
            return self._size

    @property
    def decode_ms(self):
        """平均每帧解码耗时（含转 BGR），用于区分 PC 解码与设备编码瓶颈。"""
        if not self._dec_times:
            return 0.0
        return sum(self._dec_times) / len(self._dec_times)

    def wait_frame(self, last_seq, timeout=2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self._stop.is_set(),
                                timeout=timeout)
            return self._frame, self._ts, self._seq

    @property
    def queue_len(self):
        with self._cond:
            return len(self._queue)

    def worst_second(self):
        """最近 4 秒内任意 1 秒滑窗的最少出帧数（采集连续性指标）。

        60fps 满速时应为 ~60；出现 55 以下说明某一秒设备真的少给了帧。
        只统计完整落在数据范围内的窗口（deque 最旧一帧往回不够 1s 的
        窗口是被截断的，不参与取最小，否则恒返回 ~1）。"""
        ts = sorted(self.frame_times)
        if len(ts) < 2:
            return len(ts)
        worst = None
        j = 0
        for i in range(len(ts)):
            while ts[j] < ts[i] - 1.0:
                j += 1
            if ts[i] - 1.0 >= ts[0]:  # 窗口完整才统计
                worst = i - j + 1 if worst is None else min(worst, i - j + 1)
        return worst if worst is not None else len(ts)

    def pop_due(self, timeout=1.0):
        """缓冲模式取帧：返回最旧一帧已到放送时刻（采集时刻+buffer_s<=现在）的帧。

        每帧只取一次且按序放送——采集端突发/停顿被队列吸收，
        渲染端拿到的是等间隔的平滑帧流。超时返回 None。"""
        deadline = time.time() + timeout
        while not self._stop.is_set():
            with self._cond:
                due = time.time() - self.buffer_s
                if self._queue and self._queue[0][1] <= due:
                    seq, ts, img = self._queue.popleft()
                    return img, ts, seq
                # 睡到下一帧到期时刻（条件变量，新帧到达即唤醒）
                if self._queue:
                    wait = self._queue[0][1] + self.buffer_s - time.time()
                    self._cond.wait(min(max(wait, 0.001), 0.05))
                else:
                    self._cond.wait(0.05)
            if time.time() >= deadline:
                return None
        return None

    def pop_due_latest(self, timeout=1.0):
        """定速放送取帧：返回已到放送时刻的最新一帧，丢弃中间过期帧。

        配合输出定速节拍使用：一拍内至多渲染一帧，节奏稳定优先于
        帧数完整——落后时丢中间帧而不是连发补帧（直播抓窗口场景，
        连发就是跳帧）。丢弃数计入 self.dropped。
        timeout=0 为非阻塞轮询：无到期帧立即返回 None。超时返回 None。"""
        if timeout <= 0:
            with self._cond:
                due = time.time() - self.buffer_s
                if self._queue and self._queue[0][1] <= due:
                    item = None
                    n_due = 0
                    while self._queue and self._queue[0][1] <= due:
                        item = self._queue.popleft()
                        n_due += 1
                    self.dropped += max(0, n_due - 1)
                    seq, ts, img = item
                    return img, ts, seq
            return None
        deadline = time.time() + timeout
        while not self._stop.is_set():
            with self._cond:
                due = time.time() - self.buffer_s
                if self._queue and self._queue[0][1] <= due:
                    item = None
                    n_due = 0
                    while self._queue and self._queue[0][1] <= due:
                        item = self._queue.popleft()
                        n_due += 1
                    self.dropped += max(0, n_due - 1)
                    seq, ts, img = item
                    return img, ts, seq
                if self._queue:
                    wait = self._queue[0][1] + self.buffer_s - time.time()
                    self._cond.wait(min(max(wait, 0.001), 0.05))
                else:
                    self._cond.wait(0.05)
            if time.time() >= deadline:
                return None
        return None

    def pop_due_oldest(self):
        """非阻塞：仅当最旧帧已到放送时刻时取出这一帧（每拍至多一帧）。

        90Hz 屏幕按 60fps 采集时帧间隔是 11/22ms 交替的节拍模式，
        一拍取最新会把成对到期的帧丢一半——缓冲队列的意义就是吸收这种
        采集节拍与输出节拍的差异：每拍只放一帧，延迟恒定、节奏均匀。
        采集持续快于输出时由入队侧的 queue_max 丢最旧帧兜底。
        无到期帧返回 None。"""
        with self._cond:
            due = time.time() - self.buffer_s
            if self._queue and self._queue[0][1] <= due:
                seq, ts, img = self._queue.popleft()
                return img, ts, seq
        return None

    # ---------------- 内部 ----------------
    def _start_server(self):
        # 清理设备上残留的 scrcpy 服务端：异常退出（拔线/强杀 adb）会留下
        # 僵尸 app_process 占用 localabstract:scrcpy，新客户端连上即被关闭
        # （表现为采集 0fps + "socket closed"）。[r] 写法防止 pkill 匹配到
        # 携带同样字符串的 adb shell 自身。
        subprocess.run([self.adb_path, "-s", self.serial, "shell",
                        "pkill -f 'com.genymobile.scrcpy.Serve[r]' || true"],
                       capture_output=True, timeout=10)
        subprocess.run([self.adb_path, "-s", self.serial, "push",
                        self.jar_path, REMOTE_JAR],
                       capture_output=True, timeout=60, check=False)
        subprocess.run([self.adb_path, "-s", self.serial, "forward",
                        f"tcp:{self.port}", "localabstract:scrcpy"],
                       capture_output=True, timeout=30, check=True)
        args = [
            "shell",
            f"CLASSPATH={REMOTE_JAR}",
            "app_process", "/", "com.genymobile.scrcpy.Server", SERVER_VERSION,
            "log_level=info",
            "video=true",
            f"audio={'true' if self.audio else 'false'}",
            "audio_codec=opus",
            f"audio_source={self.audio_source}",
            "control=false",
            f"max_size={self.max_size}",
            f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bitrate}",
            "tunnel_forward=true",
            "send_dummy_byte=false",
            "send_device_meta=false",
            "send_stream_meta=true",
            "send_frame_meta=true",
            # 连接时唤醒设备：屏幕熄灭启动会采到全黑/0fps（stay_awake 只能
            # 保持亮屏，不能唤醒已熄灭的屏幕）；已在游玩时无副作用
            "power_on=true",
            "cleanup=false",
            # 采集期间保持屏幕常亮：息屏=采集 0fps，直播中途休眠就是断流
            "stay_awake=true",
        ]
        if self.audio:
            # Android 15+：采集音频的同时保留本机输出（蓝牙耳机/扬声器）。
            # 否则 MIUI 会把媒体音频独占路由到捕获管道，本机全部无声。
            args.append("audio_dup=true")
        self._proc = subprocess.Popen(
            [self.adb_path, "-s", self.serial] + args,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )
        threading.Thread(target=self._drain_log, daemon=True).start()

    def _drain_log(self):
        try:
            for line in self._proc.stderr:
                self.server_log.append(line.decode("utf-8", "ignore").rstrip())
        except Exception:
            pass

    def _wait_listening(self, timeout=12.0):
        """等 scrcpy-server 真正监听 localabstract:scrcpy 后再连接，
        避免 adb forward 的重试连接被服务器当作第一个（视频）连接。"""
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stop.is_set():
            try:
                out = subprocess.run(
                    [self.adb_path, "-s", self.serial, "shell",
                     "cat /proc/net/unix"], capture_output=True, timeout=5
                ).stdout.decode("utf-8", "ignore")
                if "scrcpy" in out:
                    time.sleep(0.05)
                    return True
            except Exception:
                pass
            time.sleep(0.1)
        return False

    def _tcp(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=3)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def _open_streams(self):
        """server 要按顺序接受视频、音频两个连接后才开始写数据，
        所以两个 socket 必须都连上再读；出错则整体重试。返回 (video, audio)。"""
        last = None
        for _ in range(12):
            v = a = None
            try:
                v = self._tcp()
                if self.audio:
                    a = self._tcp()
                v.settimeout(3)
                codec_id = struct.unpack(">I", _read_exact(v, 4))[0]
                if codec_id != 0x68323634:  # 'h264'
                    raise RuntimeError(f"视频编码不是 H264: 0x{codec_id:08x}")
                w, h = self._read_session_meta(v)
                v.settimeout(None)
                if a is not None:
                    a.settimeout(None)
                self._set_size(w, h)
                return v, a
            except (OSError, EOFError, RuntimeError) as e:
                last = e
                for s in (v, a):
                    if s is not None:
                        try:
                            s.close()
                        except Exception:
                            pass
                time.sleep(0.3)
        raise RuntimeError(f"scrcpy 建流失败: {last}")

    def _read_session_meta(self, sock):
        flags, w, h = struct.unpack(">III", _read_exact(sock, 12))
        if not (flags & 0x80000000):
            raise RuntimeError(f"非预期的会话头: {flags:08x}")
        return w, h

    def run(self):
        try:
            self._start_server()
            if not self._wait_listening():
                raise RuntimeError("scrcpy 服务未监听（server 可能启动失败）")
            self._video_sock, self._audio_sock = self._open_streams()

            if self.audio and self._audio_sock is not None:
                threading.Thread(target=self._audio_loop, daemon=True).start()

            threading.Thread(target=self._decode_loop, daemon=True).start()
            self._video_loop()
        except Exception as e:
            # 主动停止时 socket 被 stop() 关闭，读循环报 EOFError 属正常退出
            if not self._stop.is_set():
                self.last_error = str(e)
        finally:
            self.stop()

    def _set_size(self, w, h):
        with self._cond:
            self._size = (w, h)
            if self.on_size:
                try:
                    self.on_size(w, h)
                except Exception:
                    pass

    def _video_loop(self):
        # 读包线程：只收包入队，绝不做解码等重活——socket 始终有人读。
        sock = self._video_sock
        while not self._stop.is_set():
            header = _read_exact(sock, 12)
            if self._stop.is_set():
                break
            pts_flags, size = struct.unpack(">QI", header)
            if pts_flags & 0x8000000000000000:
                # 会话元数据（旋转/尺寸变化）: [flags, w] 已读入 pts_flags，h 在 size 里
                w2 = pts_flags & 0xFFFFFFFF
                h2 = size
                self._set_size(w2, h2)
                continue
            payload = _read_exact(sock, size)
            pts_us = pts_flags & PTS_MASK
            now = time.time()
            is_config = bool(pts_flags & PACKET_FLAG_CONFIG)
            if not is_config:
                d = now - pts_us / 1e6
                if self._pts_delay is None or d < self._pts_delay:
                    self._pts_delay = d
            with self._pkt_cond:
                self._pkt_queue.append((pts_us, is_config, payload))
                # 兜底防内存膨胀：积压超过 ~5 秒的包丢最旧的
                while len(self._pkt_queue) > 300:
                    self._pkt_queue.popleft()
                self._pkt_cond.notify()

    def _decode_loop(self):
        # 解码线程：多线程解码 + cv2 SIMD 色彩转换。
        # 降优先级：解码可以等，音频播放和主循环节拍不能等。
        _set_thread_prio(-1)
        codec = av.CodecContext.create("h264", "r")
        codec.thread_type = CODEC_CFG[0]
        codec.thread_count = CODEC_CFG[1]
        n = 0
        t0 = time.time()
        pending_pts = deque()  # 已送入解码器但尚未出帧的包 PTS（FIFO）
        while not self._stop.is_set():
            with self._pkt_cond:
                if not self._pkt_queue:
                    self._pkt_cond.wait(timeout=0.2)
                    continue
                pts_us, is_config, payload = self._pkt_queue.popleft()

            # parse() 必须保留：它把 SPS/PPS 提取为 extradata，直接 decode
            # 裸 payload 会因缺少配置报 Invalid data。
            for packet in codec.parse(payload):
                if not is_config:
                    pending_pts.append(pts_us)
                td0 = time.perf_counter()
                for frame in codec.decode(packet):
                    yuv = frame.to_ndarray(format="yuv420p")
                    img = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                    self._dec_times.append((time.perf_counter() - td0) * 1000)
                    now = time.time()
                    # 多线程解码是流水线：吐出的帧对应更早送入的包，按 FIFO
                    # 取该帧真正的采集 PTS（配置包不出帧，不在队列里）。
                    fpts = pending_pts.popleft() if pending_pts else pts_us
                    # 用设备端采集时间 + 传输延迟，得到这一帧对应的“墙钟时刻”
                    if self._pts_delay is not None:
                        frame_ts = fpts / 1e6 + self._pts_delay
                        if frame_ts > now:
                            frame_ts = now
                    else:
                        frame_ts = now
                    with self._cond:
                        self._frame = img
                        self._ts = frame_ts
                        self._seq += 1
                        if self._queue_max:
                            self._queue.append((self._seq, frame_ts, img))
                            while len(self._queue) > self._queue_max:
                                self._queue.popleft()
                                self.dropped += 1  # 采集持续快于输出：丢最旧帧封顶延迟
                        self.frame_times.append(time.time())
                        if self._last_frame_wall is not None:
                            gap_ms = (time.time() - self._last_frame_wall) * 1000
                            if gap_ms > 34:  # 相邻帧缺拍（60fps 正常间隔 11/22ms）
                                self.gap_events += 1
                                if gap_ms > self.max_gap_ms:
                                    self.max_gap_ms = gap_ms
                        self._last_frame_wall = time.time()
                        if self._last_frame_pts is not None:
                            if frame_ts - self._last_frame_pts > 0.026:
                                self.pts_gaps += 1
                        self._last_frame_pts = frame_ts
                        self._cond.notify_all()
                    n += 1
                    dt = now - t0
                    if dt >= 2.0:
                        self.fps = n / dt
                        n = 0
                        t0 = now

    # ---------------- 音频 ----------------
    def _audio_loop(self):
        try:
            import sounddevice as sd
            codec_id = struct.unpack(">I", _read_exact(self._audio_sock, 4))[0]
            if codec_id != 0x6F707573:  # 'opus'
                raise RuntimeError(f"音频编码不是 OPUS: 0x{codec_id:08x}")
            decoder = av.CodecContext.create("opus", "r")
            # 声卡缓冲加深到 ~80ms：配合“到点才写”的调度，给写入留出余量，
            # 避免调度抖动造成声卡欠载爆音/断音。
            stream = sd.OutputStream(samplerate=48000, channels=2,
                                     dtype="float32", latency=0.08,
                                     device=self.audio_device)
            stream.start()
            self._audio_stream = stream
            threading.Thread(target=self._audio_player, args=(stream,),
                             daemon=True).start()
            sock = self._audio_sock
            while not self._stop.is_set():
                header = _read_exact(sock, 12)
                pts_flags, size = struct.unpack(">QI", header)
                payload = _read_exact(sock, size)
                if pts_flags & PACKET_FLAG_CONFIG or pts_flags & 0x8000000000000000:
                    continue
                pts_us = pts_flags & PTS_MASK
                for frame in decoder.decode(av.Packet(payload)):
                    arr = frame.to_ndarray()
                    if arr.ndim == 3:
                        arr = arr[0]
                    # PyAV 的 float32 音频是 (声道, 采样点)，转成 (采样点, 声道)
                    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > 2:
                        arr = arr.T
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    if arr.dtype != np.float32:
                        arr = arr.astype(np.float32)
                    if arr.shape[-1] == 1:
                        arr = np.repeat(arr, 2, axis=1)
                    rms = float(np.sqrt((arr ** 2).mean()))
                    if rms > self.audio_rms:
                        self.audio_rms = rms
                    # 播放时刻锁在设备采集时间轴上（与视频同一 PTS 域 +
                    # 同一传输基线）：传输停顿只会让包晚到，不会改变它在
                    # 时间轴上的位置——3s 缓冲期内音画对齐不受抖动影响。
                    # 之前用到达时刻，停顿后音频相对视频永久错位（忽快忽慢）。
                    if self._pts_delay is not None:
                        due = pts_us / 1e6 + self._pts_delay + self.audio_delay
                    else:
                        due = time.time() + self.audio_delay
                    with self._audio_cond:
                        self._audio_queue.append((due, np.ascontiguousarray(arr)))
                        while len(self._audio_queue) > 500:
                            self._audio_queue.popleft()
                        self._audio_cond.notify_all()
        except Exception as e:
            # 音频失败不影响画面
            self.audio_error = str(e)
            self.audio = False
        finally:
            try:
                if self._audio_stream:
                    self._audio_stream.stop()
                    self._audio_stream.close()
            except Exception:
                pass

    def _audio_player(self, stream):
        """按调度时间播放，实现固定的音频延迟（用于对齐游戏内 OFFSET）。
        高优先级线程；过期块宽限到 300ms 内仍然播放（晚放远好于断音），
        只有彻底跟不上的积压才丢弃（计数到 audio_dropped）。"""
        _set_thread_prio(1)
        while not self._stop.is_set():
            item = None
            with self._audio_cond:
                now = time.time()
                # 丢掉彻底过期的积压，把延迟锁定在 audio_delay 附近
                while self._audio_queue and self._audio_queue[0][0] < now - 0.30:
                    self._audio_queue.popleft()
                    self.audio_dropped += 1
                if self._audio_queue:
                    due = self._audio_queue[0][0]
                    if due <= now:
                        item = self._audio_queue.popleft()
                    else:
                        self._audio_cond.wait(min(due - now, 0.05))
                        continue
                else:
                    self._audio_cond.wait(0.05)
                    continue
            stream.write(item[1])
