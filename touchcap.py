import re
import socket
import subprocess
import threading
import time
from collections import deque

import numpy as np

TRACKING_UP = 0xFFFFFFFF


class TouchMapper:
    """raw 触摸坐标 -> 当前显示坐标（像素，随旋转）。

    有校准矩阵时优先用校准；否则按 Android InputReader 的旋转公式换算：
      rot 0: (x, y)
      rot 1: (y, W - x)
      rot 2: (W - x, H - y)
      rot 3: (H - y, x)
    """

    def __init__(self, nat_w, nat_h, raw_max_x, raw_max_y, rotation_fn, calib=None,
                 calib_rotation=None):
        self.nat_w = nat_w
        self.nat_h = nat_h
        self.raw_max_x = raw_max_x
        self.raw_max_y = raw_max_y
        self.rotation_fn = rotation_fn
        self.calib = calib
        self.calib_rotation = calib_rotation

    def __call__(self, rx, ry):
        use_calib = (self.calib is not None and
                     (self.calib_rotation is None or
                      self.calib_rotation == self.rotation_fn()))
        if use_calib:
            m = self.calib
            x = m[0][0] * rx + m[0][1] * ry + m[0][2]
            y = m[1][0] * rx + m[1][1] * ry + m[1][2]
            w = m[2][0] * rx + m[2][1] * ry + m[2][2]
            if abs(w) > 1e-9:
                return int(x / w), int(y / w)
        px = rx * self.nat_w / self.raw_max_x
        py = ry * self.nat_h / self.raw_max_y
        rot = self.rotation_fn()
        if rot == 1:
            return int(py), int(self.nat_w - px)
        if rot == 2:
            return int(self.nat_w - px), int(self.nat_h - py)
        if rot == 3:
            return int(self.nat_h - py), int(px)
        return int(px), int(py)


def load_calibration(path="calibration.json", nat_w=None, nat_h=None, rotation=None):
    """读取校准矩阵；尺寸/旋转不匹配时返回 None。"""
    import json
    import os
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if nat_w is not None and data.get("nat_w") != nat_w:
            return None
        if nat_h is not None and data.get("nat_h") != nat_h:
            return None
        if rotation is not None and data.get("rotation") != rotation:
            return None
        return np.array(data["matrix"], dtype=np.float64)
    except Exception:
        return None


class TouchStore:
    """保存每个手指（tracking id）的历史轨迹，线程安全。"""

    def __init__(self, keep_seconds=10.0):
        self._lock = threading.Lock()
        self._touches = {}  # tid -> {"points": deque[(t, x, y)], "ended": t or None, "color": int}
        self._color_seq = 0
        self._keep = keep_seconds
        # 降采样到 60Hz：100ms 轨迹窗口内每指 ~6 个点，
        # 渲染端会做空间插值补齐为连续曲线，不影响视觉连贯；
        # 点击/滑动靠轨迹位移自然区分（点击无位移=只有亮点）。
        # 240Hz/120Hz 报点网格下都恰好取到 60Hz（每 4/2 个采样取 1 个）。
        self._min_dt = 1.0 / 60.0
        self.last_error = None

    def begin(self, tid):
        with self._lock:
            self._touches[tid] = {
                "points": deque(),
                "ended": None,
                "color": self._color_seq,
            }
            self._color_seq += 1

    def move(self, tid, x, y, t=None):
        now = time.time() if t is None else t
        with self._lock:
            t = self._touches.get(tid)
            if t is None:
                self._touches[tid] = {
                    "points": deque(),
                    "ended": None,
                    "color": self._color_seq,
                }
                self._color_seq += 1
                t = self._touches[tid]
            if t["ended"] is not None:
                t["points"].clear()
                t["ended"] = None
            pts = t["points"]
            # 距上次入轨不足 1/60s 的过密点直接丢弃，不增加信息量
            if pts and now - pts[-1][0] < self._min_dt:
                return
            pts.append((now, x, y))
            # 修剪过旧点：长时按住不松手时点数不会无界累积，
            # 避免每帧快照全扫几万点拖垮合成循环
            cutoff = now - self._keep
            while pts and pts[0][0] < cutoff:
                pts.popleft()

    def end(self, tid, t=None):
        now = time.time() if t is None else t
        with self._lock:
            t = self._touches.get(tid)
            if t is not None and t["ended"] is None:
                t["ended"] = now

    def snapshot(self, now, trail_seconds, ripple_seconds=0.8):
        """返回 [{tid, color, points, active, ended_t, last}]。
        points/last 只取 <= now（now=当前显示帧的采集时刻）的点：
        视频有延迟时，若不过滤上界，会把晚于画面时刻的“未来点”
        也画进轨迹，形成迟迟不消失的长画笔拖痕。"""
        cutoff = now - trail_seconds
        out = []
        with self._lock:
            dead = []
            for tid, t in self._touches.items():
                ended = t["ended"]
                # 松手晚于本帧时刻时，在该帧里仍算按住
                active = ended is None or ended > now
                past = [p for p in t["points"] if p[0] <= now]
                pts = [p for p in past if p[0] >= cutoff]
                last = past[-1] if past else (t["points"][-1] if t["points"] else None)
                if not active and (now - ended) > ripple_seconds and not pts:
                    dead.append(tid)
                    continue
                if active or pts or (now - ended) <= ripple_seconds:
                    out.append({
                        "tid": tid,
                        "color": t["color"],
                        "points": pts,
                        "last": last,
                        "active": active,
                        "ended_t": ended,
                    })
            for tid in dead:
                del self._touches[tid]
        return out


class TouchListener(threading.Thread):
    """采集触摸事件写入 TouchStore。

    两条传输通道：
    - wifi（默认）：设备端 `getevent -t | nc <PC_IP>` 直连 TCP，走局域网，
      与 USB 上的视频流完全隔离——触摸洪流不再堵住 adb/USB 视频通道；
    - usb：adb shell getevent 管道（兜底，与视频共用 adb 链路）。
    """

    def __init__(self, adb_path, serial, device_path, raw_max_x, raw_max_y,
                 store, mapper, transport="usb", pc_ip=None, wifi_port=27201):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self.device_path = device_path
        self.raw_max_x = raw_max_x
        self.raw_max_y = raw_max_y
        self.store = store
        self.mapper = mapper
        self.transport = transport
        self.pc_ip = pc_ip
        self.wifi_port = wifi_port
        self._delay = None
        self.last_delay_ms = 0.0
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        fails = 0
        while not self._stop.is_set():
            try:
                if self.transport == "wifi":
                    self._listen_wifi()
                else:
                    self._listen_usb()
                fails = 0
            except Exception as e:
                fails += 1
                if self.transport == "wifi" and fails >= 5:
                    # WiFi 通道持续失败（防火墙/nc 缺失），回退 USB adb 通道
                    self.transport = "usb"
                    self.store.last_error = f"WiFi 触摸通道失败，已回退 USB adb: {e}"
                else:
                    self.store.last_error = str(e)
            time.sleep(1.0)

    def _kill_stale(self):
        """清理设备上残留的 getevent 进程：异常退出后僵尸会继续占用事件流，
        重连后出现两路重复上报（轨迹画两遍）。[t] 写法防 pkill 自匹配。"""
        try:
            subprocess.run([self.adb_path, "-s", self.serial, "shell",
                            "pkill -f 'geteven[t]' || true"],
                           capture_output=True, timeout=10)
        except Exception:
            pass

    def _detect_pc_ip(self):
        """从设备 wlan0 的 IP 反推 PC 在同网段的局域网 IP。"""
        out = subprocess.run(
            [self.adb_path, "-s", self.serial, "shell",
             "ip addr show wlan0"], capture_output=True, timeout=5
        ).stdout.decode("utf-8", "ignore")
        m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", out)
        if not m:
            raise RuntimeError("设备 WiFi 未连接（wlan0 无 IP）")
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((m.group(1), self.wifi_port))
        pc_ip = s.getsockname()[0]
        s.close()
        return pc_ip

    # ---- WiFi 直连通道：getevent -t | nc <PC_IP>，与视频流物理隔离 ----
    def _listen_wifi(self):
        self._kill_stale()
        pc_ip = self.pc_ip or self._detect_pc_ip()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", self.wifi_port))
        srv.listen(1)
        srv.settimeout(1.0)
        proc = subprocess.Popen(
            [self.adb_path, "-s", self.serial, "shell",
             f"getevent -t {self.device_path} | nc {pc_ip} {self.wifi_port}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        conn = None
        try:
            deadline = time.time() + 8
            while conn is None and not self._stop.is_set():
                try:
                    conn, _ = srv.accept()
                    break
                except socket.timeout:
                    if proc.poll() is not None:
                        raise RuntimeError("设备端 getevent|nc 已退出（nc 不可用或连接失败）")
                    if time.time() > deadline:
                        raise RuntimeError("WiFi 触摸通道等待设备连接超时")
            if conn is None:
                return
            self.store.last_error = None
            self._consume_lines(conn.makefile("rb"))
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass
            srv.close()
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass

    # ---- USB 通道（兜底）：adb shell getevent -t 数字输出 ----
    def _listen_usb(self):
        self._kill_stale()
        cmd = [self.adb_path, "-s", self.serial, "shell",
               "getevent", "-t", self.device_path]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, bufsize=1)
        try:
            self._consume_lines(proc.stdout)
        finally:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except Exception:
                pass

    def _consume_lines(self, lines):
        """解析 getevent -t 数字输出行流（两种通道共用）。

        -t：带内核时间戳（事件真实发生时刻）；不带 -l：数字输出，
        设备端 toybox 免查表格式化、PC 端免字符串比较。
        输出形如: "[  ts ] /dev/input/eventN: 0003 0035 00001234"
        """
        slots = {}
        cur_slot = 0
        slots[cur_slot] = {"x": None, "y": None, "tid": None}
        for raw_line in lines:
            if self._stop.is_set():
                break
            parts = raw_line.split()
            if len(parts) < 5:
                continue
            try:
                typ = int(parts[-3], 16)
                code = int(parts[-2], 16)
                value = int(parts[-1], 16)
            except ValueError:
                continue
            ts_k = None
            if parts[0] == b"[":
                try:
                    ts_k = float(parts[1][:-1])
                except ValueError:
                    pass
            slot = slots.setdefault(cur_slot, {"x": None, "y": None, "tid": None})

            if typ == 0x03:  # EV_ABS
                if code == 0x2F:  # ABS_MT_SLOT
                    cur_slot = value
                    slots.setdefault(cur_slot, {"x": None, "y": None, "tid": None})
                elif code == 0x39:  # ABS_MT_TRACKING_ID
                    t_point = self._map_ts(ts_k)
                    if value in (-1, TRACKING_UP):
                        if slot["tid"] is not None:
                            self.store.end(slot["tid"], t_point)
                        slot["tid"] = None
                        slot["x"] = slot["y"] = None
                    else:
                        self.store.begin(value)
                        slot["tid"] = value
                elif code == 0x35:  # ABS_MT_POSITION_X
                    slot["x"] = value
                elif code == 0x36:  # ABS_MT_POSITION_Y
                    slot["y"] = value
            elif typ == 0x00 and code == 0x00:  # EV_SYN / SYN_REPORT
                t_point = self._map_ts(ts_k)
                for s in slots.values():
                    if s["tid"] is not None and s["x"] is not None and s["y"] is not None:
                        x, y = self.mapper(s["x"], s["y"])
                        self.store.move(s["tid"], x, y, t_point)

    def _map_ts(self, ts_k):
        """内核单调时钟 -> PC 墙钟（最小延迟映射）。
        last_delay_ms 记录高出最小值的管道延迟（诊断用，正常应 <50ms）。"""
        if ts_k is None:
            return None
        d = time.time() - ts_k
        if self._delay is None or d < self._delay:
            self._delay = d
        self.last_delay_ms = max(0.0, (d - self._delay) * 1000)
        return ts_k + self._delay
