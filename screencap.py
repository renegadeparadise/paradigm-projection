import subprocess
import threading
import time

import cv2
import numpy as np


class ScreenCapture(threading.Thread):
    """循环执行 adb exec-out screencap 抓取画面帧。"""

    def __init__(self, adb_path, serial):
        super().__init__(daemon=True)
        self.adb_path = adb_path
        self.serial = serial
        self._lock = threading.Lock()
        self._frame = None      # BGR ndarray
        self._ts = 0.0
        self.fps = 0.0
        self.last_error = None
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    @property
    def latest(self):
        with self._lock:
            return self._frame, self._ts

    def run(self):
        n = 0
        t0 = time.time()
        while not self._stop.is_set():
            try:
                frame = self._grab_once()
                if frame is not None:
                    with self._lock:
                        self._frame = frame
                        self._ts = time.time()
                    n += 1
                    dt = time.time() - t0
                    if dt >= 2.0:
                        self.fps = n / dt
                        n = 0
                        t0 = time.time()
                else:
                    time.sleep(0.2)
            except Exception as e:
                self.last_error = str(e)
                time.sleep(1.0)

    def _grab_once(self):
        cmd = [self.adb_path, "-s", self.serial, "exec-out", "screencap", "-p"]
        p = subprocess.run(cmd, capture_output=True, timeout=15)
        if p.returncode != 0 or not p.stdout:
            self.last_error = p.stderr.decode("utf-8", "ignore").strip()
            return None
        arr = np.frombuffer(p.stdout, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
