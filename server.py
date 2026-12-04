import threading
import time

from flask import Flask, Response

INDEX_HTML = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>范式：起源 · 触摸投影</title>
<style>
  html, body { margin:0; padding:0; height:100%; background:#000; overflow:hidden; }
  #view { width:100vw; height:100vh; object-fit:contain; display:block; }
  #hud { position:fixed; top:6px; left:10px; color:#0f0; font:12px monospace;
         text-shadow:0 0 4px #000; z-index:2; pointer-events:none; white-space:pre; }
  #btn { position:fixed; right:10px; bottom:10px; z-index:3; padding:6px 12px;
         background:#222; color:#eee; border:1px solid #555; border-radius:6px; font-size:14px; }
</style>
</head>
<body>
<div id="hud"></div>
<img id="view" src="/stream" alt="">
<button id="btn" onclick="toggleFs()">全屏</button>
<script>
const img = document.getElementById('view');
const hud = document.getElementById('hud');
let frames = 0, t0 = performance.now();
img.onload = () => { frames++; };
setInterval(() => {
  const dt = (performance.now() - t0) / 1000;
  hud.textContent = 'fps ' + (frames / dt).toFixed(1);
  frames = 0; t0 = performance.now();
}, 2000);
// 断流自动重连
setInterval(() => { if (!img.complete || img.naturalWidth === 0) img.src = '/stream?ts=' + Date.now(); }, 3000);
function toggleFs() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{});
  else document.exitFullscreen();
}
</script>
</body>
</html>
"""


class StreamServer:
    """把合成后的 JPEG 帧通过 MJPEG 推送，平板浏览器打开即可观看。"""

    def __init__(self, host="0.0.0.0", port=8123):
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._jpeg = None
        self.app = Flask("touchstream")
        self.app.add_url_rule("/", view_func=self._index)
        self.app.add_url_rule("/stream", view_func=self._stream)
        self._thread = None

    def push(self, jpeg_bytes):
        with self._lock:
            self._jpeg = jpeg_bytes

    def _latest(self):
        with self._lock:
            return self._jpeg

    def _index(self):
        return INDEX_HTML

    def _stream(self):
        def gen():
            boundary = b"--frame\r\n"
            while True:
                data = self._latest()
                if data is None:
                    time.sleep(0.1)
                    continue
                yield boundary + b"Content-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
                time.sleep(1 / 30)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    def start(self):
        self._thread = threading.Thread(
            target=lambda: self.app.run(host=self.host, port=self.port,
                                        threaded=True, use_reloader=False),
            daemon=True,
        )
        self._thread.start()
