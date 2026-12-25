"""Serve the rendered camera frame to browsers on the local network."""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


PREVIEW_PAGE = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Assembly assistant</title>
<style>
html,body{margin:0;background:#080a0c;height:100%;overflow:hidden}
body{height:100dvh} img{width:100%;height:100%;object-fit:contain;display:block}
button{position:fixed;right:max(12px,env(safe-area-inset-right));bottom:max(12px,env(safe-area-inset-bottom));padding:8px 14px;border:0;border-radius:20px;color:white;background:#17191de6}
:fullscreen button,:-webkit-full-screen button{display:none}
@media(display-mode:standalone){button{display:none}}
</style></head><body><img src="/stream" alt="Live assembly guidance">
<button type="button">Full screen</button>
<script>
const root = document.documentElement;
const button = document.querySelector("button");
async function expand() {
    if (document.fullscreenElement || document.webkitFullscreenElement) return;
    try {
        if (root.requestFullscreen) await root.requestFullscreen({navigationUI:"hide"});
        else if (root.webkitRequestFullscreen) root.webkitRequestFullscreen();
        else throw new Error();
    } catch {
        button.textContent = "Try Add to Home Screen";
    }
}
button.onclick = expand;
document.querySelector("img").onclick = expand;
</script></body></html>""".encode("utf-8")


class FrameStream:
    def __init__(self, port=8080):
        self.condition = threading.Condition()
        self.jpeg = None
        self.sequence = 0
        self.viewers = 0
        self.closed = False
        self.last_encoded = 0.0
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == '/':
                    page = PREVIEW_PAGE
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                    return
                if self.path != '/stream':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                sequence = -1
                with stream.condition:
                    stream.viewers += 1
                try:
                    while True:
                        with stream.condition:
                            stream.condition.wait_for(
                                lambda: stream.closed or (
                                    stream.jpeg is not None and stream.sequence != sequence
                                )
                            )
                            if stream.closed:
                                return
                            jpeg, sequence = stream.jpeg, stream.sequence
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n'
                                         + f'Content-Length: {len(jpeg)}\r\n\r\n'.encode()
                                         + jpeg + b'\r\n')
                        self.wfile.flush()
                except (ConnectionError, OSError):
                    return
                finally:
                    with stream.condition:
                        stream.viewers -= 1
                        if not stream.viewers:
                            stream.jpeg = None

        self.server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
                connection.connect(('192.0.2.1', 80))
                address = connection.getsockname()[0]
        except OSError:
            address = socket.gethostbyname(socket.gethostname())
        print(f'Phone preview: http://{address}:{self.server.server_port}')

    def publish(self, frame):
        with self.condition:
            if not self.viewers:
                return
        now = time.monotonic()
        if now - self.last_encoded < 1 / 15:
            return
        self.last_encoded = now
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if ok:
            with self.condition:
                self.jpeg = encoded.tobytes()
                self.sequence += 1
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=2)
        self.server.server_close()
