"""Встроенный HTTP-сервер предпросмотра (MJPEG `/stream` и JPEG `/snapshot`) для vision."""
from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from riverml.vision.capture import RoiBox

_ROI_COLORS: dict[str, tuple[int, int, int]] = {
    "water": (255, 160, 0),
    "gray": (200, 200, 200),
    "checker": (0, 200, 0),
    "surface": (0, 220, 255),
}
_BOUNDARY = "frame"


def draw_rois_overlay(frame: np.ndarray, rois: Mapping[str, RoiBox]) -> np.ndarray:
    """Возвращает копию кадра с нарисованными прямоугольниками ROI и подписями."""
    canvas = frame.copy()
    h_img, w_img = canvas.shape[:2]
    for name, (x, y, w, h) in rois.items():
        color = _ROI_COLORS.get(name, (0, 200, 255))
        x1 = max(0, min(int(x), w_img - 1))
        y1 = max(0, min(int(y), h_img - 1))
        x2 = max(x1 + 1, min(int(x) + int(w), w_img - 1))
        y2 = max(y1 + 1, min(int(y) + int(h), h_img - 1))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text_y = y1 - 6 if y1 >= 18 else min(h_img - 4, y1 + 16)
        cv2.putText(
            canvas,
            name,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def encode_jpeg(
    frame: np.ndarray,
    *,
    quality: int = 70,
    rois: Mapping[str, RoiBox] | None = None,
    draw_roi: bool = False,
) -> bytes:
    """Кодирует кадр BGR в JPEG с заданным качеством (опционально поверх рисует ROI)."""
    img = draw_rois_overlay(frame, rois) if (draw_roi and rois) else frame
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Не удалось закодировать кадр в JPEG")
    return buf.tobytes()


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PreviewServer:
    """Потоковый HTTP-сервер предпросмотра: `/stream` (MJPEG) и `/snapshot` (JPEG)."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8090,
        fps: float = 8.0,
        jpeg_quality: int = 70,
        rois: Mapping[str, RoiBox] | None = None,
        draw_roi: bool = False,
    ) -> None:
        self.host = host
        self.requested_port = int(port)
        self.fps = max(1.0, min(30.0, float(fps)))
        self.jpeg_quality = int(jpeg_quality)
        self.rois = dict(rois) if rois is not None else None
        self.draw_roi = bool(draw_roi)

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0

        self._httpd: _ReuseThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = self.requested_port

    def update(self, frame: np.ndarray) -> None:
        """Обновляет последний кадр для `/snapshot` и `/stream` без изменения исходного массива."""
        jpeg = encode_jpeg(
            frame,
            quality=self.jpeg_quality,
            rois=self.rois,
            draw_roi=self.draw_roi,
        )
        with self._cond:
            self._latest_jpeg = jpeg
            self._frame_seq += 1
            self._cond.notify_all()

    def get_snapshot(self, wait_timeout_s: float = 0.0) -> bytes | None:
        """Возвращает последний закодированный JPEG или `None`, если кадров ещё не было."""
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        with self._cond:
            while self._latest_jpeg is None and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            return self._latest_jpeg

    def start(self) -> PreviewServer:
        """Запускает HTTP-сервер в фоновом потоке-демоне."""
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        preview = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _send_cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    body = (
                        b"<!doctype html><html><body style='margin:0;background:#111'>"
                        b"<img src='/stream' style='max-width:100%;height:auto'/></body></html>"
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self._send_cors()
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/snapshot":
                    data = preview.get_snapshot(wait_timeout_s=0.5)
                    if data is None:
                        msg = b"No frame captured yet"
                        self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(msg)))
                        self._send_cors()
                        self.end_headers()
                        self.wfile.write(msg)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self._send_cors()
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={_BOUNDARY}")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Connection", "close")
                    self._send_cors()
                    self.end_headers()

                    interval = 1.0 / preview.fps
                    try:
                        while not preview._stop_event.is_set():
                            t_start = time.monotonic()
                            data = preview.get_snapshot(wait_timeout_s=interval)
                            if data is not None:
                                header = (
                                    f"--{_BOUNDARY}\r\n"
                                    f"Content-Type: image/jpeg\r\n"
                                    f"Content-Length: {len(data)}\r\n\r\n"
                                ).encode("ascii")
                                self.wfile.write(header)
                                self.wfile.write(data)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                            elapsed = time.monotonic() - t_start
                            wait_left = interval - elapsed
                            if wait_left > 0:
                                preview._stop_event.wait(wait_left)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Length", "0")
                self._send_cors()
                self.end_headers()

        self._httpd = _ReuseThreadingHTTPServer((self.host, self.requested_port), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="riverml-vision-preview",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Останавливает HTTP-сервер и закрывает сокет."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> PreviewServer:
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()
