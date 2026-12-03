"""Dependency-free HTTP embedding server (stdlib ``http.server``).

Endpoints
---------
``GET /health``
    Returns ``{"status": "ok", "dim": 768}``.
``POST /embed``
    ``{"texts": [...], "task": "search result", "dim": 768, "as_query": true}``
``POST /embed_image``
    ``{"images": [base64, ...], "text": optional, "task": ..., "dim": ...}``
``POST /embed_audio``
    ``{"audio": [base64 WAV, ...], "task": ..., "dim": ...}``
``POST /embed_video``
    ``{"frames": [base64, ...], "timestamps": [0, 1, ...], "task": ..., "dim": ...}``
``POST /embed_interleaved``
    ``{"text": "...", "images": [base64, ...], "audio": [base64 WAV, ...]}``

Base64 payloads are raw file bytes (PNG/JPEG for images, 16-bit PCM WAV for
audio).  The server is intentionally small; use a production ASGI server for
high-throughput deployments.
"""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from .encoder import EmbeddingEncoder
from .preprocess import prepare_audio, prepare_video, read_wav


class EmbeddingRequestHandler(BaseHTTPRequestHandler):
    encoder: Optional[EmbeddingEncoder] = None
    # A single eval-mode model is shared by all request threads.  PyTorch
    # modules are read-only in eval mode, but accelerator streams and some
    # attention kernels are not re-entrant; serialise forward passes.
    inference_lock = threading.Lock()

    def log_message(self, fmt: str, *args) -> None:  # quieter default logging
        print(f"[server] {self.address_string()} {fmt % args}", flush=True)

    def _send(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode())

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == "/health":
            self._send({"status": "ok", "dim": self.encoder.model.config.text_config.embedding_dim})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._body()
            route = self.path.split("?")[0]
            with self.inference_lock:
                embeddings = self._dispatch(route, body)
            if embeddings is None:
                self._send({"error": "not found"}, 404)
                return
            self._send(
                {
                    "embeddings": embeddings.tolist(),
                    "dim": int(embeddings.shape[-1]),
                    "count": int(embeddings.shape[0]),
                }
            )
        except Exception as error:  # keep the server alive and report the cause
            self._send({"error": f"{type(error).__name__}: {error}"}, 400)

    def _dispatch(self, route: str, body: Dict[str, Any]):
        if route == "/embed":
            return self.encoder.encode_texts(
                body["texts"],
                task=body.get("task"),
                as_query=body.get("as_query", True),
                truncate_dim=body.get("dim"),
                batch_size=int(body.get("batch_size", 32)),
            )
        if route == "/embed_image":
            images = [Image.open(io.BytesIO(base64.b64decode(b))) for b in body["images"]]
            if body.get("text"):
                return self.encoder.encode_interleaved(
                    body["text"],
                    images=images,
                    task=body.get("task"),
                    truncate_dim=body.get("dim"),
                )
            return self.encoder.encode_images(
                images, task=body.get("task"), truncate_dim=body.get("dim")
            )
        if route == "/embed_audio":
            clips = [read_wav(base64.b64decode(b)) for b in body["audio"]]
            items = [
                prepare_audio(waveform, rate, self.encoder.config.audio_config)
                for waveform, rate in clips
            ]
            return self.encoder.encode_audio(
                items, task=body.get("task"), truncate_dim=body.get("dim")
            )
        if route == "/embed_video":
            frames = [
                Image.open(io.BytesIO(base64.b64decode(b))) for b in body["frames"]
            ]
            video = prepare_video(
                frames,
                body["timestamps"],
                self.encoder.config,
                soft_tokens_per_frame=body.get("soft_tokens"),
            )
            return self.encoder.encode_videos(
                [video], task=body.get("task"), truncate_dim=body.get("dim")
            )
        if route == "/embed_interleaved":
            images = [
                Image.open(io.BytesIO(base64.b64decode(b)))
                for b in body.get("images", [])
            ]
            audio = [read_wav(base64.b64decode(b)) for b in body.get("audio", [])]
            items = [
                prepare_audio(waveform, rate, self.encoder.config.audio_config)
                for waveform, rate in audio
            ]
            return self.encoder.encode_interleaved(
                body["text"],
                images=images,
                audio=items,
                task=body.get("task"),
                truncate_dim=body.get("dim"),
            )
        return None

    @classmethod
    def factory(cls, encoder: EmbeddingEncoder):
        return type("BoundHandler", (cls,), {"encoder": encoder})


def serve(encoder: EmbeddingEncoder, host: str = "127.0.0.1", port: int = 8091) -> None:
    handler = EmbeddingRequestHandler.factory(encoder)
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    print(f"serving EmbeddingGemma 2 on http://{host}:{port}", flush=True)
    server.serve_forever()


__all__ = ["EmbeddingRequestHandler", "serve"]
