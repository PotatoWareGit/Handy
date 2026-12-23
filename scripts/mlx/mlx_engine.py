#!/usr/bin/env python3
"""MLX transcription sidecar for Handy.

Spawned by the Rust backend as a persistent child process, one per loaded
model:

    mlx-venv/bin/python scripts/mlx/mlx_engine.py --model <abs path to model dir>

Two MLX engines live behind this one process protocol, picked from the model's
config.json:

- ``whisper``   — Whisper-family MLX checkpoints (``n_mels`` in the config,
  ``weights.safetensors``/``weights.npz``), run through ``mlx-whisper``.
- ``mlx_audio`` — Cohere Transcribe 2 MLX checkpoints (``model_type``
  ``cohere_asr_v2``, ``model*.safetensors``), run through ``mlx-audio``.

Wire protocol (all integers little-endian uint32):

    Rust -> sidecar frame:
        json_len  (4 bytes)  UTF-8 JSON command
        pcm_len   (4 bytes)  16 kHz mono float32 LE raw PCM
    sidecar -> Rust frame:
        json_len  (4 bytes)  UTF-8 JSON response

    Startup: one ready frame {"ok": true, "engine": ..., "arch": ...,
    "languages": [...], "supports_translate": ..., "supports_language_detect":
    ..., "supports_vocabulary": ..., "supports_initial_prompt": ...,
    "supports_long_form": ...} (or {"ok": false, "error": ...} and exit(1)).
    Commands: {"cmd": "transcribe", ...} and {"cmd": "shutdown"}.

fd 1 is a private protocol pipe: it is duplicated to `proto_out` first thing,
then fd 1 is pointed at stderr so no library (tqdm, tokenizers, warnings) can
ever corrupt the framing.
"""

import json
import os
import struct
import sys
import threading
import time

# Protocol limits: anything larger is a corrupt frame, not a real request.
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_PCM_BYTES = 512 * 1024 * 1024
SAMPLE_RATE = 16000

# The languages Cohere Transcribe 2 accepts (its prompt-token whitelist plus
# "auto"; the model card lists the same 14).
COHERE_V2_LANGUAGES = [
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
]


def _write_frame(out, payload):
    """Write one length-prefixed JSON frame, tolerating partial pipe writes."""
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    data = struct.pack("<I", len(body)) + body
    view = memoryview(data)
    while view:
        written = out.write(view)
        if written is None:  # unbuffered raw stream reports None on success
            break
        if written <= 0:
            raise BrokenPipeError("protocol pipe closed")
        view = view[written:]


def _read_exact(stream, n):
    """Read exactly n bytes; return None if the stream ends before any byte.

    Raises EOFError if the stream ends part-way through the requested bytes.
    """
    if n == 0:
        return b""
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if chunks:
                raise EOFError(f"stream ended after {n - remaining} of {n} bytes")
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _detect_backend(config):
    """Which engine a model directory's config describes, or None."""
    model_type = config.get("model_type")
    architectures = config.get("architectures") or []
    if model_type in ("cohere_asr_v2",) or any(
        "CohereAsrV2" in str(a) for a in architectures
    ):
        return "mlx_audio"
    if "n_mels" in config:
        return "whisper"
    return None


def _build_initial_prompt(prompt, vocabulary):
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    if isinstance(vocabulary, (list, tuple)):
        terms = [str(v).strip() for v in vocabulary if str(v).strip()]
        if terms:
            return ", ".join(terms)
    return None


class WhisperBackend:
    """Whisper through mlx-whisper (the n_mels + weights checkpoints)."""

    engine = "whisper"
    arch = "whisper"

    def __init__(self, model_dir):
        import mlx.core as mx
        from mlx_whisper.tokenizer import LANGUAGES
        from mlx_whisper.transcribe import ModelHolder

        self.model_dir = model_dir
        # Same dtype mlx_whisper.transcribe picks by default (fp16), so the
        # transcribe() call below hits ModelHolder's cache instead of reloading.
        ModelHolder.get_model(model_dir, mx.float16)
        self.languages = list(LANGUAGES.keys())

    def ready_fields(self):
        return {
            "engine": self.engine,
            "arch": self.arch,
            "languages": self.languages,
            "supports_translate": True,
            "supports_language_detect": True,
            "supports_vocabulary": True,
            "supports_initial_prompt": True,
            "supports_long_form": True,
        }

    def transcribe(self, request, pcm):
        import mlx_whisper
        import numpy as np

        audio = np.frombuffer(pcm, dtype="<f4")
        if audio.size == 0:
            raise ValueError("empty audio frame (pcm_len == 0)")

        language = request.get("language")
        if language is not None and not isinstance(language, str):
            raise ValueError("language must be null or a string")
        if language == "":
            language = None

        task = request.get("task") or "transcribe"
        if task not in ("transcribe", "translate"):
            raise ValueError(f"unsupported task: {task!r}")

        kwargs = {
            "path_or_hf_repo": self.model_dir,
            # `verbose=False` still prints a tqdm bar and the detected language
            # on every call; `None` keeps the worker's stderr clean.
            "verbose": None,
            "word_timestamps": False,
            "task": task,
        }
        if language is not None:
            kwargs["language"] = language

        prompt = _build_initial_prompt(request.get("prompt"), request.get("vocabulary"))
        if prompt is not None:
            kwargs["initial_prompt"] = prompt

        temperature = request.get("temperature")
        if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            kwargs["temperature"] = float(temperature)

        result = mlx_whisper.transcribe(audio, **kwargs)

        segments = []
        for seg in result.get("segments") or []:
            segments.append(
                {
                    "t0_ms": int(round(float(seg.get("start", 0.0)) * 1000.0)),
                    "t1_ms": int(round(float(seg.get("end", 0.0)) * 1000.0)),
                    "text": seg.get("text", ""),
                }
            )

        # mlx_whisper always reports the resolved language. Only surface it when
        # the caller asked us to auto-detect.
        detected = result.get("language") if language is None else None
        if detected is not None:
            detected = str(detected)

        return {
            "ok": True,
            "text": (result.get("text") or "").strip(),
            "language": detected,
            "segments": segments,
        }


class MlxAudioBackend:
    """Cohere Transcribe 2 through mlx-audio's native MLX runtime."""

    engine = "mlx_audio"
    arch = "cohere_asr_v2"

    def __init__(self, model_dir):
        try:
            from mlx_audio.stt import load as load_stt
        except ImportError as exc:  # a venv from before mlx-audio was added
            raise RuntimeError(
                "mlx-audio is not installed in the MLX engine environment; "
                "run scripts/mlx/setup.sh (or re-download an MLX model in Handy)"
            ) from exc
        self.model_dir = model_dir
        self.model = load_stt(model_dir)
        self.languages = list(COHERE_V2_LANGUAGES)

    def ready_fields(self):
        return {
            "engine": self.engine,
            "arch": self.arch,
            "languages": self.languages,
            "supports_translate": False,
            "supports_language_detect": True,
            # Cohere Transcribe 2 has no custom-word prompt slot and performs
            # no translation task.
            "supports_vocabulary": False,
            "supports_initial_prompt": False,
            "supports_long_form": True,
        }

    def transcribe(self, request, pcm):
        import numpy as np

        task = request.get("task") or "transcribe"
        if task != "transcribe":
            raise ValueError(
                "Cohere Transcribe 2 does not translate; only transcription is supported"
            )
        audio = np.frombuffer(pcm, dtype="<f4")
        if audio.size == 0:
            raise ValueError("empty audio frame (pcm_len == 0)")

        language = request.get("language")
        if language not in self.languages:
            language = "auto"

        # Word timestamps are off: they add extra CTC alignment passes and the
        # segment times are populated either way.
        result = self.model.generate(
            audio,
            language=language,
            transcript_mode="clean",
            word_timestamps=False,
            sample_rate=SAMPLE_RATE,
        )

        segments = []
        for seg in result.segments or []:
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            segments.append(
                {
                    "t0_ms": int(round(float(seg.get("start", 0.0)) * 1000.0)),
                    "t1_ms": int(round(float(seg.get("end", 0.0)) * 1000.0)),
                    "text": text,
                }
            )

        # "auto" picks the language internally but does not report which one,
        # so the detected language stays unknown.
        return {
            "ok": True,
            "text": (result.text or "").strip(),
            "language": None,
            "segments": segments,
        }


BACKENDS = {"whisper": WhisperBackend, "mlx_audio": MlxAudioBackend}


def _handle_request(backend, request, pcm):
    if not isinstance(request, dict):
        return {"ok": False, "error": "JSON frame must be an object"}
    cmd = request.get("cmd")
    if cmd == "transcribe":
        return backend.transcribe(request, pcm)
    if cmd == "shutdown":
        return {"ok": True}
    return {"ok": False, "error": f"unknown command: {cmd!r}"}


def _start_parent_watchdog(parent_pid):
    """Exit if the Rust worker disappears (SIGKILL leaves us orphaned).

    Runs on a daemon thread so the blocking stdin read is never interrupted.
    """

    def _watch():
        while True:
            time.sleep(2.0)
            gone = False
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                gone = True
            except PermissionError:
                gone = False  # alive, just not ours to signal
            if os.getppid() == 1:
                gone = True
            if gone:
                os._exit(0)

    threading.Thread(target=_watch, daemon=True, name="parent-watchdog").start()


def main(argv):
    # --- Protocol fd setup must happen before any third-party import. ---
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import argparse

    parser = argparse.ArgumentParser(
        prog="mlx_engine.py", description="Handy MLX transcription sidecar"
    )
    parser.add_argument(
        "--model", required=True, help="absolute path to a local MLX model directory"
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "whisper", "mlx_audio"],
        default="auto",
        help="engine to run (default: pick from the model's config.json)",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="pid of the Rust worker; exit when it disappears",
    )
    args = parser.parse_args(argv)

    model_dir = os.path.abspath(os.path.expanduser(args.model))

    if args.parent_pid is not None and args.parent_pid > 0:
        _start_parent_watchdog(args.parent_pid)

    # --- Ready handshake ---
    if not os.path.isdir(model_dir):
        _write_frame(
            proto_out, {"ok": False, "error": f"model directory not found: {model_dir}"}
        )
        return 1
    try:
        config = _read_config(model_dir)
        backend_name = args.backend
        if backend_name == "auto":
            backend_name = _detect_backend(config)
        if backend_name not in BACKENDS:
            raise RuntimeError(
                "unrecognised MLX model layout: config.json is neither Whisper "
                "nor Cohere Transcribe"
            )
        backend = BACKENDS[backend_name](model_dir)
    except BaseException as exc:  # noqa: BLE001 - report anything to the parent
        try:
            _write_frame(
                proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            )
        except OSError:
            pass
        return 1

    try:
        _write_frame(proto_out, {"ok": True, **backend.ready_fields()})
    except OSError:
        return 0

    # --- Request loop ---
    stdin = sys.stdin.buffer
    try:
        while True:
            try:
                length_bytes = _read_exact(stdin, 4)
            except EOFError:
                return 1
            if length_bytes is None:
                return 0  # clean EOF between frames
            (json_len,) = struct.unpack("<I", length_bytes)
            if json_len > MAX_JSON_BYTES:
                _write_frame(
                    proto_out,
                    {"ok": False, "error": f"json frame too large: {json_len} bytes"},
                )
                return 1

            try:
                json_bytes = _read_exact(stdin, json_len)
            except EOFError:
                return 1
            if json_bytes is None:
                return 1 if json_len else 0

            # Always consume the PCM part so a bad JSON frame cannot desync us.
            try:
                pcm_len_bytes = _read_exact(stdin, 4)
                if pcm_len_bytes is None:
                    return 1
                (pcm_len,) = struct.unpack("<I", pcm_len_bytes)
                if pcm_len > MAX_PCM_BYTES:
                    _write_frame(
                        proto_out,
                        {"ok": False, "error": f"pcm frame too large: {pcm_len} bytes"},
                    )
                    return 1
                pcm = b"" if pcm_len == 0 else _read_exact(stdin, pcm_len)
            except EOFError:
                return 1
            if pcm is None:
                return 1

            try:
                request = json.loads(json_bytes.decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                _write_frame(
                    proto_out, {"ok": False, "error": f"malformed JSON frame: {exc}"}
                )
                continue

            if isinstance(request, dict) and request.get("cmd") == "shutdown":
                _write_frame(proto_out, {"ok": True})
                return 0

            try:
                response = _handle_request(backend, request, pcm)
            except BaseException as exc:  # noqa: BLE001 - keep serving
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            _write_frame(proto_out, response)
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except BaseException as exc:  # last-resort: never die silently mid-protocol
        print(f"mlx_engine fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
