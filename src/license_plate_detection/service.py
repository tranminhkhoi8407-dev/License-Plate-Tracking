"""Thread-safe application service around an inference backend."""

from __future__ import annotations

import threading
import time

import numpy as np

from license_plate_detection.backends import RecognitionBackend, build_backend
from license_plate_detection.config import RuntimeConfig
from license_plate_detection.schemas import RecognitionResult


class RecognitionService:
    def __init__(
        self,
        config: RuntimeConfig | None = None,
        backend: RecognitionBackend | None = None,
    ) -> None:
        self.config = (config or RuntimeConfig.from_env()).validated()
        self._backend = backend or build_backend(self.config)
        self._lock = threading.Lock()

    def recognize(self, frame: np.ndarray) -> RecognitionResult:
        started = time.perf_counter()
        # ONNX Runtime/PyTorch sessions are reused; serializing one model instance
        # also avoids unsafe concurrent mutations in some execution providers.
        with self._lock:
            records = self._backend.infer(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000
        return RecognitionResult(records=records, elapsed_ms=elapsed_ms)

    @staticmethod
    def annotate(frame: np.ndarray, result: RecognitionResult) -> np.ndarray:
        # Keep OpenCV lazy so configuration and pure service tests do not require
        # GUI/image dependencies to be imported before they are used.
        from license_plate_detection.drawing import draw_records

        return draw_records(frame, result.records)
