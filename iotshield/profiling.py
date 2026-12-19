"""Profiler: size, latency, throughput and memory of a fitted pipeline."""

from __future__ import annotations

import gc
import io
import platform
import time
import tracemalloc

import joblib
import numpy as np
import psutil

from .models import set_n_jobs


class Profiler:
    """Measures what matters on an edge gateway, single-threaded.

    * ``size_kb``: on-disk size of the whole pipeline (selector + preprocessor +
      model) saved with ``joblib`` (zlib level 3), which is what ships to a device.
      ``size_raw_kb`` is the same object pickled without compression.
    * ``latency_ms_*``: wall time of ``predict_proba`` on one flow record (a 1x46
      NumPy row), after warm-up; median, 95th percentile and mean over
      ``n_single`` calls.
    * ``throughput_per_s``: flows per second when scoring a batch of ``n_batch``.
    * ``ram_model_kb``: Python heap held by the model after loading it
      (``tracemalloc``); ``ram_peak_single_kb`` / ``ram_peak_batch_kb``: extra
      peak allocation while scoring one row / the batch.
    """

    def __init__(self, n_single: int = 300, n_warmup: int = 30, n_batch: int = 10_000,
                 batch_repeats: int = 3):
        self.n_single = n_single
        self.n_warmup = n_warmup
        self.n_batch = n_batch
        self.batch_repeats = batch_repeats

    @staticmethod
    def machine() -> dict:
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": psutil.cpu_count(logical=True),
            "threads_used_for_inference": 1,
        }

    @staticmethod
    def sizes(pipeline) -> dict:
        raw, comp = io.BytesIO(), io.BytesIO()
        joblib.dump(pipeline, raw, compress=0)
        joblib.dump(pipeline, comp, compress=3)
        return {"size_kb": comp.getbuffer().nbytes / 1024,
                "size_raw_kb": raw.getbuffer().nbytes / 1024}

    def profile(self, pipeline, X: np.ndarray) -> dict:
        set_n_jobs(pipeline, 1)
        X = np.asarray(X, dtype=np.float64)
        out = self.sizes(pipeline)

        # --- memory held by the loaded model
        raw = io.BytesIO()
        joblib.dump(pipeline, raw, compress=0)
        gc.collect()
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
        loaded = joblib.load(io.BytesIO(raw.getvalue()))
        out["ram_model_kb"] = (tracemalloc.get_traced_memory()[0] - base) / 1024
        tracemalloc.stop()
        set_n_jobs(loaded, 1)

        # --- single-row latency
        rows = X[: max(1, min(len(X), self.n_single))]
        for i in range(self.n_warmup):
            loaded.predict_proba(rows[i % len(rows)][None, :])
        times = np.empty(self.n_single)
        for i in range(self.n_single):
            r = rows[i % len(rows)][None, :]
            t0 = time.perf_counter_ns()
            loaded.predict_proba(r)
            times[i] = (time.perf_counter_ns() - t0) / 1e6
        out["latency_ms_median"] = float(np.median(times))
        out["latency_ms_p95"] = float(np.percentile(times, 95))
        out["latency_ms_mean"] = float(times.mean())

        # --- batch throughput
        reps = int(np.ceil(self.n_batch / len(X)))
        batch = np.tile(X, (reps, 1))[: self.n_batch]
        best = np.inf
        for _ in range(self.batch_repeats):
            t0 = time.perf_counter()
            loaded.predict_proba(batch)
            best = min(best, time.perf_counter() - t0)
        out["throughput_per_s"] = float(len(batch) / best)

        # --- peak extra memory while scoring
        for name, data in (("single", batch[:1]), ("batch", batch[:1000])):
            gc.collect()
            tracemalloc.start()
            loaded.predict_proba(data)
            out[f"ram_peak_{name}_kb"] = tracemalloc.get_traced_memory()[1] / 1024
            tracemalloc.stop()
        return out
