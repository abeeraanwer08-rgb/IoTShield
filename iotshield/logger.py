"""Logger: prediction history in SQLite (searchable, exportable)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    source        TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    verdict       TEXT    NOT NULL,
    attack_class  TEXT    NOT NULL,
    threat_score  REAL    NOT NULL,
    confidence    REAL    NOT NULL,
    latency_ms    REAL,
    true_label    TEXT,
    features      TEXT,
    ref           TEXT
);
CREATE INDEX IF NOT EXISTS ix_pred_ts ON predictions(ts);
CREATE INDEX IF NOT EXISTS ix_pred_class ON predictions(attack_class);
"""
COLUMNS = ["ts", "source", "model", "verdict", "attack_class", "threat_score",
           "confidence", "latency_ms", "true_label", "features", "ref"]
# `ref` says where a record came from (file and row, replay flow number, ...);
# `features` holds the values the model read, so any logged record can be explained later.


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Logger:
    """Append-only store of every prediction the app makes.

    A new connection is opened per call, so one instance can be shared across
    Streamlit sessions and threads.
    """

    def __init__(self, path: str | Path = C.LOG_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.executescript(SCHEMA)
            have = {r[1] for r in con.execute("PRAGMA table_info(predictions)")}
            if "ref" not in have:   # database created before `ref` existed
                con.execute("ALTER TABLE predictions ADD COLUMN ref TEXT")

    @contextmanager
    def _conn(self):
        con = sqlite3.connect(self.path, timeout=10)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ------------------------------------------------------------------ write
    def log(self, *, source: str, model: str, verdict: str, attack_class: str,
            threat_score: float, confidence: float, latency_ms: float | None = None,
            true_label: str | None = None, features: dict | None = None,
            ts: str | None = None, ref: str | None = None) -> int:
        with self._conn() as con:
            cur = con.execute(
                f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                (ts or _now(), source, model, verdict, attack_class, float(threat_score),
                 float(confidence), None if latency_ms is None else float(latency_ms),
                 true_label, json.dumps(features) if features else None, ref))
            return int(cur.lastrowid)

    def log_many(self, results: pd.DataFrame, *, source: str, model: str,
                 latency_ms: float | Iterable[float] | None = None,
                 true_labels: Iterable[str] | None = None,
                 features: pd.DataFrame | None = None,
                 refs: Iterable[str] | None = None,
                 max_feature_rows: int = 20_000) -> int:
        """Log a batch of results (columns: verdict, attack_class, threat_score,
        confidence). ``features`` (one row per result, the columns the model reads) and
        ``refs`` (where each record came from) make every row explainable later; feature
        values are stored for at most ``max_feature_rows`` rows to keep the database small."""
        n = len(results)
        if n == 0:
            return 0
        lat = list(latency_ms) if isinstance(latency_ms, Iterable) and not isinstance(latency_ms, str) \
            else [latency_ms] * n
        truth = list(true_labels) if true_labels is not None else [None] * n
        ts = _now()
        feats: list = [None] * n
        if features is not None and len(features) == n:
            take = min(n, max_feature_rows)
            for i in range(take):
                vals = features.iloc[i]
                feats[i] = json.dumps({k: (None if pd.isna(v) else float(v)) for k, v in vals.items()})
        ref_list = list(refs) if refs is not None else [None] * n
        rows = [(ts, source, model, r.verdict, r.attack_class, float(r.threat_score),
                 float(r.confidence), None if l is None else float(l), t, f, ref)
                for r, l, t, f, ref in zip(results.itertuples(index=False), lat, truth, feats, ref_list)]
        with self._conn() as con:
            con.executemany(
                f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                rows)
        return n

    def clear(self) -> None:
        with self._conn() as con:
            con.execute("DELETE FROM predictions")

    # ------------------------------------------------------------------ read
    def search(self, text: str | None = None, verdict: str | None = None,
               attack_classes: list[str] | None = None, sources: list[str] | None = None,
               since: str | None = None, until: str | None = None,
               limit: int | None = 5000) -> pd.DataFrame:
        """Filter the history. ``text`` matches model, class, source or true label."""
        where, args = [], []
        if text:
            where.append("(model LIKE ? OR attack_class LIKE ? OR source LIKE ? "
                         "OR IFNULL(true_label,'') LIKE ?)")
            args += [f"%{text}%"] * 4
        if verdict:
            where.append("verdict = ?")
            args.append(verdict)
        if attack_classes:
            where.append(f"attack_class IN ({', '.join('?' * len(attack_classes))})")
            args += list(attack_classes)
        if sources:
            where.append(f"source IN ({', '.join('?' * len(sources))})")
            args += list(sources)
        if since:
            where.append("ts >= ?")
            args.append(since)
        if until:
            where.append("ts <= ?")
            args.append(until)
        sql = "SELECT id, " + ", ".join(COLUMNS) + " FROM predictions"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as con:
            df = pd.read_sql_query(sql, con, params=args)
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
        return df

    def recent_alerts(self, n: int = 10) -> pd.DataFrame:
        return self.search(verdict="Malicious", limit=n)

    def stats(self) -> dict:
        with self._conn() as con:
            total, threats = con.execute(
                "SELECT COUNT(*), IFNULL(SUM(verdict = 'Malicious'), 0) FROM predictions").fetchone()
            mix = dict(con.execute(
                "SELECT attack_class, COUNT(*) FROM predictions GROUP BY attack_class").fetchall())
            by_source = dict(con.execute(
                "SELECT source, COUNT(*) FROM predictions GROUP BY source").fetchall())
            avg_lat = con.execute(
                "SELECT AVG(latency_ms) FROM predictions WHERE latency_ms IS NOT NULL").fetchone()[0]
        return {
            "total": int(total),
            "threats": int(threats),
            "threat_pct": 100.0 * threats / total if total else 0.0,
            "class_mix": mix,
            "by_source": by_source,
            "avg_latency_ms": avg_lat,
        }

    @staticmethod
    def to_csv(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode("utf-8")
