"""Event database (SQLite) — REQUIREMENTS ข้อ 4.7.

thread-safe ด้วย lock เดียว (main loop, recorder thread, alerter thread, dashboard เขียนพร้อมกันได้)
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .types import Event

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id            TEXT PRIMARY KEY,
    ts            REAL NOT NULL,
    camera_id     TEXT NOT NULL,
    room_name     TEXT,
    bed_id        TEXT,
    type          TEXT NOT NULL,
    severity      TEXT NOT NULL,
    confidence    REAL,
    tags          TEXT,              -- JSON list
    mode          TEXT NOT NULL,
    snapshot_path TEXT,
    clip_path     TEXT,
    sent          INTEGER NOT NULL DEFAULT 0,
    label         TEXT CHECK (label IN ('true_positive', 'false_positive') OR label IS NULL),
    labeled_by    TEXT,
    labeled_at    REAL,
    note          TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_cam ON events(camera_id, ts);
"""

LABELS = ("true_positive", "false_positive")


class EventDB:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _exec(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, tuple(args))
            self._conn.commit()
            return cur

    def _query(self, sql: str, args: Iterable[Any] = ()) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, tuple(args)).fetchall()
        return [_row(r) for r in rows]

    # ---- write
    def insert_event(self, e: Event, snapshot_path: Optional[str] = None, clip_path: Optional[str] = None) -> None:
        self._exec(
            "INSERT INTO events (id, ts, camera_id, room_name, bed_id, type, severity, confidence, tags, mode,"
            " snapshot_path, clip_path, sent) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)",
            (e.id, e.ts, e.camera_id, e.room_name, e.bed_id, e.type, e.severity, e.confidence,
             json.dumps(e.tags, ensure_ascii=False), e.mode, snapshot_path, clip_path),
        )

    def update_paths(self, event_id: str, snapshot_path: Optional[str] = None, clip_path: Optional[str] = None) -> None:
        if snapshot_path is not None:
            self._exec("UPDATE events SET snapshot_path=? WHERE id=?", (snapshot_path, event_id))
        if clip_path is not None:
            self._exec("UPDATE events SET clip_path=? WHERE id=?", (clip_path, event_id))

    def clear_paths(self, event_id: str) -> None:
        self._exec("UPDATE events SET snapshot_path=NULL, clip_path=NULL WHERE id=?", (event_id,))

    def mark_sent(self, event_id: str, sent: bool = True) -> None:
        self._exec("UPDATE events SET sent=? WHERE id=?", (1 if sent else 0, event_id))

    def set_label(self, event_id: str, label: Optional[str], labeled_by: str, note: Optional[str] = None,
                  ts: Optional[float] = None) -> bool:
        if label is not None and label not in LABELS:
            raise ValueError("label must be one of %s" % (LABELS,))
        cur = self._exec(
            "UPDATE events SET label=?, labeled_by=?, labeled_at=?, note=COALESCE(?, note) WHERE id=?",
            (label, labeled_by, ts or datetime.now().timestamp(), note, event_id),
        )
        return cur.rowcount > 0

    def clear_media(self, event_id: str) -> bool:
        """ลบ path คลิป/ภาพออกจากแถว (ไฟล์ลบโดยผู้เรียก) — เก็บแถวบันทึกเวลาเหตุการณ์ไว้."""
        cur = self._exec("UPDATE events SET clip_path=NULL, snapshot_path=NULL WHERE id=?", (event_id,))
        return cur.rowcount > 0

    def delete_event(self, event_id: str) -> bool:
        """ลบแถวเหตุการณ์ทั้งแถว (ไฟล์ลบโดยผู้เรียก) — กู้คืนไม่ได้."""
        cur = self._exec("DELETE FROM events WHERE id=?", (event_id,))
        return cur.rowcount > 0

    # ---- read
    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM events WHERE id=?", (event_id,))
        return rows[0] if rows else None

    def list_events(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        room: Optional[str] = None,
        etype: Optional[str] = None,
        camera_id: Optional[str] = None,
        label: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM events WHERE 1=1"
        args: List[Any] = []
        if date_from:
            sql += " AND ts >= ?"
            args.append(_day_start(date_from))
        if date_to:
            sql += " AND ts < ?"
            args.append(_day_start(date_to) + 86400)
        if room:
            sql += " AND room_name = ?"
            args.append(room)
        if etype:
            sql += " AND type = ?"
            args.append(etype)
        if camera_id:
            sql += " AND camera_id = ?"
            args.append(camera_id)
        if label == "none":
            sql += " AND label IS NULL"
        elif label:
            sql += " AND label = ?"
            args.append(label)
        sql += " ORDER BY ts DESC LIMIT ? OFFSET ?"
        args += [int(limit), int(offset)]
        return self._query(sql, args)

    def distinct(self, column: str) -> List[str]:
        if column not in ("room_name", "type", "camera_id"):
            raise ValueError(column)
        return [r[column] for r in self._query("SELECT DISTINCT %s FROM events ORDER BY 1" % column)]

    def labeled_ids(self) -> set:
        return {r["id"] for r in self._query("SELECT id FROM events WHERE label IS NOT NULL")}

    def events_with_files(self) -> List[Dict[str, Any]]:
        return self._query(
            "SELECT id, ts, label, snapshot_path, clip_path FROM events "
            "WHERE snapshot_path IS NOT NULL OR clip_path IS NOT NULL ORDER BY ts ASC")

    def daily_summary(self, date_from: Optional[str] = None, date_to: Optional[str] = None) -> List[Dict[str, Any]]:
        """สรุปรายวัน ต่อห้อง ต่อประเภท: จำนวน, แจ้งถูก, แจ้งผิด, ยังไม่ label, ส่งจริง."""
        sql = (
            "SELECT date(ts, 'unixepoch', 'localtime') AS day, room_name, type, mode,"
            " COUNT(*) AS total,"
            " SUM(CASE WHEN label='true_positive' THEN 1 ELSE 0 END) AS true_positive,"
            " SUM(CASE WHEN label='false_positive' THEN 1 ELSE 0 END) AS false_positive,"
            " SUM(CASE WHEN label IS NULL THEN 1 ELSE 0 END) AS unlabeled,"
            " SUM(sent) AS sent"
            " FROM events WHERE 1=1"
        )
        args: List[Any] = []
        if date_from:
            sql += " AND ts >= ?"
            args.append(_day_start(date_from))
        if date_to:
            sql += " AND ts < ?"
            args.append(_day_start(date_to) + 86400)
        sql += " GROUP BY day, room_name, type, mode ORDER BY day DESC, room_name, type"
        return self._query(sql, args)


def _day_start(date_str: str) -> float:
    return datetime.strptime(date_str, "%Y-%m-%d").timestamp()


def _row(r: sqlite3.Row) -> Dict[str, Any]:
    d = dict(r)
    if "tags" in d:
        try:
            d["tags"] = json.loads(d["tags"]) if d["tags"] else []
        except ValueError:
            d["tags"] = []
    if "sent" in d and "id" in d:            # แถวเหตุการณ์ · ในสรุปรายวัน sent คือจำนวนครั้ง
        d["sent"] = bool(d["sent"])
    return d
