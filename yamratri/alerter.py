"""Alerter — ส่งแจ้งเตือน (REQUIREMENTS ข้อ 4.5).

- ``Alerter`` = interface · เพิ่มช่องทางใหม่ได้โดย subclass แล้ว implement ``send_text``
- Shadow mode: ไม่ส่งออก (log + DB เท่านั้น)
- Live mode: LINE Messaging API push (ข้อความ + ลิงก์ dashboard ใน LAN) — **ไม่ส่งรูปภาพ** (PDPA)
- ส่งผ่านคิวใน thread แยก ไม่บล็อก main loop · retry 3 ครั้ง แล้ว log error
"""
from __future__ import annotations

import abc
import logging
import queue
import threading
import time
from datetime import datetime
from typing import Callable, Iterable, List, Optional

from .types import Event

log = logging.getLogger(__name__)

LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"


ALWAYS_SEND = ("FALL", "ON_FLOOR")      # ห้ามปิดจาก config — พิมพ์ชื่อผิดต้องไม่ทำให้การล้มเงียบ


def format_offline_group(events: List[Event]) -> str:
    rooms = ", ".join(e.room_name or e.camera_id for e in events)
    return "[SYSTEM] กล้องออฟไลน์ %d ตัว · %s\nห้อง %s\nระหว่างนี้ระบบมองไม่เห็นห้องเหล่านี้ โปรดเฝ้าแทน" % (
        len(events), datetime.fromtimestamp(events[0].ts).strftime("%H:%M:%S"), rooms)


def format_message(e: Event, dashboard_url: Optional[str] = None) -> str:
    """``[CRITICAL] ล้ม · ห้อง 101 · เตียง 1 · 02:14:33`` (+ ลิงก์ไปหน้า event)."""
    parts = ["[%s] %s" % (e.severity, e.type_th)]
    if e.room_name:
        parts.append("ห้อง %s" % e.room_name)
    if e.bed_id:
        parts.append("เตียง %s" % e.bed_id)
    parts.append(datetime.fromtimestamp(e.ts).strftime("%H:%M:%S"))
    text = " · ".join(parts)
    if e.repeat and e.type in ("FALL", "ON_FLOOR"):
        text += "\nยังอยู่บนพื้น"
    if e.type in ("FALL", "ON_FLOOR"):
        if "from_bed" in e.tags:
            text += "\nผู้ป่วยจากเตียง %s" % (e.bed_id or "?")
        elif "from_door" in e.tags:
            text += "\nคนที่เดินเข้ามาทางประตู (อาจเป็นเจ้าหน้าที่/ญาติ)"
        if "others_present" in e.tags:
            text += "\n(มีคนอื่นอยู่ในห้อง)"
    if e.type == "BED_EDGE_RISK":
        if "legs_over_edge" in e.tags:
            text += "\nขาพ้นขอบเตียง อาจกำลังจะลุก/ตกเตียง"
        elif "torso_over_edge" in e.tags:
            text += "\nลำตัวเอียงออกนอกเตียง อาจกำลังจะตกเตียง"
        if "restless" in e.tags:
            text += "\nขยับขาถี่ ๆ"
    if e.type == "NOT_RETURNED":
        text += "\nยังไม่เห็นกลับมาที่เตียง โปรดไปดู (ห้องน้ำ/นอกห้อง)"
    if "assisted" in e.tags:
        text += "\n(มีผู้ช่วยอยู่ในห้อง)"
    if dashboard_url:
        text += "\n%s/events/%s" % (dashboard_url.rstrip("/"), e.id)
    return text


class Alerter(abc.ABC):
    """ช่องทางแจ้งเตือน 1 ช่องทาง."""

    name = "base"

    @abc.abstractmethod
    def send_text(self, text: str) -> bool:
        """ส่งข้อความ คืน True เมื่อสำเร็จ (ห้าม raise ออกไป)."""


class ShadowAlerter(Alerter):
    name = "shadow"

    def send_text(self, text: str) -> bool:
        log.info("[SHADOW — not sent] %s", text.replace("\n", " | "))
        return False


class LineAlerter(Alerter):
    """LINE Messaging API push message เข้ากลุ่ม (text เท่านั้น)."""

    name = "line"

    def __init__(self, token: str, group_id: str, timeout_s: float = 10.0, session=None) -> None:
        if not token or not group_id:
            raise ValueError("LINE_CHANNEL_ACCESS_TOKEN and LINE_GROUP_ID are required for live mode")
        self._token = token
        self.group_id = group_id
        self.timeout_s = timeout_s
        if session is None:
            import requests

            session = requests.Session()
        self._session = session

    def send_text(self, text: str) -> bool:
        payload = {"to": self.group_id, "messages": [{"type": "text", "text": text[:5000]}]}
        headers = {"Authorization": "Bearer %s" % self._token, "Content-Type": "application/json"}
        try:
            r = self._session.post(LINE_PUSH_URL, json=payload, headers=headers, timeout=self.timeout_s)
        except Exception as ex:  # noqa: BLE001
            log.warning("LINE push error: %s", type(ex).__name__)
            return False
        if 200 <= r.status_code < 300:
            return True
        # ไม่ log token · log เฉพาะ status และข้อความสั้นๆ จาก LINE
        log.warning("LINE push failed: HTTP %s %s", r.status_code, (getattr(r, "text", "") or "")[:200])
        return False


class AlertDispatcher:
    """รับ event → จัดคิว → ส่งทุกช่องทาง (retry) → callback ผลลัพธ์ (ใช้ mark sent ใน DB)."""

    def __init__(
        self,
        alerters: List[Alerter],
        dashboard_url: Optional[str] = None,
        retry_count: int = 3,
        retry_delay_s: float = 2.0,
        on_result: Optional[Callable[[Event, bool], None]] = None,
        sleep: Callable[[float], None] = time.sleep,
        send_types: Optional[Iterable[str]] = None,
        group_s: float = 0.0,
    ) -> None:
        self.alerters = alerters
        self.dashboard_url = dashboard_url
        self.retry_count = int(retry_count)
        self.retry_delay_s = float(retry_delay_s)
        self.on_result = on_result
        self._sleep = sleep
        self.send_types = None if send_types is None else set(send_types) | set(ALWAYS_SEND)   # None = ส่งทุกชนิด
        self.group_s = float(group_s)                 # รวม CAMERA_OFFLINE ที่มาใกล้กัน (0 = ไม่รวม)
        self._held: List[Event] = []
        self._held_until = 0.0
        self._q: "queue.Queue[Optional[Event]]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="alerter", daemon=True)
        self._thread.start()

    def submit(self, e: Event) -> None:
        self._q.put(e)

    def close(self, timeout: float = 30.0) -> None:
        self._q.put(None)
        self._thread.join(timeout)

    def _loop(self) -> None:
        while True:
            try:
                wait = max(0.0, self._held_until - time.monotonic()) if self._held else None
                e = self._q.get(timeout=wait)
            except queue.Empty:
                self._flush_held()
                continue
            if e is None:
                self._flush_held()
                return
            if self.group_s > 0 and e.type == "CAMERA_OFFLINE" and self._wanted(e):
                if not self._held:
                    self._held_until = time.monotonic() + self.group_s
                self._held.append(e)                  # การล้มไม่ต้องรอ — เฉพาะกล้องดับเท่านั้นที่พักไว้รวม
            else:
                self._handle([e])
            if self._held and time.monotonic() >= self._held_until:
                self._flush_held()

    def _flush_held(self) -> None:
        held, self._held = self._held, []
        if held:
            self._handle(held)

    def _handle(self, events: List[Event]) -> None:
        try:
            ok = self.deliver(events[0]) if len(events) == 1 else self._send(format_offline_group(events), events[0].id)
            if self.on_result:
                for e in events:
                    self.on_result(e, ok)
        except Exception:  # noqa: BLE001
            log.exception("alert dispatch failed for %s", events[0].id)

    def _wanted(self, e: Event) -> bool:
        return self.send_types is None or e.type in self.send_types

    def deliver(self, e: Event) -> bool:
        """ส่งทันที (sync) · คืน True ถ้ามีอย่างน้อย 1 ช่องทางส่งสำเร็จ."""
        text = format_message(e, self.dashboard_url)
        if e.suppress_alert:
            log.info("alert suppressed (%s): %s", ",".join(e.tags), text.replace("\n", " | "))
            return False
        if not self._wanted(e):
            log.info("recorded only (%s not in alert.line_types): %s", e.type, text.replace("\n", " | "))
            return False
        return self._send(text, e.id)

    def _send(self, text: str, event_id: str) -> bool:
        any_ok = False
        for a in self.alerters:
            ok = False
            for attempt in range(1, self.retry_count + 1):
                ok = a.send_text(text)
                if ok or isinstance(a, ShadowAlerter):
                    break
                if attempt < self.retry_count:
                    self._sleep(self.retry_delay_s * attempt)
            if ok:
                log.info("alert sent via %s: %s", a.name, text.replace("\n", " | "))
            elif not isinstance(a, ShadowAlerter):
                log.error("alert FAILED via %s after %d attempts: event %s", a.name, self.retry_count, event_id)
            any_ok = any_ok or ok
        return any_ok


def build_alerters(mode: str, env: dict, timeout_s: float = 10.0) -> List[Alerter]:
    if mode != "live":
        return [ShadowAlerter()]
    token = (env.get("LINE_CHANNEL_ACCESS_TOKEN") or "").strip()
    group = (env.get("LINE_GROUP_ID") or "").strip()
    if not token or not group:
        log.error("MODE=live but LINE token / group id missing in .env — falling back to shadow")
        return [ShadowAlerter()]
    return [LineAlerter(token, group, timeout_s)]
