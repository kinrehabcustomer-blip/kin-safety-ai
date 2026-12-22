"""Dashboard (REQUIREMENTS ข้อ 4.8) — สถานะกล้อง, รายการ event, ปุ่มแจ้งถูก/แจ้งผิด, export CSV.

- Basic auth (DASHBOARD_USER / DASHBOARD_PASSWORD ใน .env) — ไม่มีรหัส = ไม่เปิด dashboard
- bind เฉพาะ IP วง LAN (private) — ปฏิเสธ 0.0.0.0 และ public IP
- รันในโปรเซสเดียวกับ main (thread) หรือแยก: ``python -m yamratri.dashboard``
"""
from __future__ import annotations

import csv
import io
import ipaddress
import json
import logging
import os
import secrets
import socket
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates

from ..config import (CONFIG_DIR, Bed, Zones, clean_room_name, load_room_names, load_zones, save_room_names,
                      save_zones)
from ..db import LABELS, EventDB
from .. import line_admin
from ..types import SEVERITY, TAG_TH, TYPE_TH

log = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"            # css + ฟอนต์ (ไม่มีข้อมูลผู้ป่วย — ไม่ต้อง login)


SEV_TH = {"CRITICAL": "ฉุกเฉิน", "WARNING": "ควรไปดู", "SYSTEM": "ระบบ"}
RISK_TH = {
    "fall_check": "สงสัยว่าล้ม กำลังตรวจซ้ำ",
    "legs_over_edge": "ขาพ้นขอบเตียง",
    "torso_over_edge": "ลำตัวพ้นขอบเตียง",
    "over_moving": "มีสิ่งพ้นขอบเตียงและยังขยับ อาจเป็นขาใต้ผ้าห่ม",
    "over_still": "มีสิ่งพ้นขอบเตียงแต่นิ่ง อาจเป็นชายผ้าห่ม",
}
TIMELINE_HOURS = 12
LANES = (
    ("ล้ม / อยู่บนพื้น", "crit", ("FALL", "ON_FLOOR")),
    ("ลุก / เสี่ยงตกเตียง", "warn", ("BED_EXIT", "BED_EDGE_RISK", "NOT_RETURNED")),
    ("มีสิ่งพ้นขอบเตียง", "watch", ("COVERED_EDGE",)),
    ("กล้อง", "soft", ("CAMERA_OFFLINE", "CAMERA_ONLINE")),
)


def build_timeline(rows: list, now: float, hours: int = TIMELINE_HOURS) -> Dict[str, Any]:
    """ตำแหน่ง (%) ของเหตุการณ์บนแถบเวลา แยกแถวตามกลุ่ม."""
    start, span = now - hours * 3600.0, hours * 3600.0
    lanes = []
    for name, color, types in LANES:
        evs = [{"id": e["id"], "pos": round((float(e["ts"]) - start) / span * 100, 2),
                "text": "%s %s ห้อง %s%s" % (_fmt_ts(e["ts"], "%H:%M"), TYPE_TH.get(e["type"], e["type"]), e["room_name"],
                                             " เตียง %s" % e["bed_id"] if e.get("bed_id") else "")}
               for e in rows if e["type"] in types and start <= float(e["ts"]) <= now]
        lanes.append({"name": name, "color": color, "events": evs})
    ticks = [{"pos": round(i / hours * 100, 2), "text": _fmt_ts(start + i * 3600, "%H:%M")} for i in range(0, hours + 1, 3)]
    return {"lanes": lanes, "ticks": ticks}


def build_kpi(snap: Dict[str, Any], events: int) -> Dict[str, int]:
    cams = snap.get("cameras") or []
    beds = [st for c in cams for st in (c.get("beds") or {}).values()]
    return {
        "attention": len({(c.get("camera_id"), r.get("bed")) for c in cams for r in (c.get("risks") or [])}),
        "occupied": sum(1 for st in beds if st == "OCCUPIED"), "beds": len(beds), "events": events,
        "online": sum(1 for c in cams if c.get("online")), "cameras": len(cams),
    }


def _skel_rel(rel: Optional[str]) -> Optional[str]:
    if not rel:
        return rel
    return rel[:-4] + ".skel.jpg" if rel.endswith(".jpg") else rel + ".skel.jpg"


class StatusProvider(Protocol):
    def snapshot(self) -> Dict[str, Any]: ...

    def preview(self, camera_id: str, real: bool = False, width: int = 0, plain: bool = False,
                bare: bool = False) -> Optional[bytes]: ...


class FileStatus:
    """อ่านสถานะจาก data/status.json (ใช้เมื่อรัน dashboard แยกโปรเซส)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def snapshot(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"mode": "?", "cameras": [], "updated": None, "note": "status.json not found — main not running?"}
        if data.get("updated") and time.time() - data["updated"] > 30:
            data["stale"] = True
        return data

    def preview(self, camera_id: str, real: bool = False, width: int = 0, plain: bool = False,
                bare: bool = False) -> Optional[bytes]:
        return None


# ---------------------------------------------------------------- network

def detect_lan_ip() -> Optional[str]:
    """หา IP วง LAN ของเครื่อง (ไม่ส่ง packet ออกจริง — แค่ให้ OS เลือก interface)."""
    for target in ("10.255.255.255", "192.168.255.255", "172.31.255.255"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 1))
                ip = s.getsockname()[0]
            if ip and is_lan_ip(ip):
                return ip
        except OSError:
            continue
    return None


def is_lan_ip(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return (a.is_private or a.is_loopback) and not a.is_unspecified


def resolve_bind_host() -> str:
    host = (os.environ.get("DASHBOARD_HOST") or "").strip()
    if not host:
        host = detect_lan_ip() or "127.0.0.1"
    if not is_lan_ip(host):
        raise ValueError("DASHBOARD_HOST=%s is not a private LAN IP — refusing to bind (ห้ามเปิดออกอินเทอร์เน็ต)" % host)
    return host


def dashboard_port() -> int:
    try:
        return int(os.environ.get("DASHBOARD_PORT") or 8080)
    except ValueError:
        return 8080


def dashboard_public_url() -> Optional[str]:
    """URL ที่ใส่ในข้อความ LINE (ลิงก์ใน LAN)."""
    url = (os.environ.get("DASHBOARD_PUBLIC_URL") or "").strip()
    if url:
        return url.rstrip("/")
    try:
        return "http://%s:%d" % (resolve_bind_host(), dashboard_port())
    except ValueError:
        return None


# ---------------------------------------------------------------- app

def _fmt_ts(ts: Optional[float], fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.fromtimestamp(ts).strftime(fmt) if ts else "-"


def create_app(
    db: EventDB,
    data_dir: Path,
    status: StatusProvider,
    user: str,
    password: str,
    zones_dir: Optional[Path] = None,
    env_path: Optional[Path] = None,
    line_api_factory: Any = None,
    restart_service: Any = None,
) -> FastAPI:
    if not password:
        raise ValueError("DASHBOARD_PASSWORD is empty")
    app = FastAPI(title="YamRatri", docs_url=None, redoc_url=None, openapi_url=None)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters["ts"] = _fmt_ts
    templates.env.globals.update(TYPE_TH=TYPE_TH, TAG_TH=TAG_TH, SEVERITY=SEVERITY, SEV_TH=SEV_TH, RISK_TH=RISK_TH,
                                 css_v=int((STATIC_DIR / "app.css").stat().st_mtime))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    security = HTTPBasic(realm="YamRatri")
    data_root = Path(data_dir).resolve()

    # ---- ภาพจริง: ไม่มีรหัสผู้มีสิทธิ์แล้ว — ใครล็อกอิน dashboard (user/password) ได้ก็ดูภาพจริงได้
    def real_ok(request: Request) -> bool:
        return True

    def auth(creds: HTTPBasicCredentials = Depends(security)) -> str:
        ok_user = secrets.compare_digest(creds.username.encode(), user.encode())
        ok_pass = secrets.compare_digest(creds.password.encode(), password.encode())
        if not (ok_user and ok_pass):
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": 'Basic realm="YamRatri"'})
        return creds.username

    def render(request: Request, name: str, **ctx: Any) -> HTMLResponse:
        ctx.setdefault("mode", status.snapshot().get("mode", "?"))
        ctx.setdefault("real_enabled", True)
        ctx.setdefault("real_on", True)
        try:
            return templates.TemplateResponse(request, name, ctx)
        except TypeError:  # starlette เก่า
            ctx["request"] = request
            return templates.TemplateResponse(name, ctx)

    def safe_file(rel: Optional[str]) -> Path:
        if not rel:
            raise HTTPException(404, "file not available (ลบตาม retention แล้ว หรือยังบันทึกไม่เสร็จ)")
        p = (data_root / rel).resolve()
        if data_root not in p.parents or not p.is_file():
            raise HTTPException(404, "file not found")
        return p

    # ---------------- pages
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, _u: str = Depends(auth)):
        snap = status.snapshot()
        today = datetime.now().strftime("%Y-%m-%d")
        # หน้าแรกแสดงเฉพาะ CRITICAL (ล้ม / นอนบนพื้น) · เหตุการณ์อื่นดูได้ที่ /events
        recent = (db.list_events(etype="FALL", limit=10) + db.list_events(etype="ON_FLOOR", limit=10))
        recent = sorted(recent, key=lambda e: float(e["ts"]), reverse=True)[:10]
        now = time.time()
        active = [e for e in db.list_events(limit=50, label="none")
                  if e.get("severity", SEVERITY.get(e.get("type"), "")) == "CRITICAL" and now - float(e["ts"]) <= 15 * 60
                  and "unsure" not in (e.get("tags") or [])]
        since = datetime.fromtimestamp(now - TIMELINE_HOURS * 3600).strftime("%Y-%m-%d")
        rows = [e for e in db.list_events(date_from=since, limit=1000) if float(e["ts"]) >= now - TIMELINE_HOURS * 3600]
        n = sum(1 for e in rows if SEVERITY.get(e["type"]) != "SYSTEM")
        return render(request, "status.html", snap=snap, recent=recent, today=today, now=now, active=active,
                      kpi=build_kpi(snap, n), timeline=build_timeline(rows, now))

    # ---------------- วาดกรอบเตียงใหม่ (ต้องปลดล็อกภาพจริง — ภาพจริงแสดงที่เบราว์เซอร์ผู้ใช้เท่านั้น)
    zdir = Path(zones_dir) if zones_dir else CONFIG_DIR / "zones"

    def _cam_ids() -> list:
        return sorted(c.get("camera_id") for c in (status.snapshot().get("cameras") or []) if c.get("camera_id"))

    @app.get("/zones", response_class=HTMLResponse)
    def zones_index(request: Request, _u: str = Depends(auth)):
        rooms = [(c["camera_id"], c.get("room_name") or "") for c in (status.snapshot().get("cameras") or [])
                 if c.get("camera_id")]
        return render(request, "zones.html", cams=_cam_ids(), cam="", rooms=sorted(rooms),
                      saved=request.query_params.get("saved") == "1")

    @app.post("/rooms")
    async def rooms_save(request: Request, user_name: str = Depends(auth)):
        """ชื่อห้องต่อกล้อง — เก็บใน data/ ของเครื่องนี้เท่านั้น ใช้ทันทีไม่ต้องรีสตาร์ท."""
        form = await request.form()
        path = data_root / "room_names.json"
        names = load_room_names(path)
        setter = getattr(status, "set_room_name", None)
        for cid in _cam_ids():
            name = clean_room_name(form.get("room_%s" % cid))
            if name:
                names[cid] = name
                if setter:
                    setter(cid, name)
        save_room_names(names, path)
        log.warning("ROOM NAMES updated by %s", user_name)
        return RedirectResponse("/zones?saved=1", status_code=303)

    @app.get("/zones/{camera_id}", response_class=HTMLResponse)
    def zones_edit(request: Request, camera_id: str, _u: str = Depends(auth)):
        if camera_id not in _cam_ids():
            raise HTTPException(404, "unknown camera")
        z = load_zones(camera_id, zdir)
        shapes = {"bed": [b.polygon for b in z.beds], "rest": z.rest, "door": z.door, "ignore": z.ignore,
                  "floor": z.floor}
        return render(request, "zones.html", cams=_cam_ids(), cam=camera_id, shapes_json=json.dumps(shapes))

    @app.get("/zones/{camera_id}/suggest")
    def zones_suggest(camera_id: str, _u: str = Depends(auth)):
        """กรอบที่เสนอจากตำแหน่งที่คนนอนจริงในไฟล์ poses (tools/fit_beds.py) — ไม่มีภาพ, ใช้เป็นตัวช่วยเท่านั้น."""
        f = data_root / "zones_proposed" / ("%s_fit.json" % camera_id)
        try:
            return JSONResponse({"polygons": json.loads(f.read_text())} if f.is_file() else {"polygons": []})
        except ValueError:
            return JSONResponse({"polygons": []})

    @app.get("/zones/{camera_id}/frame.jpg")
    def zones_frame(request: Request, camera_id: str, _u: str = Depends(auth)):
        if not real_ok(request):
            raise HTTPException(403, "ต้องปลดล็อกภาพจริงก่อน")
        fn = getattr(status, "raw_frame", None)
        jpg = fn(camera_id) if fn else None
        if jpg is None:
            raise HTTPException(404, "no frame")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/zones/{camera_id}/save")
    async def zones_save(request: Request, camera_id: str, user_name: str = Depends(auth)):
        if not real_ok(request):
            raise HTTPException(403, "ต้องปลดล็อกภาพจริงก่อน")
        if camera_id not in _cam_ids():
            raise HTTPException(404, "unknown camera")
        try:
            body = await request.json()
            def polygon(raw: Any, i: int) -> list:
                poly = [(float(x), float(y)) for x, y in raw]
                if len(poly) < 3 or any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in poly):
                    raise ValueError("polygon %d invalid" % (i + 1))
                return poly

            beds = [Bed(bed_id=str(b.get("bed_id") or i + 1)[:16], polygon=polygon(b["polygon"], i))
                    for i, b in enumerate(body.get("beds") or [])]
            # หน้าเว็บเก่าที่ค้างในเบราว์เซอร์ไม่ส่ง rest/door → คงค่าเดิมไว้
            extra = {k: [polygon(p, i) for i, p in enumerate(body[k] or [])] for k in ("rest", "door", "ignore") if k in body}
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, "bad zones: %s" % exc)
        old = load_zones(camera_id, zdir)
        bak = data_root / "backup" / "zones"
        bak.mkdir(parents=True, exist_ok=True)
        src = zdir / ("%s.yaml" % camera_id)
        if src.exists():
            (bak / ("%s_%s.yaml" % (camera_id, datetime.now().strftime("%Y%m%d_%H%M%S")))).write_bytes(src.read_bytes())
        save_zones(Zones(camera_id=camera_id, beds=beds, floor=old.floor, door=extra.get("door", old.door),
                         rest=extra.get("rest", old.rest), ignore=extra.get("ignore", old.ignore)), zdir)
        fn = getattr(status, "reload_zones", None)
        applied = bool(fn(camera_id)) if fn else False
        log.warning("ZONES updated for %s by %s (%d beds, applied_live=%s)", camera_id, user_name, len(beds), applied)
        return JSONResponse({"ok": True, "beds": len(beds), "applied_live": applied,
                             **{k: len(v) for k, v in extra.items()}})

    @app.get("/live", response_class=HTMLResponse)
    def live(request: Request, _u: str = Depends(auth)):
        cams = [c.get("camera_id") for c in (status.snapshot().get("cameras") or []) if c.get("camera_id")]
        names = {c["camera_id"]: c.get("room_name") or "" for c in (status.snapshot().get("cameras") or [])
                 if c.get("camera_id")}
        cols = 1 if len(cams) == 1 else 2 if len(cams) <= 4 else 3 if len(cams) <= 9 else 4
        return render(request, "live.html", cams=sorted(cams), names=names, own_unlock=True, cols=cols)

    @app.get("/view", response_class=HTMLResponse)
    def view(request: Request, _u: str = Depends(auth)):
        """ภาพจากกล้องล้วน ไม่มีโครงกระดูก · ต้องปลดล็อกด้วยรหัส และหมดเวลาเอง."""
        snap = status.snapshot().get("cameras") or []
        names = {c["camera_id"]: c.get("room_name") or "" for c in snap if c.get("camera_id")}
        return render(request, "view.html", cams=sorted(names), names=names, own_unlock=True)

    @app.get("/preview/{camera_id}.jpg")
    def preview(request: Request, camera_id: str, real: int = 0, w: int = 0, plain: int = 0, bare: int = 0,
                since: int = -1, _u: str = Depends(auth)):
        if (real or plain) and not real_ok(request):
            raise HTTPException(403, "ภาพจริงต้องปลดล็อกด้วยรหัสก่อน")
        t0 = time.perf_counter()
        width = max(160, min(1920, w)) if w > 0 else 0
        # since = เลขเฟรมที่หน้าเว็บมีอยู่แล้ว · ยังไม่มีเฟรมใหม่ → 204 ทันที ไม่วาด/บีบภาพซ้ำ
        seq_of = getattr(status, "frame_seq", None)
        seq = seq_of(camera_id) if seq_of else None
        if since >= 0 and seq is not None and seq == since:
            return Response(status_code=204, headers={"Cache-Control": "no-store", "X-Frame-Seq": str(seq)})
        jpg = (status.preview(camera_id, real=True, width=width, plain=True) if plain
               else status.preview(camera_id, bare=True, width=width) if bare and not real
               else status.preview(camera_id, real=bool(real), width=width))
        if jpg is None:
            raise HTTPException(404, "no preview")
        # X-Render-Ms: เวลาที่เครื่องใช้เตรียมภาพ — หน้าเรียลไทม์ใช้แยกว่าช้าที่เครื่องหรือช้าที่เครือข่าย
        hdr = {"Cache-Control": "no-store", "X-Render-Ms": "%.0f" % ((time.perf_counter() - t0) * 1000)}
        if seq is not None:
            hdr["X-Frame-Seq"] = str(seq)
        return Response(jpg, media_type="image/jpeg", headers=hdr)

    @app.get("/events", response_class=HTMLResponse)
    def events(
        request: Request,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        room: Optional[str] = None,
        type: Optional[str] = None,  # noqa: A002
        label: Optional[str] = None,
        page: int = 1,
        _u: str = Depends(auth),
    ):
        per = 50
        page = max(1, page)
        rows = db.list_events(date_from or None, date_to or None, room or None, type or None, None, label or None,
                              limit=per + 1, offset=(page - 1) * per)
        filters = dict(date_from=date_from or "", date_to=date_to or "", room=room or "", type=type or "",
                       label=label or "")
        return render(request, "events.html", rows=rows[:per], has_next=len(rows) > per, page=page,
                      filters=filters, rooms=db.distinct("room_name"), types=list(TYPE_TH.keys()))

    @app.get("/events/{event_id}", response_class=HTMLResponse)
    def event_detail(request: Request, event_id: str, user_name: str = Depends(auth)):
        ev = db.get_event(event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        return render(request, "event.html", e=ev, user_name=user_name)

    @app.post("/events/{event_id}/label")
    def set_label(
        event_id: str,
        label: str = Form(...),
        labeled_by: str = Form(""),
        note: str = Form(""),
        user_name: str = Depends(auth),
    ):
        if label not in LABELS + ("clear",):
            raise HTTPException(400, "invalid label")
        by = (labeled_by or "").strip()[:80] or user_name
        ok = db.set_label(event_id, None if label == "clear" else label, by, (note or "").strip()[:500] or None)
        if not ok:
            raise HTTPException(404, "event not found")
        log.info("label %s → %s by %s", event_id, label, by)
        return RedirectResponse("/events/%s?saved=1" % event_id, status_code=303)

    @app.post("/events/{event_id}/delete-media")
    def delete_media(event_id: str, user_name: str = Depends(auth)):
        """ลบคลิป + ภาพของเหตุการณ์ (เก็บแถวบันทึกวัน-เวลาไว้เป็นหลักฐาน)."""
        ev = db.get_event(event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        removed = 0
        for key in ("clip_path", "snapshot_path"):
            rel = ev.get(key)
            if not rel:
                continue
            for victim in ((rel, _skel_rel(rel)) if key == "snapshot_path" else (rel,)):
                p = (data_root / victim).resolve()
                if data_root in p.parents and p.is_file():
                    p.unlink()
                    removed += 1
        db.clear_media(event_id)
        log.warning("media deleted for event %s (%d files) by %s", event_id, removed, user_name)
        return RedirectResponse("/events/%s?deleted=1" % event_id, status_code=303)

    @app.post("/events/{event_id}/delete")
    def delete_event(event_id: str, user_name: str = Depends(auth)):
        """ลบเหตุการณ์ทั้งแถว + ไฟล์คลิป/ภาพ (กู้คืนไม่ได้)."""
        ev = db.get_event(event_id)
        if ev is None:
            raise HTTPException(404, "event not found")
        for key in ("clip_path", "snapshot_path"):
            rel = ev.get(key)
            if rel:
                for victim in ((rel, _skel_rel(rel)) if key == "snapshot_path" else (rel,)):
                    p = (data_root / victim).resolve()
                    if data_root in p.parents and p.is_file():
                        p.unlink()
        db.delete_event(event_id)
        log.warning("event %s (%s %s %s) deleted entirely by %s", event_id, ev.get("type"), ev.get("room_name"),
                    ev.get("ts"), user_name)
        return RedirectResponse("/events?deleted=1", status_code=303)

    @app.get("/media/{event_id}/snapshot")
    def media_snapshot(request: Request, event_id: str, real: int = 0, _u: str = Depends(auth)):
        ev = db.get_event(event_id) or {}
        rel = ev.get("snapshot_path")
        if real:
            if not real_ok(request):
                raise HTTPException(403, "ภาพจริงต้องปลดล็อกด้วยรหัสก่อน")
            return FileResponse(str(safe_file(rel)), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        # ค่าเริ่มต้น = ภาพโหมดเส้นแกน (เหตุการณ์เก่าก่อนมีโหมดนี้จะไม่มีภาพ)
        return FileResponse(str(safe_file(_skel_rel(rel))), media_type="image/jpeg")

    @app.get("/media/{event_id}/clip")
    def media_clip(request: Request, event_id: str, _u: str = Depends(auth)):
        if not real_ok(request):
            raise HTTPException(403, "คลิปเป็นภาพจริง — ต้องปลดล็อกด้วยรหัสก่อน")
        ev = db.get_event(event_id) or {}
        return FileResponse(str(safe_file(ev.get("clip_path"))), media_type="video/mp4",
                            filename="%s.mp4" % event_id)

    @app.get("/export", response_class=HTMLResponse)
    def export_page(request: Request, date_from: Optional[str] = None, date_to: Optional[str] = None,
                    _u: str = Depends(auth)):
        if not date_from:
            date_from = (datetime.now() - timedelta(days=13)).strftime("%Y-%m-%d")
        if not date_to:
            date_to = datetime.now().strftime("%Y-%m-%d")
        rows = db.daily_summary(date_from, date_to)
        return render(request, "export.html", rows=rows, date_from=date_from, date_to=date_to)

    @app.get("/export/daily.csv")
    def export_csv(date_from: Optional[str] = None, date_to: Optional[str] = None, _u: str = Depends(auth)):
        rows = db.daily_summary(date_from or None, date_to or None)
        buf = io.StringIO()
        buf.write("﻿")  # BOM ให้ Excel อ่านภาษาไทยถูก
        w = csv.writer(buf)
        w.writerow(["date", "room", "type", "mode", "total", "true_positive", "false_positive", "unlabeled", "sent"])
        for r in rows:
            w.writerow([r["day"], r["room_name"], r["type"], r["mode"], r["total"], r["true_positive"],
                        r["false_positive"], r["unlabeled"], r["sent"]])
        name = "yamratri_daily_%s_%s.csv" % (date_from or "all", date_to or "all")
        return Response(buf.getvalue().encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="%s"' % name})

    @app.get("/api/alarms")
    def api_alarms(_u: str = Depends(auth)):
        """เหตุที่ยังไม่มีคนกดยืนยันใน 15 นาทีล่าสุด — หน้าเรียลไทม์ใช้ขึ้นแถบแดงและส่งเสียง."""
        now = time.time()
        # ล้ม/นอนพื้น = ฉุกเฉิน · ลุกจากเตียง/นั่งขอบเตียง/ไม่กลับเตียง = เตือนก่อนล้ม (ช่วงเฝ้ากลางคืน มีผู้ช่วยอยู่ไม่นับ)
        rows = [e for t in ("FALL", "ON_FLOOR", "BED_EXIT", "BED_EDGE_RISK", "NOT_RETURNED")
                for e in db.list_events(etype=t, limit=20, label="none")
                if now - float(e["ts"]) <= 15 * 60 and "unsure" not in (e.get("tags") or [])
                and not (t not in ("FALL", "ON_FLOOR") and "assisted" in (e.get("tags") or []))]
        rows.sort(key=lambda e: float(e["ts"]), reverse=True)
        return JSONResponse([{"id": e["id"], "type": e["type"], "type_th": TYPE_TH.get(e["type"], e["type"]),
                              "critical": SEVERITY.get(e["type"]) == "CRITICAL", "room": e.get("room_name") or e["camera_id"],
                              "camera": e["camera_id"],
                              "bed": e.get("bed_id") or "", "time": _fmt_ts(e["ts"])} for e in rows])

    # ---------------- ตั้งค่า LINE (กรอกในฟอร์ม · token อยู่ใน .env ของเครื่องนี้ ไม่ส่งกลับมาที่หน้าเว็บ)
    from ..config import PROJECT_ROOT
    env_file = Path(env_path) if env_path else PROJECT_ROOT / ".env"
    make_api = line_api_factory or (lambda token: line_admin.LineApi(token))

    def do_restart() -> bool:
        if restart_service:
            return bool(restart_service())
        import subprocess
        try:
            subprocess.Popen(["systemctl", "--user", "restart", "yamratri"], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except OSError:
            return False

    def same_origin(request: Request) -> None:
        """กันเว็บอื่นสั่งฟอร์มแทนผู้ใช้ที่ล็อกอินค้างไว้."""
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if origin:
            if origin.split("://", 1)[-1] != host:
                raise HTTPException(403, "cross-origin request refused")
        elif request.headers.get("sec-fetch-site") == "cross-site":
            raise HTTPException(403, "cross-origin request refused")

    def line_back(code: str, ok: bool = True) -> RedirectResponse:
        return RedirectResponse("/line?%s=%s" % ("ok" if ok else "err", code), status_code=303)

    LINE_MSG = {
        "saved": "บันทึกแล้ว · ยังไม่ส่งแจ้งเตือนจริงจนกว่าจะเปิดโหมด LIVE และ restart",
        "tested": "ส่งข้อความทดสอบแล้ว ตรวจใน LINE ว่าได้รับ",
        "restarting": "กำลัง restart ระบบ หน้านี้จะโหลดไม่ได้ 1–2 นาที แล้วค่อยรีเฟรช",
        "live": "ตั้งเป็น LIVE ในไฟล์แล้ว · กด restart เพื่อให้เริ่มส่งจริง",
        "shadow": "ตั้งเป็น SHADOW ในไฟล์แล้ว · กด restart เพื่อให้หยุดส่ง",
    }

    @app.get("/line", response_class=HTMLResponse)
    def line_page(request: Request, _u: str = Depends(auth)):
        env = line_admin.read_env_file(env_file)
        token, to = env.get("LINE_CHANNEL_ACCESS_TOKEN", ""), env.get("LINE_GROUP_ID", "")
        q = request.query_params
        ok_code, err = q.get("ok", ""), q.get("err", "")
        return render(request, "line.html", has_token=bool(token), token_hint=line_admin.mask(token),
                      to_kind=line_admin.recipient_kind(to), to_hint=line_admin.mask(to),
                      file_mode=(env.get("MODE") or "shadow").lower(), env_ok=env_file.exists(),
                      ok_msg=LINE_MSG.get(ok_code, ""), err_msg=err[:300] if err else "")

    @app.post("/line/save")
    async def line_save(request: Request, _u: str = Depends(auth)):
        same_origin(request)
        form = await request.form()
        env = line_admin.read_env_file(env_file)
        token = line_admin.clean_token(str(form.get("token") or "")) or env.get("LINE_CHANNEL_ACCESS_TOKEN", "")
        to = "".join(str(form.get("to") or "").split()) or env.get("LINE_GROUP_ID", "")
        if not env_file.exists():
            return line_back("ไม่พบไฟล์ .env ของเครื่องนี้", ok=False)
        if not token:
            return line_back("ยังไม่ได้ใส่ Channel access token", ok=False)
        if not line_admin.TOKEN_RE.match(token):
            return line_back("token รูปแบบไม่ถูก ให้คัดลอก Channel access token (long-lived) ทั้งสายจาก LINE Developers", ok=False)
        if not line_admin.ID_RE.match(to):
            return line_back("ID ผู้รับไม่ถูกรูปแบบ ต้องขึ้นต้นด้วย U (คนเดียว) หรือ C (กลุ่ม) ตามด้วยตัวอักษร 32 ตัว", ok=False)
        try:
            make_api(token).info()                      # ตรวจ token กับ LINE ก่อนบันทึก
            line_admin.update_env_file(env_file, {"LINE_CHANNEL_ACCESS_TOKEN": token, "LINE_GROUP_ID": to})
        except line_admin.LineError as ex:
            return line_back(str(ex), ok=False)
        log.info("LINE settings saved from dashboard by %s (recipient=%s)", _u, line_admin.recipient_kind(to))
        return line_back("saved")

    @app.post("/line/test")
    async def line_test(request: Request, _u: str = Depends(auth)):
        same_origin(request)
        env = line_admin.read_env_file(env_file)
        token, to = env.get("LINE_CHANNEL_ACCESS_TOKEN", ""), env.get("LINE_GROUP_ID", "")
        if not token or not line_admin.ID_RE.match(to):
            return line_back("ยังไม่ได้บันทึก token และ ID ผู้รับ", ok=False)
        try:
            make_api(token).push_test(to)
        except line_admin.LineError as ex:
            return line_back(str(ex), ok=False)
        return line_back("tested")

    @app.post("/line/mode")
    async def line_mode(request: Request, _u: str = Depends(auth)):
        same_origin(request)
        form = await request.form()
        want = str(form.get("mode") or "")
        if want not in ("live", "shadow"):
            return line_back("โหมดไม่ถูกต้อง", ok=False)
        env = line_admin.read_env_file(env_file)
        if want == "live":
            if str(form.get("confirm") or "").strip().lower() != "live":
                return line_back("ไม่ได้พิมพ์คำว่า live ยืนยัน จึงยังไม่เปลี่ยนโหมด", ok=False)
            if not env.get("LINE_CHANNEL_ACCESS_TOKEN") or not line_admin.ID_RE.match(env.get("LINE_GROUP_ID", "")):
                return line_back("ยังไม่ได้บันทึก token และ ID ผู้รับ จึงเปิด LIVE ไม่ได้", ok=False)
        try:
            line_admin.update_env_file(env_file, {"MODE": want})
        except (line_admin.LineError, OSError) as ex:
            return line_back(str(ex), ok=False)
        log.warning("MODE set to %s in .env from dashboard by %s (applies after restart)", want, _u)
        return line_back(want)

    @app.post("/line/restart")
    async def line_restart(request: Request, _u: str = Depends(auth)):
        same_origin(request)
        if not do_restart():
            return line_back("สั่ง restart ไม่สำเร็จ ให้รันเอง: systemctl --user restart yamratri", ok=False)
        log.warning("service restart requested from dashboard by %s", _u)
        return line_back("restarting")

    @app.get("/api/status")
    def api_status(_u: str = Depends(auth)):
        return JSONResponse(status.snapshot())

    return app


# ---------------------------------------------------------------- run

def _credentials() -> Optional[tuple]:
    user = (os.environ.get("DASHBOARD_USER") or "nurse").strip()
    password = (os.environ.get("DASHBOARD_PASSWORD") or "").strip()
    if not password:
        log.error("DASHBOARD_PASSWORD is empty in .env — dashboard NOT started")
        return None
    return user, password


def start_dashboard_thread(db: EventDB, data_dir: Path, status: StatusProvider) -> Optional[threading.Thread]:
    """เปิด dashboard ใน thread ของโปรเซส main (ใช้สถานะสด + preview ได้)."""
    creds = _credentials()
    if creds is None:
        return None
    try:
        host = resolve_bind_host()
    except ValueError as ex:
        log.error("%s", ex)
        return None
    import uvicorn

    app = create_app(db, data_dir, status, creds[0], creds[1])
    config = uvicorn.Config(app, host=host, port=dashboard_port(), log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[assignment]  # main จัดการ signal เอง
    t = threading.Thread(target=server.run, name="dashboard", daemon=True)
    t.start()
    log.info("dashboard: http://%s:%d (LAN only, basic auth user=%s)", host, dashboard_port(), creds[0])
    return t


def main() -> int:
    """รัน dashboard แยกโปรเซส: python -m yamratri.dashboard"""
    from ..config import DATA_DIR, PROJECT_ROOT, load_env
    from ..health import setup_logging

    load_env()
    setup_logging(PROJECT_ROOT / "logs")
    creds = _credentials()
    if creds is None:
        return 1
    host = resolve_bind_host()
    import uvicorn

    db = EventDB(DATA_DIR / "events.db")
    app = create_app(db, DATA_DIR, FileStatus(DATA_DIR / "status.json"), creds[0], creds[1])
    log.info("dashboard (standalone): http://%s:%d", host, dashboard_port())
    uvicorn.run(app, host=host, port=dashboard_port(), log_level="warning", access_log=False)
    return 0
