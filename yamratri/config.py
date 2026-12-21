"""โหลด config (cameras / zones / rules) และ .env.

รองรับ Python 3.8+ (JetPack 5) — ใช้ typing.Optional/List แทน syntax ใหม่
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

Point = Tuple[float, float]
Polygon = List[Point]

_URL_CRED_RE = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*://)(?P<cred>[^/\s]+)@")


def mask_url(text: str) -> str:
    """ซ่อน user:password ใน URL ทุกตัวในข้อความ → ``rtsp://***@host``."""
    if not text:
        return text
    return _URL_CRED_RE.sub(lambda m: m.group("scheme") + "***@", str(text))


class SecretMaskFilter(logging.Filter):
    """logging filter: mask credential ใน URL ทุกข้อความก่อนเขียน log."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        masked = mask_url(msg)
        if masked != msg:
            record.msg = masked
            record.args = None
        return True


# ---------------------------------------------------------------- .env

def load_env(path: Optional[Path] = None, override: bool = False) -> Dict[str, str]:
    """อ่าน .env แบบง่าย (KEY=VALUE) ใส่ os.environ — ไม่ต้องพึ่ง python-dotenv."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    loaded: Dict[str, str] = {}
    if not path.exists():
        log.warning(".env not found at %s — using process environment only", path)
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def get_mode() -> str:
    """MODE=shadow|live (default shadow — ค่าอื่นถือเป็น shadow)."""
    mode = os.environ.get("MODE", "shadow").strip().lower()
    if mode not in ("shadow", "live"):
        log.warning("Unknown MODE=%r — falling back to shadow", mode)
        mode = "shadow"
    return mode


# ---------------------------------------------------------------- cameras

@dataclass
class CameraConfig:
    id: str
    room_name: str
    rtsp_url_env: str
    enabled: bool = True
    fps_target: float = 8.0

    def rtsp_url(self) -> Optional[str]:
        url = os.environ.get(self.rtsp_url_env, "").strip()
        return url or None


def load_cameras(path: Optional[Path] = None, default_fps: float = 8.0) -> List[CameraConfig]:
    path = Path(path) if path else CONFIG_DIR / "cameras.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cams: List[CameraConfig] = []
    seen = set()
    for c in data.get("cameras", []) or []:
        cid = str(c["id"])
        if cid in seen:
            raise ValueError("duplicate camera id: %s" % cid)
        seen.add(cid)
        cams.append(
            CameraConfig(
                id=cid,
                room_name=str(c.get("room_name", cid)),
                rtsp_url_env=str(c.get("rtsp_url_env", "")),
                enabled=bool(c.get("enabled", True)),
                fps_target=float(c.get("fps_target", default_fps) or default_fps),
            )
        )
    return cams


# ---- ชื่อห้องจริง: เก็บใน data/ (ไม่ขึ้น git) · แก้จากหน้า "วาดกรอบเตียง" ทับชื่อใน cameras.yaml

def room_names_path() -> Path:
    return DATA_DIR / "room_names.json"


def clean_room_name(text: Any) -> str:
    name = " ".join("".join(ch if ch.isprintable() else " " for ch in str(text or "")).split())
    if name.startswith("ห้อง ") or name[4:5].isdigit() and name.startswith("ห้อง"):
        name = name[4:].strip()                 # ทุกที่เติมคำว่า "ห้อง" ให้อยู่แล้ว
    return name[:40]


def load_room_names(path: Optional[Path] = None) -> Dict[str, str]:
    path = Path(path) if path else room_names_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): clean_room_name(v) for k, v in data.items() if clean_room_name(v)}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, AttributeError):
        log.warning("cannot read %s — using room names from cameras.yaml", path)
        return {}


def save_room_names(names: Dict[str, str], path: Optional[Path] = None) -> None:
    path = Path(path) if path else room_names_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(str(tmp), str(path))


# ---------------------------------------------------------------- zones

@dataclass
class Bed:
    bed_id: str
    polygon: Polygon


@dataclass
class Zones:
    camera_id: str
    beds: List[Bed] = field(default_factory=list)
    floor: List[Polygon] = field(default_factory=list)
    door: List[Polygon] = field(default_factory=list)
    rest: List[Polygon] = field(default_factory=list)   # โซฟา/เก้าอี้: เอนหรือนอนตรงนี้ไม่นับว่าล้ม
    ignore: List[Polygon] = field(default_factory=list)  # สิ่งของที่โมเดลจับผิดเป็นคน (ตุ๊กตา ขาโต๊ะ ราวแขวน)


def _poly(raw: Any) -> Polygon:
    pts = [(float(p[0]), float(p[1])) for p in raw]
    if len(pts) < 3:
        raise ValueError("polygon needs >= 3 points")
    for x, y in pts:
        if not (-0.01 <= x <= 1.01 and -0.01 <= y <= 1.01):
            raise ValueError("zone coordinates must be normalized 0-1, got (%s, %s)" % (x, y))
    return pts


def _poly_list(raw: Any) -> List[Polygon]:
    """รับได้ทั้ง polygon เดียว หรือ list ของ polygon."""
    if not raw:
        return []
    if isinstance(raw[0][0], (int, float)):
        return [_poly(raw)]
    return [_poly(p) for p in raw]


def parse_zones(data: Dict[str, Any], camera_id: str) -> Zones:
    beds = []
    for i, b in enumerate(data.get("beds", []) or []):
        beds.append(Bed(bed_id=str(b.get("bed_id", i + 1)), polygon=_poly(b["polygon"])))
    return Zones(
        camera_id=str(data.get("camera_id", camera_id)),
        beds=beds,
        floor=_poly_list(data.get("floor")),
        door=_poly_list(data.get("door")),
        rest=_poly_list(data.get("rest")),
        ignore=_poly_list(data.get("ignore")),
    )


def load_zones(camera_id: str, zones_dir: Optional[Path] = None) -> Zones:
    zones_dir = Path(zones_dir) if zones_dir else CONFIG_DIR / "zones"
    path = zones_dir / ("%s.yaml" % camera_id)
    if not path.exists():
        log.warning("No zone file for camera %s (%s) — bed-exit disabled, fall uses whole frame", camera_id, path)
        return Zones(camera_id=camera_id)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return parse_zones(data, camera_id)


def save_zones(zones: Zones, zones_dir: Optional[Path] = None) -> Path:
    zones_dir = Path(zones_dir) if zones_dir else CONFIG_DIR / "zones"
    zones_dir.mkdir(parents=True, exist_ok=True)
    r = lambda p: [[round(x, 4), round(y, 4)] for x, y in p]  # noqa: E731
    data = {
        "camera_id": zones.camera_id,
        "beds": [{"bed_id": b.bed_id, "polygon": r(b.polygon)} for b in zones.beds],
        "floor": [r(p) for p in zones.floor],
        "door": [r(p) for p in zones.door],
        "rest": [r(p) for p in zones.rest],
        "ignore": [r(p) for p in zones.ignore],
    }
    path = zones_dir / ("%s.yaml" % zones.camera_id)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------- rules

class Section(dict):
    """dict ที่อ่านแบบ attribute ได้ (cfg.bed.occupy_seconds)."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError("config key missing: %s" % name) from e


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Section({k: _wrap(v) for k, v in obj.items()})
    return obj


REQUIRED_RULE_KEYS = {
    "bed": ["occupy_seconds", "occupancy_hold_minutes"],
    "bed_exit": ["window_start", "window_end", "bed_exit_seconds", "bed_edge_margin", "suppress_assisted"],
    "fall": [
        "torso_angle_deg", "drop_ratio", "drop_window_s", "drop_latch_s", "aspect_ratio", "min_criteria",
        "fall_confirm_seconds", "suspect_gap_tolerance_s", "on_floor_seconds", "recover_seconds",
    ],
    "alert": ["cooldown_seconds", "repeat_minutes", "retry_count", "retry_delay_s", "request_timeout_s"],
    "tracking": ["keypoint_conf", "track_lost_seconds", "history_seconds"],
}


def load_rules(path: Optional[Path] = None) -> Section:
    """โหลด config/rules.yaml และตรวจว่ามีคีย์ที่ rules engine ต้องใช้ครบ."""
    path = Path(path) if path else CONFIG_DIR / "rules.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = []
    for sec, keys in REQUIRED_RULE_KEYS.items():
        for k in keys:
            if k not in (data.get(sec) or {}):
                missing.append("%s.%s" % (sec, k))
    if missing:
        raise ValueError("rules.yaml missing keys: " + ", ".join(missing))
    return _wrap(data)


def parse_hhmm(text: str) -> Tuple[int, int]:
    h, m = str(text).strip().split(":")
    return int(h), int(m)
