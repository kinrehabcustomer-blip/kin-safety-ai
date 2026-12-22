from datetime import datetime

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from yamratri.dashboard.server import create_app, dashboard_public_url, is_lan_ip, resolve_bind_host  # noqa: E402
from yamratri.db import EventDB  # noqa: E402
from yamratri.types import Event  # noqa: E402

AUTH = ("nurse", "pw-123")


class Status:
    def snapshot(self):
        return {"mode": "shadow", "updated": 1.0, "cameras": [
            {"camera_id": "cam01", "room_name": "101", "online": True, "fps": 7.9, "infer_ms": 30.0,
             "backend": "tensorrt-fp16", "beds": {"1": "OCCUPIED"}, "people": 1},
            {"camera_id": "cam02", "room_name": "102", "online": False, "note": "disabled"}]}

    def preview(self, cid, real=False, width=0, plain=False, bare=False):
        if cid != "cam01":
            return None
        return b"\xff\xd8REAL" if real else b"\xff\xd8SKEL"


@pytest.fixture()
def env(tmp_path):
    db = EventDB(tmp_path / "events.db")
    e = Event(type="FALL", ts=datetime(2026, 12, 15, 2, 14, 33).timestamp(), camera_id="cam01", room_name="101",
              bed_id="1", tags=["hip_drop"], mode="shadow")
    snap = "events/2026-12-15/%s.jpg" % e.id
    (tmp_path / "events" / "2026-12-15").mkdir(parents=True)
    (tmp_path / snap).write_bytes(b"\xff\xd8fake")
    db.insert_event(e, snapshot_path=snap)
    db.insert_event(Event(type="CAMERA_OFFLINE", ts=e.ts + 60, camera_id="cam02", room_name="102"))
    app = create_app(db, tmp_path, Status(), *AUTH)
    return TestClient(app), db, e


def test_auth_required(env):
    client, _, _ = env
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("nurse", "wrong")).status_code == 401
    assert client.get("/events", auth=AUTH).status_code == 200


def test_status_page(env):
    client, _, _ = env
    r = client.get("/", auth=AUTH)
    assert r.status_code == 200
    assert "ห้อง 101" in r.text and "มีคนนอน" in r.text and "SHADOW" in r.text
    assert client.get("/preview/cam01.jpg", auth=AUTH).content == b"\xff\xd8SKEL"
    assert client.get("/preview/cam02.jpg", auth=AUTH).status_code == 404
    assert client.get("/api/status", auth=AUTH).json()["cameras"][0]["fps"] == 7.9


def test_events_list_and_filter(env):
    client, db, e = env
    r = client.get("/events", auth=AUTH)
    off_id = [x["id"] for x in db.list_events(etype="CAMERA_OFFLINE")][0]
    assert e.id in r.text and off_id in r.text
    r = client.get("/events?type=FALL&room=101&date_from=2026-12-15&date_to=2026-12-15", auth=AUTH)
    assert e.id in r.text and off_id not in r.text
    r = client.get("/events?label=true_positive", auth=AUTH)
    assert e.id not in r.text


def test_label_buttons(env):
    client, db, e = env
    page = client.get("/events/%s" % e.id, auth=AUTH)
    assert "แจ้งถูก" in page.text and "แจ้งผิด" in page.text
    r = client.post("/events/%s/label" % e.id, data={"label": "false_positive", "labeled_by": "พยาบาล ก",
                                                       "note": "ญาติเดินผ่าน"}, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303
    row = db.get_event(e.id)
    assert row["label"] == "false_positive" and row["labeled_by"] == "พยาบาล ก" and row["note"] == "ญาติเดินผ่าน"
    client.post("/events/%s/label" % e.id, data={"label": "true_positive"}, auth=AUTH)
    assert db.get_event(e.id)["labeled_by"] == "nurse"  # ไม่กรอกชื่อ → ใช้ชื่อ login
    assert client.post("/events/%s/label" % e.id, data={"label": "bogus"}, auth=AUTH).status_code == 400
    assert client.post("/events/nope/label", data={"label": "true_positive"}, auth=AUTH).status_code == 404


def _unlock_client(tmp_path, monkeypatch, passcode="open-sesame"):
    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", passcode)
    db = EventDB(tmp_path / "events.db")
    e = Event(type="FALL", ts=datetime(2026, 12, 15, 2, 14, 33).timestamp(), camera_id="cam01", room_name="101",
              bed_id="1", mode="shadow")
    snap = "events/2026-12-15/%s.jpg" % e.id
    (tmp_path / "events" / "2026-12-15").mkdir(parents=True)
    (tmp_path / snap).write_bytes(b"\xff\xd8REALFRAME")
    (tmp_path / snap.replace(".jpg", ".skel.jpg")).write_bytes(b"\xff\xd8SKELFRAME")
    (tmp_path / "events" / "2026-12-15" / "clip.mp4").write_bytes(b"mp4")
    db.insert_event(e, snapshot_path=snap, clip_path="events/2026-12-15/clip.mp4")
    return TestClient(create_app(db, tmp_path, Status(), *AUTH)), e


def test_media_and_traversal(env):
    client, db, e = env
    # ค่าเริ่มต้นคือภาพโหมดเส้นแกน — เหตุการณ์ที่ไม่มีไฟล์ .skel.jpg จะไม่แสดงภาพจริงแทน
    assert client.get("/media/%s/snapshot" % e.id, auth=AUTH).status_code == 404
    assert client.get("/media/%s/clip" % e.id, auth=AUTH).status_code == 403    # คลิปเป็นภาพจริง ต้องปลดล็อก
    db.update_paths(e.id, snapshot_path="../../etc/passwd")
    assert client.get("/media/%s/snapshot" % e.id, auth=AUTH).status_code == 404


def test_default_is_skeleton_and_real_needs_unlock(tmp_path, monkeypatch):
    client, e = _unlock_client(tmp_path, monkeypatch)
    assert client.get("/preview/cam01.jpg", auth=AUTH).content == b"\xff\xd8SKEL"
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 403
    assert client.get("/media/%s/snapshot" % e.id, auth=AUTH).content == b"\xff\xd8SKELFRAME"
    assert client.get("/media/%s/snapshot?real=1" % e.id, auth=AUTH).status_code == 403
    assert client.get("/media/%s/clip" % e.id, auth=AUTH).status_code == 403
    page = client.get("/", auth=AUTH)
    assert "โหมดเส้นแกน" in page.text and "real=1" not in page.text


def test_unlock_wrong_then_right_then_lock(tmp_path, monkeypatch):
    client, e = _unlock_client(tmp_path, monkeypatch)
    r = client.post("/unlock", data={"passcode": "nope", "next": "/"}, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303 and "unlock=bad" in r.headers["location"]
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 403
    r = client.post("/unlock", data={"passcode": "open-sesame", "next": "/"}, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303 and "yr_real" in r.headers.get("set-cookie", "")
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).content == b"\xff\xd8REAL"
    assert client.get("/media/%s/snapshot?real=1" % e.id, auth=AUTH).content == b"\xff\xd8REALFRAME"
    assert client.get("/media/%s/clip" % e.id, auth=AUTH).content == b"mp4"
    assert "real=1" in client.get("/", auth=AUTH).text            # หน้าสถานะใช้ภาพจริงเมื่อปลดล็อก
    client.post("/lock", data={"next": "/"}, auth=AUTH)
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 403


def test_real_mode_expires_after_5_minutes(tmp_path, monkeypatch):
    import yamratri.dashboard.server as srv

    client, _ = _unlock_client(tmp_path, monkeypatch)
    now = [1_000_000.0]
    monkeypatch.setattr(srv.time, "time", lambda: now[0])
    client.post("/unlock", data={"passcode": "open-sesame"}, auth=AUTH)
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 200
    now[0] += srv.REAL_MODE_SECONDS - 1
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 200
    now[0] += 2
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 403   # กลับเป็นเส้นแกนเอง


def test_real_mode_disabled_without_passcode(tmp_path, monkeypatch):
    client, _ = _unlock_client(tmp_path, monkeypatch, passcode="")
    r = client.post("/unlock", data={"passcode": "", "next": "/"}, auth=AUTH, follow_redirects=False)
    assert "unlock=disabled" in r.headers["location"]
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).status_code == 403


def test_unlock_blocks_after_5_wrong_attempts(tmp_path, monkeypatch):
    client, _ = _unlock_client(tmp_path, monkeypatch)
    for _ in range(5):
        client.post("/unlock", data={"passcode": "x"}, auth=AUTH)
    r = client.post("/unlock", data={"passcode": "open-sesame"}, auth=AUTH, follow_redirects=False)
    assert "unlock=wait" in r.headers["location"]


def test_export_csv(env):
    client, db, e = env
    db.set_label(e.id, "true_positive", "n")
    page = client.get("/export?date_from=2026-12-15&date_to=2026-12-15", auth=AUTH)
    assert page.status_code == 200 and "101" in page.text
    r = client.get("/export/daily.csv?date_from=2026-12-15&date_to=2026-12-15", auth=AUTH)
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    lines = r.content.decode("utf-8-sig").strip().splitlines()
    assert lines[0].startswith("date,room,type")
    assert any(l.startswith("2026-12-15,101,FALL,shadow,1,1,0,0") for l in lines)


def test_empty_password_refused(tmp_path):
    with pytest.raises(ValueError):
        create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), "nurse", "")


def test_bind_lan_only(monkeypatch):
    assert is_lan_ip("192.168.1.20") and is_lan_ip("10.0.0.5") and is_lan_ip("127.0.0.1")
    assert not is_lan_ip("0.0.0.0") and not is_lan_ip("8.8.8.8") and not is_lan_ip("bogus")
    monkeypatch.setenv("DASHBOARD_HOST", "8.8.8.8")
    with pytest.raises(ValueError):
        resolve_bind_host()
    monkeypatch.setenv("DASHBOARD_HOST", "0.0.0.0")
    with pytest.raises(ValueError):
        resolve_bind_host()
    monkeypatch.setenv("DASHBOARD_HOST", "192.168.1.20")
    monkeypatch.setenv("DASHBOARD_PORT", "8080")
    monkeypatch.delenv("DASHBOARD_PUBLIC_URL", raising=False)
    assert resolve_bind_host() == "192.168.1.20"
    assert dashboard_public_url() == "http://192.168.1.20:8080"


def test_red_alarm_banner_for_recent_unconfirmed_fall(tmp_path):
    import time as _t
    db = EventDB(tmp_path / "events.db")
    e = Event(type="FALL", ts=_t.time() - 60, camera_id="cam01", room_name="101", bed_id="3",
              tags=["from_bed"], mode="shadow")
    db.insert_event(e)
    client = TestClient(create_app(db, tmp_path, Status(), *AUTH))
    r = client.get("/", auth=AUTH)
    assert "เหตุการณ์ฉุกเฉิน" in r.text and "ผู้ป่วยจากเตียง" in r.text and e.id in r.text
    client.post("/events/%s/label" % e.id, data={"label": "true_positive", "labeled_by": "พยาบาล A"}, auth=AUTH)
    assert "เหตุการณ์ฉุกเฉิน" not in client.get("/", auth=AUTH).text
    assert "บันทึกการล้ม" in client.get("/events?type=FALL", auth=AUTH).text


def test_status_page_lists_only_critical(env):
    client, _, e = env
    r = client.get("/", auth=AUTH)
    i = r.text.index("เหตุการณ์ล้มล่าสุด")
    section = r.text[i:]
    assert e.id in section                      # FALL แสดง
    assert "กล้องออฟไลน์" not in section         # SYSTEM ไม่แสดงในหน้าแรก


def test_delete_media_keeps_record(env, tmp_path):
    client, db, e = env
    snap = tmp_path / ("events/2026-12-15/%s.jpg" % e.id)
    assert snap.exists()
    r = client.post("/events/%s/delete-media" % e.id, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303 and not snap.exists()
    row = db.get_event(e.id)
    assert row is not None and row["snapshot_path"] is None
    assert client.get("/events/%s" % e.id, auth=AUTH).status_code == 200
    assert client.post("/events/nope/delete-media", auth=AUTH).status_code == 404


def test_delete_event_entirely(env, tmp_path):
    client, db, e = env
    snap = tmp_path / ("events/2026-12-15/%s.jpg" % e.id)
    r = client.post("/events/%s/delete" % e.id, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303 and not snap.exists()
    assert db.get_event(e.id) is None
    assert client.get("/events/%s" % e.id, auth=AUTH).status_code == 404
    assert client.post("/events/%s/delete" % e.id, auth=AUTH).status_code == 404


def test_live_page_real_buttons_locked_then_unlocked(tmp_path, monkeypatch):
    client, _ = _unlock_client(tmp_path, monkeypatch)
    t = client.get("/live", auth=AUTH).text
    assert 'class="rb"' in t and "M6 11h12v9H6z" in t and 'id="unlockbox"' in t       # ยังล็อก → ปุ่มขอรหัส
    assert "REAL_ON=false" in t
    client.post("/unlock", data={"passcode": "open-sesame", "next": "/live"}, auth=AUTH)
    t = client.get("/live", auth=AUTH).text
    assert "REAL_ON=true" in t and 'id="unlockbox"' not in t and "กลับเป็นเส้นแกนอัตโนมัติ" in t


def test_zone_editor_requires_unlock_and_saves(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "open-sesame")
    zdir = tmp_path / "zones"
    zdir.mkdir()
    (zdir / "cam01.yaml").write_text("camera_id: cam01\nbeds: []\nfloor: []\ndoor: []\n", encoding="utf-8")
    db = EventDB(tmp_path / "events.db")
    client = TestClient(create_app(db, tmp_path, Status(), *AUTH, zones_dir=zdir))
    body = {"beds": [{"bed_id": "1", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]}]}
    assert client.post("/zones/cam01/save", json=body, auth=AUTH).status_code == 403
    assert client.get("/zones/cam01/frame.jpg", auth=AUTH).status_code == 403
    client.post("/unlock", data={"passcode": "open-sesame"}, auth=AUTH)
    assert client.post("/zones/cam01/save", json={"beds": [{"polygon": [[0, 0], [2, 0], [1, 1]]}]}, auth=AUTH).status_code == 400
    r = client.post("/zones/cam01/save", json=body, auth=AUTH)
    assert r.status_code == 200 and r.json()["beds"] == 1
    assert yaml.safe_load((zdir / "cam01.yaml").read_text())["beds"][0]["polygon"][2] == [0.5, 0.6]
    assert list((tmp_path / "backup" / "zones").glob("cam01_*.yaml"))        # สำรองไฟล์เดิมก่อนทับ
    assert "เตียง" in client.get("/zones/cam01", auth=AUTH).text


def test_zone_suggest_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "x")
    (tmp_path / "zones_proposed").mkdir()
    (tmp_path / "zones_proposed" / "cam01_fit.json").write_text("[[[0.1,0.1],[0.4,0.1],[0.4,0.5]]]")
    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH))
    assert client.get("/zones/cam01/suggest", auth=AUTH).json()["polygons"][0][2] == [0.4, 0.5]
    assert client.get("/zones/cam02/suggest", auth=AUTH).json() == {"polygons": []}


def test_preview_width_is_clamped_and_never_bypasses_unlock(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0: seen.append((real, width)) or b"x")
    client, _ = _unlock_client(tmp_path, monkeypatch)
    r = client.get("/preview/cam01.jpg?w=640", auth=AUTH)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store" and "x-render-ms" in r.headers
    client.get("/preview/cam01.jpg?w=1", auth=AUTH)
    client.get("/preview/cam01.jpg?w=99999", auth=AUTH)
    client.get("/preview/cam01.jpg", auth=AUTH)
    assert seen == [(False, 640), (False, 160), (False, 1920), (False, 0)]
    assert client.get("/preview/cam01.jpg?real=1&w=640", auth=AUTH).status_code == 403
    assert len(seen) == 4                                  # ยังไม่ปลดล็อก → ไม่แตะภาพจริงเลย


def test_zone_editor_saves_rest_and_door_and_old_page_keeps_them(tmp_path, monkeypatch):
    from yamratri.config import load_zones

    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "open-sesame")
    zdir = tmp_path / "zones"
    zdir.mkdir()
    tri = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]
    (zdir / "cam01.yaml").write_text("camera_id: cam01\nbeds: []\nfloor: [[[0,0],[1,0],[1,1]]]\ndoor: []\n", encoding="utf-8")
    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH, zones_dir=zdir))
    client.post("/unlock", data={"passcode": "open-sesame"}, auth=AUTH)
    r = client.post("/zones/cam01/save", json={"beds": [{"polygon": tri}], "rest": [tri, tri], "door": [tri]}, auth=AUTH)
    assert r.json()["rest"] == 2 and r.json()["door"] == 1
    client.post("/zones/cam01/save", json={"beds": [{"polygon": tri}]}, auth=AUTH)        # หน้าเก่าค้างในเบราว์เซอร์
    z = load_zones("cam01", zdir)
    assert (len(z.beds), len(z.rest), len(z.door), len(z.floor)) == (1, 2, 1, 1)
    assert client.post("/zones/cam01/save", json={"beds": [], "rest": [[[0, 0], [9, 0], [1, 1]]]}, auth=AUTH).status_code == 400


def test_room_names_saved_locally_and_applied_live(tmp_path, monkeypatch):
    from yamratri.config import load_room_names

    applied = []
    monkeypatch.setattr(Status, "set_room_name", lambda self, c, n: applied.append((c, n)), raising=False)
    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH))
    assert client.post("/rooms", data={"room_cam01": "A1"}).status_code == 401
    assert 'name="room_cam01"' in client.get("/zones", auth=AUTH).text
    r = client.post("/rooms", data={"room_cam01": "  ห้อง\nA1 <b>  ", "room_cam02": "", "room_evil": "x"}, auth=AUTH,
                    follow_redirects=False)
    assert r.status_code == 303
    assert load_room_names(tmp_path / "room_names.json") == {"cam01": "A1 <b>"} and applied == [("cam01", "A1 <b>")]


def test_alarm_api_lists_unconfirmed_only(tmp_path):
    import time as _t
    db = EventDB(tmp_path / "e.db")
    now = _t.time()
    evs = [Event(type="FALL", ts=now - 60, camera_id="cam01", room_name="A1", bed_id="1"),
           Event(type="NOT_RETURNED", ts=now - 30, camera_id="cam01", room_name="A1", bed_id="2"),
           Event(type="NOT_RETURNED", ts=now - 30, camera_id="cam02", room_name="A2", tags=["assisted"]),
           Event(type="FALL", ts=now - 3600, camera_id="cam01", room_name="A1"),
           Event(type="BED_EXIT", ts=now - 5, camera_id="cam01", room_name="A1"),
           Event(type="BED_EXIT", ts=now - 6, camera_id="cam02", room_name="A2", tags=["assisted"]),
           Event(type="FALL", ts=now - 4, camera_id="cam03", room_name="A3", tags=["unsure"])]
    for e in evs:
        db.insert_event(e)
    client = TestClient(create_app(db, tmp_path, Status(), *AUTH))
    assert client.get("/api/alarms").status_code == 401
    a = client.get("/api/alarms", auth=AUTH).json()
    assert [(x["type"], x["critical"]) for x in a] == [("BED_EXIT", False), ("NOT_RETURNED", False), ("FALL", True)]
    assert all(x["camera"] for x in a)                                   # หน้าเรียลไทม์ใช้ใส่กรอบแดงให้ถูกห้อง
    client.post("/events/%s/label" % evs[0].id, data={"label": "true_positive"}, auth=AUTH)
    assert [x["type"] for x in client.get("/api/alarms", auth=AUTH).json()] == ["BED_EXIT", "NOT_RETURNED"]


def test_view_page_plain_images_need_unlock(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0, plain=False: seen.append((real, plain)) or b"x")
    client, _ = _unlock_client(tmp_path, monkeypatch)
    page = client.get("/view", auth=AUTH).text
    assert 'name="passcode"' in page and "plain=1" not in page
    assert client.get("/preview/cam01.jpg?plain=1", auth=AUTH).status_code == 403 and seen == []
    client.post("/unlock", data={"passcode": "open-sesame", "next": "/view"}, auth=AUTH)
    page = client.get("/view", auth=AUTH).text
    assert "plain=1" in page and 'name="passcode"' not in page
    assert client.get("/preview/cam01.jpg?plain=1&w=480", auth=AUTH).status_code == 200 and seen == [(True, True)]


def test_overview_shows_motion_under_blanket_and_edge_risk(tmp_path, monkeypatch):
    m = {"state": "moving", "label": "ขยับใต้ผ้าห่ม", "present": True, "seen": False, "over": False, "over_seconds": 0,
         "still_seconds": 0, "minutes": [0, 4, 9]}
    cams = [{"camera_id": "cam01", "room_name": "101", "online": True, "fps": 2.5, "beds": {"1": "OCCUPIED", "2": "OCCUPIED"},
             "bed_motion": {"1": m, "2": dict(m, over=True, over_seconds=25)},
             "risks": [{"track": -1, "kind": "over_moving", "bed": "2", "seconds": 25}]}]
    monkeypatch.setattr(Status, "snapshot", lambda self: {"mode": "shadow", "updated": 1.0, "cameras": cams})
    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH))
    t = client.get("/", auth=AUTH).text
    assert "ขยับใต้ผ้าห่ม" in t and "อาจเป็นขาใต้ผ้าห่ม · 25 วินาที" in t and 'class="room hot"' in t
    assert "ไม่ได้แปลว่าผู้ป่วยปลอดภัย" in t


def test_timeline_and_static_files(tmp_path):
    import time as _t
    from yamratri.dashboard.server import build_timeline

    now = _t.time()
    db = EventDB(tmp_path / "e.db")
    for et, ago in (("FALL", 6), ("COVERED_EDGE", 1), ("BED_EXIT", 13)):
        db.insert_event(Event(type=et, ts=now - ago * 3600, camera_id="cam01", room_name="101", bed_id="1"))
    tl = build_timeline(db.list_events(), now)
    assert [len(x["events"]) for x in tl["lanes"]] == [1, 0, 1, 0] and tl["lanes"][0]["events"][0]["pos"] == 50.0
    client = TestClient(create_app(db, tmp_path, Status(), *AUTH))
    assert client.get("/static/app.css").status_code == 200 and "http" not in client.get("/static/app.css").text
    assert client.get("/static/../server.py").status_code == 404
    page = client.get("/", auth=AUTH).text
    assert "https://" not in page                         # เครื่องอยู่ใน LAN ต้องไม่พึ่งอินเทอร์เน็ต


def test_bare_preview_is_skeleton_only_and_real_still_needs_unlock(tmp_path, monkeypatch):
    seen = []
    client, _ = _unlock_client(tmp_path, monkeypatch)
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0, plain=False, bare=False:
                        seen.append((real, plain, bare)) or b"x")
    assert client.get("/preview/cam01.jpg?bare=1&w=480", auth=AUTH).status_code == 200
    for q in ("bare=1&real=1", "bare=1&plain=1"):
        assert client.get("/preview/cam01.jpg?" + q, auth=AUTH).status_code == 403
    assert seen == [(False, False, True)]


def test_live_page_lists_every_room_with_its_own_status_box(env):
    client = env[0]
    t = client.get("/live", auth=AUTH).text
    assert 'id="mv_cam01"' in t and 'id="mv_cam02"' in t and 'class="fit"' in t and "--n:2" in t


def test_preview_since_skips_unchanged_frames(tmp_path, monkeypatch):
    """หน้าเว็บส่งเลขเฟรมที่มีอยู่แล้วมา · ไม่มีเฟรมใหม่ → 204 ไม่วาดภาพ · มีใหม่/เครื่องรีสตาร์ต → ส่งภาพ + เลขใหม่."""
    seen, seq = [], {"n": 5}
    monkeypatch.setattr(Status, "frame_seq", lambda self, cid: seq["n"], raising=False)
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0, plain=False, bare=False:
                        seen.append(cid) or b"\xff\xd8SKEL")
    app = create_app(EventDB(tmp_path / "events.db"), tmp_path, Status(), *AUTH)
    client = TestClient(app)
    r = client.get("/preview/cam01.jpg?bare=1", auth=AUTH)                 # ไม่ส่ง since = เหมือนเดิม
    assert r.status_code == 200 and r.headers["X-Frame-Seq"] == "5"
    r = client.get("/preview/cam01.jpg?bare=1&since=5", auth=AUTH)
    assert r.status_code == 204 and r.headers["X-Frame-Seq"] == "5" and len(seen) == 1
    seq["n"] = 6
    assert client.get("/preview/cam01.jpg?bare=1&since=5", auth=AUTH).status_code == 200
    seq["n"] = 1                                                            # service รีสตาร์ต เลขเริ่มใหม่
    assert client.get("/preview/cam01.jpg?bare=1&since=6", auth=AUTH).status_code == 200
    assert client.get("/preview/cam01.jpg?real=1&since=1", auth=AUTH).status_code == 403   # ยังต้องปลดล็อกเหมือนเดิม
