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
    assert client.get("/media/%s/clip" % e.id, auth=AUTH).status_code == 404    # เหตุการณ์นี้ไม่มีไฟล์คลิป
    db.update_paths(e.id, snapshot_path="../../etc/passwd")
    assert client.get("/media/%s/snapshot" % e.id, auth=AUTH).status_code == 404


def test_real_images_open_to_any_logged_in_user_no_passcode(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "ignored-now")          # ค่าเก่าใน .env ต้องไม่มีผลอีก
    client, e = _unlock_client(tmp_path, monkeypatch)
    assert client.get("/preview/cam01.jpg", auth=AUTH).content == b"\xff\xd8SKEL"       # ค่าเริ่มต้นของ /preview ยังเป็นเส้นแกน
    assert client.get("/preview/cam01.jpg?real=1", auth=AUTH).content == b"\xff\xd8REAL"
    assert client.get("/media/%s/snapshot?real=1" % e.id, auth=AUTH).content == b"\xff\xd8REALFRAME"
    assert client.get("/media/%s/clip" % e.id, auth=AUTH).status_code == 200
    assert client.get("/preview/cam01.jpg?real=1").status_code == 401           # ต้องล็อกอิน dashboard เหมือนเดิม
    assert client.post("/unlock", data={"passcode": "x"}, auth=AUTH).status_code in (404, 405)   # ไม่มีระบบรหัสแล้ว
    page = client.get("/", auth=AUTH).text
    assert "real=1" in page and 'name="passcode"' not in page and "/unlock" not in page


def test_live_page_has_real_buttons_without_unlock_box(tmp_path, monkeypatch):
    client, _ = _unlock_client(tmp_path, monkeypatch)
    t = client.get("/live", auth=AUTH).text
    assert 'class="rb"' in t and 'id="unlockbox"' not in t and 'name="passcode"' not in t and "M6 11h12v9H6z" not in t


def test_zone_editor_saves(tmp_path, monkeypatch):
    import yaml

    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "open-sesame")
    zdir = tmp_path / "zones"
    zdir.mkdir()
    (zdir / "cam01.yaml").write_text("camera_id: cam01\nbeds: []\nfloor: []\ndoor: []\n", encoding="utf-8")
    db = EventDB(tmp_path / "events.db")
    client = TestClient(create_app(db, tmp_path, Status(), *AUTH, zones_dir=zdir))
    body = {"beds": [{"bed_id": "1", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]}]}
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


def test_preview_width_is_clamped(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0: seen.append((real, width)) or b"x")
    client, _ = _unlock_client(tmp_path, monkeypatch)
    r = client.get("/preview/cam01.jpg?w=640", auth=AUTH)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store" and "x-render-ms" in r.headers
    client.get("/preview/cam01.jpg?w=1", auth=AUTH)
    client.get("/preview/cam01.jpg?w=99999", auth=AUTH)
    client.get("/preview/cam01.jpg", auth=AUTH)
    assert seen == [(False, 640), (False, 160), (False, 1920), (False, 0)]
    assert client.get("/preview/cam01.jpg?real=1&w=640", auth=AUTH).status_code == 200
    assert seen[-1] == (True, 640)


def test_zone_editor_saves_rest_and_door_and_old_page_keeps_them(tmp_path, monkeypatch):
    from yamratri.config import load_zones

    monkeypatch.setenv("DASHBOARD_REAL_PASSCODE", "open-sesame")
    zdir = tmp_path / "zones"
    zdir.mkdir()
    tri = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]
    (zdir / "cam01.yaml").write_text("camera_id: cam01\nbeds: []\nfloor: [[[0,0],[1,0],[1,1]]]\ndoor: []\n", encoding="utf-8")
    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH, zones_dir=zdir))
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


def test_view_page_plain_images_open_without_passcode(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0, plain=False: seen.append((real, plain)) or b"x")
    client, _ = _unlock_client(tmp_path, monkeypatch)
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


def test_bare_preview_is_skeleton_only_unless_real_or_plain_asked(tmp_path, monkeypatch):
    seen = []
    client, _ = _unlock_client(tmp_path, monkeypatch)
    monkeypatch.setattr(Status, "preview", lambda self, cid, real=False, width=0, plain=False, bare=False:
                        seen.append((real, plain, bare)) or b"x")
    assert client.get("/preview/cam01.jpg?bare=1&w=480", auth=AUTH).status_code == 200
    for q in ("bare=1&real=1", "bare=1&plain=1"):
        assert client.get("/preview/cam01.jpg?" + q, auth=AUTH).status_code == 200
    assert seen[0] == (False, False, True) and seen[1][0] is True and seen[2][:2] == (True, True)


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


# ---------------------------------------------------------------- /line (ตั้งค่า LINE)

TOK = "A" * 60
UID = "U" + "0123456789abcdef" * 2


class FakeLine:
    def __init__(self, bad=False):
        self.bad, self.sent = bad, []

    def info(self):
        from yamratri.line_admin import LineError
        if self.bad:
            raise LineError("token ไม่ถูกต้องหรือหมดอายุ")
        return {}

    def push_test(self, to):
        self.sent.append(to)


@pytest.fixture()
def line_env(tmp_path):
    envf = tmp_path / ".env"
    envf.write_text("MODE=shadow\nRTSP_CAM01=rtsp://u:p@h/1\nDASHBOARD_PASSWORD=pw-123\n", encoding="utf-8")
    fake = FakeLine()
    restarts = []
    app = create_app(EventDB(tmp_path / "e.db"), tmp_path, Status(), *AUTH, env_path=envf,
                     line_api_factory=lambda token: fake, restart_service=lambda: restarts.append(1) or True)
    return TestClient(app), envf, fake, restarts


def test_line_page_needs_login_and_hides_token(line_env):
    c, envf, _, _ = line_env
    assert c.get("/line").status_code == 401
    assert c.post("/line/save", data={"token": TOK, "to": UID}).status_code == 401
    r = c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH, follow_redirects=False)
    assert r.status_code == 303 and "ok=saved" in r.headers["location"]
    page = c.get("/line", auth=AUTH).text
    assert TOK not in page and UID not in page and "…AAAA" in page


def test_line_save_keeps_other_lines_and_private_mode(line_env):
    c, envf, _, _ = line_env
    c.post("/line/save", data={"token": " " + TOK[:30] + "\n" + TOK[30:], "to": UID}, auth=AUTH)
    text = envf.read_text()
    assert "LINE_CHANNEL_ACCESS_TOKEN=%s\n" % TOK in text and "LINE_GROUP_ID=%s\n" % UID in text
    assert "MODE=shadow" in text and "RTSP_CAM01=rtsp://u:p@h/1" in text and "DASHBOARD_PASSWORD=pw-123" in text
    assert (envf.stat().st_mode & 0o777) == 0o600
    assert list(envf.parent.glob(".env.bak-*"))


def test_line_save_rejects_bad_values_without_writing(line_env):
    c, envf, fake, _ = line_env
    before = envf.read_text()
    for data in ({"token": "short", "to": UID}, {"token": TOK, "to": "Uabc"}, {"token": "", "to": UID}):
        r = c.post("/line/save", data=data, auth=AUTH, follow_redirects=False)
        assert "err=" in r.headers["location"]
    fake.bad = True
    r = c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH, follow_redirects=False)
    assert "err=" in r.headers["location"]
    assert envf.read_text() == before


def test_line_blank_fields_keep_saved_values(line_env):
    c, envf, _, _ = line_env
    c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH)
    new_uid = "U" + "f" * 32
    c.post("/line/save", data={"token": "", "to": new_uid}, auth=AUTH)
    assert "LINE_CHANNEL_ACCESS_TOKEN=%s" % TOK in envf.read_text() and "LINE_GROUP_ID=%s" % new_uid in envf.read_text()


def test_line_test_message_and_restart(line_env):
    c, envf, fake, restarts = line_env
    assert "err=" in c.post("/line/test", auth=AUTH, follow_redirects=False).headers["location"]
    c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH)
    assert "ok=tested" in c.post("/line/test", auth=AUTH, follow_redirects=False).headers["location"]
    assert fake.sent == [UID]
    c.post("/line/restart", auth=AUTH)
    assert restarts == [1]


def test_line_live_needs_confirm_and_saved_keys(line_env):
    c, envf, _, _ = line_env
    r = c.post("/line/mode", data={"mode": "live", "confirm": "live"}, auth=AUTH, follow_redirects=False)
    assert "err=" in r.headers["location"] and "MODE=shadow" in envf.read_text()          # ยังไม่มี token
    c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH)
    r = c.post("/line/mode", data={"mode": "live", "confirm": ""}, auth=AUTH, follow_redirects=False)
    assert "err=" in r.headers["location"] and "MODE=shadow" in envf.read_text()
    c.post("/line/mode", data={"mode": "live", "confirm": "live"}, auth=AUTH)
    assert "MODE=live" in envf.read_text() and envf.read_text().count("MODE=") == 1
    c.post("/line/mode", data={"mode": "shadow"}, auth=AUTH)
    assert "MODE=shadow" in envf.read_text()


def test_line_forms_refuse_cross_site(line_env):
    c, envf, _, restarts = line_env
    before = envf.read_text()
    r = c.post("/line/save", data={"token": TOK, "to": UID}, auth=AUTH, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert c.post("/line/restart", auth=AUTH, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert envf.read_text() == before and not restarts


def test_status_page_shows_bed_scene_label(tmp_path):
    class S(Status):
        def snapshot(self):
            snap = super().snapshot()
            snap["cameras"][0]["scenes"] = {"1": {"code": "sit_edge", "label": "นั่งที่ขอบเตียง"}}
            return snap

    client = TestClient(create_app(EventDB(tmp_path / "e.db"), tmp_path, S(), *AUTH))
    assert "นั่งที่ขอบเตียง" in client.get("/", auth=AUTH).text
