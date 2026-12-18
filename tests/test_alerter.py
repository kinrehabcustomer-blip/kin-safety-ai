import time
from datetime import datetime

from yamratri.alerter import (LINE_PUSH_URL, AlertDispatcher, LineAlerter, ShadowAlerter, build_alerters,
                              format_message)
from yamratri.types import Event


def _ev(**kw):
    base = dict(type="FALL", ts=datetime(2026, 12, 15, 2, 14, 33).timestamp(), camera_id="cam01", room_name="101",
                bed_id="2")
    base.update(kw)
    return Event(**base)


def test_message_format():
    e = _ev()
    assert format_message(e) == "[CRITICAL] ล้ม · ห้อง 101 · เตียง 2 · 02:14:33"
    m = format_message(e, "http://192.168.1.50:8080/")
    assert m.endswith("\nhttp://192.168.1.50:8080/events/%s" % e.id)
    assert format_message(_ev(type="BED_EXIT")).startswith("[WARNING] ลุกจากเตียง · ห้อง 101 · เตียง 2")
    assert "ยังอยู่บนพื้น" in format_message(_ev(repeat=True, tags=["repeat"]))
    assert format_message(_ev(type="CAMERA_OFFLINE", bed_id=None)) == "[SYSTEM] กล้องออฟไลน์ · ห้อง 101 · 02:14:33"


class FakeResp:
    def __init__(self, code):
        self.status_code = code
        self.text = "err"


class FakeSession:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json, headers))
        code = self.codes.pop(0)
        if code == "exc":
            raise ConnectionError("down")
        return FakeResp(code)


def test_line_payload_text_only_no_image():
    s = FakeSession([200])
    a = LineAlerter("TOKEN", "Cgroup", session=s)
    assert a.send_text("hi")
    url, payload, headers = s.calls[0]
    assert url == LINE_PUSH_URL and payload["to"] == "Cgroup"
    assert [m["type"] for m in payload["messages"]] == ["text"]
    assert headers["Authorization"] == "Bearer TOKEN"


def test_retry_three_times_then_give_up(caplog):
    s = FakeSession(["exc", 500, 500])
    d = AlertDispatcher([LineAlerter("T", "G", session=s)], retry_count=3, sleep=lambda x: None)
    assert d.deliver(_ev()) is False
    assert len(s.calls) == 3
    assert "FAILED" in caplog.text and "T" not in [r.getMessage() for r in caplog.records]
    d.close()


def test_retry_succeeds_second_time():
    s = FakeSession([503, 200])
    d = AlertDispatcher([LineAlerter("T", "G", session=s)], retry_count=3, sleep=lambda x: None)
    assert d.deliver(_ev()) is True and len(s.calls) == 2
    d.close()


def test_suppressed_event_not_sent():
    s = FakeSession([200])
    d = AlertDispatcher([LineAlerter("T", "G", session=s)], sleep=lambda x: None)
    assert d.deliver(_ev(type="BED_EXIT", tags=["assisted"], suppress_alert=True)) is False
    assert s.calls == []
    d.close()


def test_shadow_mode_never_sends(monkeypatch):
    alerters = build_alerters("shadow", {"LINE_CHANNEL_ACCESS_TOKEN": "T", "LINE_GROUP_ID": "G"})
    assert len(alerters) == 1 and isinstance(alerters[0], ShadowAlerter)
    # live แต่ไม่มี token → fallback shadow
    assert isinstance(build_alerters("live", {})[0], ShadowAlerter)
    assert isinstance(build_alerters("live", {"LINE_CHANNEL_ACCESS_TOKEN": "T", "LINE_GROUP_ID": "G"})[0], LineAlerter)


def test_dispatcher_async_callback():
    results = []
    s = FakeSession([200])
    d = AlertDispatcher([LineAlerter("T", "G", session=s)], on_result=lambda e, ok: results.append(ok))
    d.submit(_ev())
    t0 = time.time()
    while not results and time.time() - t0 < 5:
        time.sleep(0.01)
    d.close()
    assert results == [True]


def test_message_says_who_fell():
    assert "ผู้ป่วยจากเตียง 2" in format_message(_ev(tags=["from_bed"]))
    assert "ประตู" in format_message(_ev(tags=["from_door", "others_present"]))
    assert "มีคนอื่นอยู่ในห้อง" in format_message(_ev(tags=["from_door", "others_present"]))
    assert "ผู้ป่วย" not in format_message(_ev(type="BED_EXIT", tags=["from_bed"]))


def test_edge_risk_message():
    m = format_message(_ev(type="BED_EDGE_RISK", tags=["legs_over_edge", "restless", "from_bed"]))
    assert m.startswith("[WARNING] เสี่ยงตกเตียง · ห้อง 101 · เตียง 2")
    assert "ขาพ้นขอบเตียง" in m and "ขยับขาถี่" in m and "ผู้ป่วย" not in m


def _line(codes, **kw):
    s = FakeSession(codes)
    return s, AlertDispatcher([LineAlerter("T", "G", session=s)], sleep=lambda x: None, **kw)


def test_only_listed_types_go_to_line_but_falls_always_do():
    s, d = _line([200] * 5, send_types=["CAMERA_OFLINE_typo"])
    assert d.deliver(_ev(type="BED_EXIT")) is False and d.deliver(_ev(type="NOT_RETURNED")) is False
    assert s.calls == []
    assert d.deliver(_ev()) is True and d.deliver(_ev(type="ON_FLOOR")) is True
    assert len(s.calls) == 2
    d.close()


def test_rules_yaml_line_types_are_known_names():
    from yamratri.config import load_rules
    from yamratri.types import TYPE_TH

    types = load_rules().alert.line_types
    assert {"FALL", "ON_FLOOR", "CAMERA_OFFLINE"} <= set(types) <= set(TYPE_TH)


def test_cameras_going_down_together_become_one_message_and_fall_is_not_delayed():
    done = []
    s, d = _line([200] * 9, send_types=["CAMERA_OFFLINE"], group_s=0.6, on_result=lambda e, ok: done.append((e.type, ok)))
    for i in range(1, 10):
        d.submit(_ev(type="CAMERA_OFFLINE", camera_id="cam%02d" % i, room_name="ห้อง%d" % i, bed_id=None))
    t0 = time.time()
    d.submit(_ev())
    while not s.calls and time.time() - t0 < 5:
        time.sleep(0.01)
    assert time.time() - t0 < 0.4 and "ล้ม" in s.calls[0][1]["messages"][0]["text"]
    while len(done) < 10 and time.time() - t0 < 5:
        time.sleep(0.01)
    assert len(s.calls) == 2 and done.count(("CAMERA_OFFLINE", True)) == 9
    text = s.calls[1][1]["messages"][0]["text"]
    assert "9 ตัว" in text and "ห้อง1" in text and "ห้อง9" in text
    d.close()


def test_held_camera_message_is_flushed_on_close():
    s, d = _line([200], group_s=60)
    d.submit(_ev(type="CAMERA_OFFLINE", bed_id=None))
    d.close()
    assert s.calls[0][1]["messages"][0]["text"] == "[SYSTEM] กล้องออฟไลน์ · ห้อง 101 · 02:14:33"


def test_not_returned_message():
    m = format_message(_ev(type="NOT_RETURNED"))
    assert m.startswith("[WARNING] ลุกแล้วไม่กลับเตียง · ห้อง 101 · เตียง 2") and "โปรดไปดู" in m
