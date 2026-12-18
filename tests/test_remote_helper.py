"""ตัวช่วยทางไกล: ทำเฉพาะคำขอที่อนุญาต และย้อนกลับเองเมื่อกล้องไม่ครบ (ใช้ git จริงใน tmp)."""
import importlib.util
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("remote_helper", Path(__file__).parent.parent / "tools" / "remote_helper.py")
rh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rh)
DAY, NIGHT = datetime(2026, 12, 18, 10, 0), datetime(2026, 12, 18, 23, 0)


def git(d, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=d, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def box(tmp_path, monkeypatch):
    up, dev = tmp_path / "up", tmp_path / "jetson"
    up.mkdir()
    git(up, "init", "-q", "-b", "main")
    (up / "a.py").write_text("1\n")
    (up / "zone.yaml").write_text("z\n")
    git(up, "add", "."), git(up, "commit", "-qm", "one")
    git(tmp_path, "clone", "-q", str(up), str(dev))
    (dev / "zone.yaml").write_text("วาดเองในเครื่อง\n")
    (up / "a.py").write_text("2\n")
    git(up, "commit", "-qam", "two")
    monkeypatch.setattr(rh, "ROOT", dev)
    monkeypatch.setattr(rh, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(rh, "RESULT", tmp_path / "logs" / "r.log")
    b = type("B", (), {})()
    b.up, b.dev, b.new, b.old = up, dev, git(up, "rev-parse", "HEAD"), git(dev, "rev-parse", "HEAD")
    b.restarts, b.results = [], [True]
    monkeypatch.setattr(rh, "expected_cameras", lambda: 9)

    def restart_ok(want, wait_s=0):
        b.restarts.append((dev / "a.py").read_text().strip())
        return (b.results.pop(0) if b.results else True), "กล้อง"

    monkeypatch.setattr(rh, "restart_ok", restart_ok)
    return b


def test_update_ok_keeps_local_zone_edit(box):
    assert "สำเร็จ" in rh.update(box.new, True, DAY)
    assert git(box.dev, "rev-parse", "HEAD") == box.new and box.restarts == ["2"]
    assert (box.dev / "zone.yaml").read_text() == "วาดเองในเครื่อง\n"


def test_bad_update_rolls_back_and_restarts_old(box):
    box.results = [False, True]
    assert "ย้อนกลับเวอร์ชันเดิมแล้ว" in rh.update(box.new, True, DAY)
    assert git(box.dev, "rev-parse", "HEAD") == box.old and box.restarts == ["2", "1"]
    assert (box.dev / "zone.yaml").read_text() == "วาดเองในเครื่อง\n"


def test_code_that_does_not_load_is_never_restarted(box, monkeypatch):
    monkeypatch.setattr(rh, "expected_cameras", lambda: -1)
    assert "ไม่ได้ restart" in rh.update(box.new, True, DAY)
    assert git(box.dev, "rev-parse", "HEAD") == box.old and box.restarts == []


def test_refusals(box):
    git(box.up, "checkout", "-qb", "side")
    (box.up / "a.py").write_text("evil\n")
    git(box.up, "commit", "-qam", "side")
    side = git(box.up, "rev-parse", "HEAD")
    for sha, allow, now in ((box.new, False, DAY), (box.new, True, NIGHT), ("main; rm -rf /", True, DAY), (side, True, DAY)):
        assert rh.update(sha, allow, now).startswith("ปฏิเสธ")
    assert git(box.dev, "rev-parse", "HEAD") == box.old and box.restarts == []


def test_conflicting_local_edit_is_left_alone(box):
    (box.up / "zone.yaml").write_text("จาก GitHub\n")
    git(box.up, "commit", "-qam", "zone")
    assert "ไม่ได้อัปเดต" in rh.update(git(box.up, "rev-parse", "HEAD"), True, DAY)
    assert (box.dev / "zone.yaml").read_text() == "วาดเองในเครื่อง\n" and box.restarts == []


def test_requests_are_allowlisted_and_run_once(box, monkeypatch):
    monkeypatch.setattr(rh, "find_cameras", lambda: "พบ 2 ตัว")
    st = {}
    req = json.dumps({"id": "1", "action": "find-cameras"})
    assert rh.handle(req, st, DAY) and not rh.handle(req, st, DAY)
    assert rh.handle(json.dumps({"id": "2", "action": "cat .env"}), st, DAY)
    for bad in ("", "[]", "{}", "{"):
        assert not rh.handle(bad, st, DAY)
    log = rh.RESULT.read_text(encoding="utf-8")
    assert log.count("พบ 2 ตัว") == 1 and "ไม่รู้จักคำขอ" in log
