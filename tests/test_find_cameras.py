"""ตัวค้นหากล้อง: เจอช่องใหม่ ไม่ลองช่องที่ใช้อยู่ซ้ำ และไม่พิมพ์รหัสผ่าน."""
import importlib.util
import os
from pathlib import Path

import pytest

from yamratri.config import load_cameras

spec = importlib.util.spec_from_file_location("find_cameras", Path(__file__).parent.parent / "tools" / "find_cameras.py")
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)


@pytest.fixture()
def env(monkeypatch):
    for i, c in enumerate(load_cameras(), 1):
        monkeypatch.setenv(c.rtsp_url_env, "rtsp://admin:S3cret%%40x@10.9.9.9:554/cam/realmonitor?channel=%d&subtype=1" % (10 if i == 9 else i))
    monkeypatch.setattr(fc, "load_env", lambda: None)
    monkeypatch.setattr(fc, "titles", lambda s: {9: "โถง", 11: "ห้องใหม่"})
    monkeypatch.setattr(fc, "rtsp_hosts", lambda h: [])
    monkeypatch.setattr("sys.argv", ["x", "--max", "12"])


def test_finds_new_channels_without_leaking_password(env, monkeypatch, capsys):
    tried = []

    def probe(url):
        ch = int(fc.CH_RE.search(url).group(2))
        tried.append(ch)
        assert url.startswith("rtsp://admin:S3cret%40x@10.9.9.9:554/") and url.endswith("&subtype=1")
        return (704, 576) if ch in (11, 12) else None

    monkeypatch.setattr(fc, "probe", probe)
    assert fc.main() == 0
    out = capsys.readouterr().out
    assert tried == [9, 11, 12] and "พบกล้องที่ยังไม่อยู่ในระบบ 2 ตัว ที่ช่อง 11, 12" in out and "ห้องใหม่" in out
    assert "S3cret" not in out and "admin" not in out


def test_probe_unreachable_is_quiet(capfd):
    assert fc.probe("rtsp://u:S3cret@127.0.0.1:1/x?channel=1", 1500) is None
    out = capfd.readouterr()
    assert "S3cret" not in out.out + out.err
    os.write(2, b"back\n")
    assert "back" in capfd.readouterr().err
