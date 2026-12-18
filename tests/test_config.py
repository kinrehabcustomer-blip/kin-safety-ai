import logging
import os

import pytest

from yamratri.config import (CONFIG_DIR, SecretMaskFilter, get_mode, load_cameras, load_env, load_rules, load_zones,
                             mask_url, parse_zones, save_zones)


def test_mask_url_hides_credentials():
    s = "open rtsp://admin:P@ss:w0rd@192.168.1.10:554/Streaming/Channels/102 failed"
    out = mask_url(s)
    assert "admin" not in out and "w0rd" not in out
    assert "rtsp://***@192.168.1.10:554/Streaming/Channels/102" in out
    assert mask_url("rtsp://192.168.1.10/live") == "rtsp://192.168.1.10/live"


def test_log_filter_masks(caplog):
    logger = logging.getLogger("mask-test")
    logger.addFilter(SecretMaskFilter())
    with caplog.at_level(logging.INFO, logger="mask-test"):
        logger.info("url=%s", "rtsp://u:secret@10.0.0.2/s")
    assert "secret" not in caplog.text
    assert "rtsp://***@10.0.0.2/s" in caplog.text


def test_default_mode_is_shadow(monkeypatch):
    monkeypatch.delenv("MODE", raising=False)
    assert get_mode() == "shadow"
    monkeypatch.setenv("MODE", "LIVE")
    assert get_mode() == "live"
    monkeypatch.setenv("MODE", "banana")
    assert get_mode() == "shadow"


def test_load_env(tmp_path, monkeypatch):
    p = tmp_path / ".env"
    p.write_text("# c\nRTSP_X='rtsp://a:b@h/1'\nEMPTY=\nexport MODE=live\n", encoding="utf-8")
    monkeypatch.delenv("RTSP_X", raising=False)
    monkeypatch.delenv("MODE", raising=False)
    env = load_env(p)
    assert env["RTSP_X"] == "rtsp://a:b@h/1" and os.environ["RTSP_X"] == "rtsp://a:b@h/1"
    assert env["EMPTY"] == "" and os.environ["MODE"] == "live"


def test_cameras_yaml_uses_env_names_not_urls():
    cams = load_cameras()
    assert cams, "config/cameras.yaml must define cameras"
    for c in cams:
        assert "://" not in c.rtsp_url_env
        assert c.fps_target > 0


def test_env_example_has_empty_secrets():
    text = (CONFIG_DIR.parent / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith(("RTSP_", "LINE_", "DASHBOARD_PASSWORD")):
            assert line.split("=", 1)[1].strip() == "", line
    assert "MODE=shadow" in text


def test_rules_yaml_complete():
    r = load_rules()
    assert r.bed.occupy_seconds == 10
    assert r.bed_exit.bed_exit_seconds == 5
    assert r.fall.torso_angle_deg == 60
    assert r.alert.cooldown_seconds == 60


def test_rules_missing_key_raises(tmp_path):
    p = tmp_path / "rules.yaml"
    p.write_text("bed: {occupy_seconds: 10}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_rules(p)


def test_zones_roundtrip(tmp_path):
    z = parse_zones({"beds": [{"bed_id": "A", "polygon": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}],
                     "floor": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}, "camX")
    assert len(z.floor) == 1  # polygon เดี่ยวถูกห่อเป็น list
    save_zones(z, tmp_path)
    z2 = load_zones("camX", tmp_path)
    assert z2.beds[0].bed_id == "A" and len(z2.beds[0].polygon) == 3 and z2.door == []


def test_zones_reject_pixel_coordinates():
    with pytest.raises(ValueError):
        parse_zones({"beds": [{"bed_id": "1", "polygon": [[10, 10], [200, 10], [200, 200]]}]}, "c")


def test_missing_zone_file_is_empty(tmp_path):
    z = load_zones("nope", tmp_path)
    assert z.beds == [] and z.floor == []
