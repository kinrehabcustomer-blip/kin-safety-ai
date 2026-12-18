"""ตัวตั้งค่า LINE: ไม่แตะ .env จนกว่าทดสอบส่งผ่าน · ไม่ทับ webhook ของบอทเดิม · ปิด funnel เสมอ."""
import importlib.util
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

spec = importlib.util.spec_from_file_location("line_setup", Path(__file__).parent.parent / "tools" / "line_setup.py")
ls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ls)

USER, GROUP = "U" + "a" * 32, "C" + "b" * 32
ENV = "# หัวไฟล์\nMODE=shadow\nRTSP_CAM01=rtsp://u:p=1@10.0.0.2/x?a=1&b=2\nLINE_GROUP_ID=\n\n#MODE=live\nDASHBOARD_PASSWORD='x y'\n"


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """LINE ปลอม + tailscale/systemctl ปลอม."""
    w = type("W", (), {})()
    w.calls, w.cmds, w.push_code, w.endpoint, w.serve, w.members = [], [], 200, None, {}, 12

    class H(BaseHTTPRequestHandler):
        def _go(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            w.calls.append((self.command, self.path, body, self.headers.get("Authorization")))
            code, out = 200, {}
            if self.headers.get("Authorization") != "Bearer GOOD":
                code = 401
            elif self.path == "/info":
                out = {"displayName": "เฝ้าระวัง", "basicId": "@x"}
            elif self.path == "/message/quota":
                out = {"type": "limited", "value": 300}
            elif self.path == "/message/quota/consumption":
                out = {"totalUsage": 7}
            elif self.path == "/channel/webhook/endpoint" and self.command == "GET":
                code, out = (200, {"endpoint": w.endpoint, "active": True}) if w.endpoint else (404, {"message": "nf"})
            elif self.path == "/channel/webhook/endpoint":
                w.endpoint = body["endpoint"]
            elif self.path == "/channel/webhook/test":
                out = {"success": True}
                threading.Thread(target=w.group_talks, daemon=True).start()
            elif self.path.endswith("/summary"):
                code, out = (200, {"groupName": "เวรดึก"}) if GROUP in self.path else (404, {})
            elif self.path.endswith("/members/count"):
                out = {"count": w.members}
            elif self.path == "/message/push":
                code = w.push_code
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = _go

        def log_message(self, *a):
            pass

    def group_talks():
        secret = "/" + w.endpoint.split("/", 3)[3]
        for path, gid in (("/wrong", GROUP), (secret, "C" + "e" * 32), (secret, GROUP)):
            data = json.dumps({"events": [{"type": "message", "source": {"type": "group", "groupId": gid}}]}).encode()
            try:
                urlopen(Request("http://127.0.0.1:%d%s" % (ls.HOOK_PORT, path), data=data), timeout=5)
            except OSError:
                pass

    w.group_talks = group_talks
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(ls, "API", "http://127.0.0.1:%d" % srv.server_port)
    monkeypatch.setattr(ls, "HOOK_PORT", 18099)
    monkeypatch.setattr(ls, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(ls, "LOG_PATH", tmp_path / "yamratri.log")
    (tmp_path / ".env").write_text(ENV, encoding="utf-8")
    w.env = tmp_path / ".env"

    def run(cmd, **kw):
        w.cmds.append(" ".join(cmd))
        out = ""
        if cmd[:2] == ["tailscale", "status"]:
            out = json.dumps({"Self": {"DNSName": "jet.tail.ts.net."}})
        elif cmd[:2] == ["tailscale", "serve"]:
            out = json.dumps(w.serve)
        elif cmd[0] == "systemctl":
            (tmp_path / "yamratri.log").write_text("x starting — MODE=live\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(ls.subprocess, "run", run)
    monkeypatch.setattr(ls.time, "sleep", lambda s: None)
    w.token = "GOOD"
    monkeypatch.setattr(ls.getpass, "getpass", lambda p="": w.token)

    def answers(*a):
        it = iter(a)
        monkeypatch.setattr("builtins.input", lambda p="": (print(p), next(it))[1])

    w.answers = answers
    monkeypatch.setattr("sys.argv", ["line_setup.py"])
    yield w
    srv.shutdown()
    srv.server_close()


def pushes(w):
    return [c for c in w.calls if c[1] == "/message/push"]


def test_update_env_touches_only_named_keys(tmp_path):
    p = tmp_path / ".env"
    p.write_text(ENV, encoding="utf-8")
    b = ls.update_env(p, {"MODE": "live", "LINE_GROUP_ID": "G", "LINE_CHANNEL_ACCESS_TOKEN": "a+b/c="})
    assert p.read_text(encoding="utf-8") == ENV.replace("\nMODE=shadow", "\nMODE=live").replace(
        "LINE_GROUP_ID=", "LINE_GROUP_ID=G") + "LINE_CHANNEL_ACCESS_TOKEN=a+b/c=\n"
    assert b.read_text(encoding="utf-8") == ENV
    assert p.stat().st_mode & 0o777 == b.stat().st_mode & 0o777 == 0o600
    assert ls.read_env(p)["LINE_CHANNEL_ACCESS_TOKEN"] == "a+b/c="


def test_self_setup_default_stays_shadow(world, capsys):
    world.answers("y", "1", USER, "y", "y", "", "n")
    assert ls.main() == 0
    env = ls.read_env(world.env)
    assert env["MODE"] == "shadow" and env["LINE_GROUP_ID"] == USER and env["LINE_CHANNEL_ACCESS_TOKEN"] == "GOOD"
    assert len(pushes(world)) == 1 and "[ทดสอบ]" in pushes(world)[0][2]["messages"][0]["text"]
    assert "GOOD" not in capsys.readouterr().out
    assert not any("tailscale" in c or "systemctl" in c for c in world.cmds)


def test_group_setup_live(world, capsys):
    world.answers("y", "2", "y", "y", "y", "live", "y")
    assert ls.main() == 0
    env = ls.read_env(world.env)
    assert env["MODE"] == "live" and env["LINE_GROUP_ID"] == GROUP
    out = capsys.readouterr().out
    assert "เวรดึก" in out and "12 คน" in out and "โหมดที่ใช้จริง: live" in out
    assert any("funnel --https=443 off" in c for c in world.cmds)
    with pytest.raises(OSError):
        urlopen("http://127.0.0.1:%d/" % ls.HOOK_PORT, timeout=1)          # ตัวรับปิดแล้ว


def test_existing_bot_webhook_is_never_replaced(world, capsys):
    world.endpoint = "https://chat.example.com/api/line"
    world.answers("y", "2")
    assert ls.main() == 1
    assert world.endpoint == "https://chat.example.com/api/line" and not pushes(world)
    assert not any("funnel" in c for c in world.cmds) and world.env.read_text(encoding="utf-8") == ENV


def test_port_in_use_is_left_alone(world):
    world.serve = {"TCP": {"443": {"HTTPS": True}}}
    world.answers("y", "2")
    assert ls.main() == 1
    assert not any("funnel" in c for c in world.cmds) and world.endpoint is None


@pytest.mark.parametrize("answers,push,token", [
    (("y", "1", USER, "y"), 400, "GOOD"),            # LINE ไม่รับ
    (("y", "1", USER, "y", "n"), 200, "GOOD"),       # ไม่ได้รับข้อความจริง
    (("y", "1", "my-line-id"), 200, "GOOD"),         # ใส่ ID ผิดชนิด
    (("n",), 200, "GOOD"),                           # ผิด OA
    ((), 200, "BAD"),                                # token ผิด
])
def test_nothing_saved_when_any_step_fails(world, answers, push, token):
    world.push_code, world.token = push, token
    world.answers(*answers)
    assert ls.main() == 1
    assert world.env.read_text(encoding="utf-8") == ENV and not list(world.env.parent.glob(".env.*"))


def test_cancel_while_waiting_closes_funnel(world, monkeypatch):
    world.answers("y", "2")
    world.group_talks = lambda: None

    class Cancelled(ls.queue.Queue):
        def get(self, block=True, timeout=None):
            raise KeyboardInterrupt

    monkeypatch.setattr(ls.queue, "Queue", Cancelled)
    assert ls.main() == 130
    assert world.cmds[-1].endswith("funnel --https=443 off") and world.env.read_text(encoding="utf-8") == ENV


def test_off_and_check(world, monkeypatch, capsys):
    world.env.write_text(ENV.replace("MODE=shadow", "MODE=live", 1).replace("LINE_GROUP_ID=", "LINE_GROUP_ID=" + GROUP)
                         + "LINE_CHANNEL_ACCESS_TOKEN=GOOD\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["x", "--check"])
    assert ls.main() == 0
    out = capsys.readouterr().out
    assert "live" in out and "กลุ่ม" in out and "7 จาก 300" in out and "GOOD" not in out and not pushes(world)
    monkeypatch.setattr("sys.argv", ["x", "--off"])
    assert ls.main() == 0
    assert ls.read_env(world.env)["MODE"] == "shadow" and "systemctl --user restart yamratri" in world.cmds
