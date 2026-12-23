import threading
import time

from yamratri.health import Watchdog


def test_watchdog_fires_on_stall():
    fired = threading.Event()
    wd = Watchdog(stall_seconds=0.2, on_stall=fired.set)
    wd._last -= 10  # จำลองว่า loop ค้างมานาน
    wd.start()
    assert fired.wait(7.0)


def test_watchdog_quiet_when_kicked():
    fired = threading.Event()
    wd = Watchdog(stall_seconds=6.0, on_stall=fired.set)
    wd.start()
    t0 = time.time()
    while time.time() - t0 < 1.0:
        wd.kick()
        time.sleep(0.05)
    wd.stop()
    assert not fired.is_set()


def test_memory_report_names_programs_without_arguments(tmp_path):
    from yamratri.health import memory_report

    (tmp_path / "meminfo").write_text("MemTotal: 7803000 kB\nMemAvailable: 512000 kB\nSwapTotal: 3900000 kB\nSwapFree: 0 kB\n")
    for pid, name, rss, swap, cmd in [(1, "python3", 2048000, 0, b"python3\0-m\0yamratri.main\0"),
                                      (2, "code", 1024000, 512000, b"code\0"), (3, "code", 1024000, 0, b"code\0"),
                                      (4, "node", 102400, 0, b"node\0/x/server.js\0--token=SECRET\0"), (5, "kworker", 0, 0, b"")]:
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "status").write_text("Name:\t%s\nVmRSS:\t%d kB\nVmSwap:\t%d kB\n" % (name, rss, swap))
        (d / "cmdline").write_bytes(cmd)
    free, text = memory_report(tmp_path, me=1)
    assert free == 500
    assert text.index("code 2000+500MB (2 ตัว)") < text.index("ยามราตรี 2000+0MB")
    assert "node server.js" in text and "SECRET" not in text and "kworker" not in text
