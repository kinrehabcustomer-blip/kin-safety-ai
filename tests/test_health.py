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
