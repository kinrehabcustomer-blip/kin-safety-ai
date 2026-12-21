"""สคริปต์ในหน้า dashboard ต้องไม่มี syntax error (เคยพังเพราะคอมเมนต์ท้ายบรรทัดกลืนวงเล็บปิด)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

TPL = Path(__file__).resolve().parents[1] / "yamratri" / "dashboard" / "templates"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("name", ["view.html", "live.html", "status.html"])
def test_inline_script_parses(name, tmp_path):
    src = (TPL / name).read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", src, re.S)
    assert scripts, name
    for i, js in enumerate(scripts):
        js = re.sub(r"\{[{%].*?[%}]\}", "0", js, flags=re.S)
        f = tmp_path / f"{i}.js"
        f.write_text(js, encoding="utf-8")
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, name + ": " + r.stderr[:400]
