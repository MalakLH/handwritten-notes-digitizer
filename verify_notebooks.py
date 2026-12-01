import json
import subprocess
from pathlib import Path

for path in Path("notebooks").rglob("*.ipynb"):
    original = json.loads(
        subprocess.check_output(
            ["git", "show", f"HEAD:{path.as_posix()}"]
        ).decode("utf-8")
    )

    current = json.loads(path.read_text(encoding="utf-8"))

    original["metadata"].pop("widgets", None)
    current["metadata"].pop("widgets", None)

    if original == current:
        print(f"[PASS] {path.name}")
    else:
        print(f"[FAIL] {path.name}")