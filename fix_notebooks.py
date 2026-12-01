import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = ROOT / "notebooks"

fixed = 0
skipped = 0
failed = 0

for path in NOTEBOOKS_DIR.rglob("*.ipynb"):
    if ".ipynb_checkpoints" in path.parts:
        continue

    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        metadata = notebook.get("metadata", {})

        if "widgets" not in metadata:
            skipped += 1
            print(f"[OK] {path.name}")
            continue

        widgets = metadata["widgets"]

        invalid = not isinstance(widgets, dict) or any(
            not isinstance(widget, dict) or "state" not in widget
            for widget in widgets.values()
        )

        if invalid:
            del metadata["widgets"]

            path.write_text(
                json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            fixed += 1
            print(f"[FIXED] {path.name}")
        else:
            skipped += 1
            print(f"[OK] {path.name}")

    except (OSError, ValueError) as exc:
        failed += 1
        print(f"[ERROR] {path.name}: {exc}")

print("\n--- Summary ---")
print(f"Total:   {fixed + skipped + failed}")
print(f"Fixed:   {fixed}")
print(f"Skipped: {skipped}")
print(f"Failed:  {failed}")