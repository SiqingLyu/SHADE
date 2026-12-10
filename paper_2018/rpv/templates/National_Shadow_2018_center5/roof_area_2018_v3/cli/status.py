"""Display the writer's atomic progress records using only the Python standard library."""
import json
import os
import sys
from pathlib import Path


def main(root):
    found = False
    for name in ("fill_verification.json", "pilot_100p0_21p3/progress.json", "progress.json"):
        path = root / name
        if not path.is_file():
            continue
        found = True
        with path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        missing = record.pop("missing_files", [])
        if missing:
            record["missing_file_count"] = len(missing)
            record["first_missing_file"] = missing[0]
        if os.name == "posix" and record.get("pid"):
            try:
                os.kill(record["pid"], 0)
                record["pid_status"] = "running"
            except ProcessLookupError:
                record["pid_status"] = "exited"
            except PermissionError:
                record["pid_status"] = "unknown"
        print(str(path), json.dumps(record, indent=2, ensure_ascii=False))
    if not found:
        print("No progress records yet. Check the startup log: roof_area_2018_v3.log")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
