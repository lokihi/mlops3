import json
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
if name not in {"baseline", "candidate"}:
    raise SystemExit("Config must be baseline or candidate")
source = ROOT / "configs" / f"{name}.json"
target = ROOT / "config/settings.json"
if not source.exists():
    raise SystemExit(f"Missing config: {source}")
if target.exists():
    rollback = ROOT / "results" / "rollback-settings.json"
    rollback.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, rollback)
shutil.copy2(source, target)
print(f"Activated {name}: {json.loads(target.read_text())['version']}")
print("Restart the app service to apply the configuration. Database volumes are not changed.")
