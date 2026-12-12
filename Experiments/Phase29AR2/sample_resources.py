"""Read-only host pressure sampler; model training remains native Swift/Metal."""

import datetime
import json
import re
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path("Experiments/Phase29AR2")
target = ROOT / "resource_observations.json"
existing = json.loads(target.read_text()) if target.exists() else {"observations": []}
result = subprocess.run(["/usr/bin/memory_pressure", "-Q"], capture_output=True, text=True, check=False)
match = re.search(r"System-wide memory free percentage:\s*(\d+(?:\.\d+)?)%", result.stdout)
live_path = ROOT / "capacity_live.json"
live = json.loads(live_path.read_text()) if live_path.exists() else {}
existing["observations"].append({
    "localTime": datetime.datetime.now(ZoneInfo("Europe/Istanbul")).isoformat(),
    "systemMemoryFreePercent": float(match.group(1)) if match else None,
    "memoryPressureCommandExit": result.returncode,
    "capacityStart": live.get("start"),
    "capacityPairCount": live.get("pairCount"),
    "capacitySeed": live.get("seed"),
    "capacityStep": live.get("step"),
    "processMemory": live.get("milestones", [{}])[-1].get("memory"),
})
target.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")
