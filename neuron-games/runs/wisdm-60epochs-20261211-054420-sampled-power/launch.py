
import json
import os
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "C:/Temp/neuro-torch-cache")
sys.path.insert(0, str(root / "source"))
sys.argv = [
    str(root / "source/run_grid.py"),
    "--data", "C:/Temp/neuro-shubh-2d8ffa5-audit/neuron-games/data/raw",
    "--out", str(root),
    "--datasets", "WISDM",
    "--wisdm-epochs", "60",
    "--checkpoint-epochs", "30",
    "--energy-method", "sampled-power",
]
status = {"state": "running", "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}
(root / "status.json").write_text(json.dumps(status, indent=2))
print("Starting six paired WISDM runs from random initialization, 60 epochs each.", flush=True)
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except BaseException as error:
    status.update(state="failed", error=repr(error))
    raise
else:
    status["state"] = "completed"
    print("Completed all six 60-epoch WISDM runs.", flush=True)
finally:
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    (root / "status.json").write_text(json.dumps(status, indent=2))
