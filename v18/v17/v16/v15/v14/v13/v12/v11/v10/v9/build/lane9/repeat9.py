"""Reconstruct a command line from a saved experiment, with a fresh output file."""
import json
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    p = Path(__file__).resolve().parent
    name = sys.argv[1]
    cfg = json.loads((p / (name + ".json")).read_bytes())["args"]
    cmd = [sys.executable, "-B", str(p / "bench9.py"), "replay_" + name]
    for k, v in cfg.items():
        if k == "tag" or v == [] or v is False:
            continue
        cmd.append("--" + k)
        if v is not True:
            cmd.extend(map(str, v if isinstance(v, list) else [v]))
    print(subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True)

