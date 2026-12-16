"""Keep wall time and process-tree resident memory for one command."""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

out = Path(sys.argv[1])
start = datetime.datetime.now(datetime.timezone.utc)
t = time.monotonic()
p = subprocess.Popen(sys.argv[2:])
root = psutil.Process(p.pid)
peak_rss = 0
while p.poll() is None:
    try:
        tree = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        tree = [root]
    total = 0
    for child in tree:
        try:
            total += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    peak_rss = max(peak_rss, total)
    time.sleep(0.4)
elapsed = time.monotonic() - t
out.write_text(json.dumps({"start_utc":start.isoformat(), "wall_s": elapsed,
    "process_tree_peak_rss_mib": peak_rss / 2**20, "poll_s":0.4, "returncode":p.returncode}, indent=2) + "\n")
sys.exit(p.returncode)
