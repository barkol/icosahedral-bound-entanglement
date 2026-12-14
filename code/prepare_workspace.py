#!/usr/bin/env python
"""Copy the data files from data/ into the code/ workspace, at the paths where the scripts expect them.

Each module in code/ reads its inputs from (and writes its outputs into) its own directory, and some modules read
the directories of other modules (located relative to the script). The canonical copy of every data file is in
data/; code/workspace_map.tsv lists  <path under data/> TAB <path under code/>  for every file that the scripts read.
Run once before any reproduction command (reproduce.sh does this):

    python code/prepare_workspace.py

Existing identical files are skipped. A file in code/ that differs from its archived copy (because an analysis was
re-run) is reported and kept, unless --force is given, which restores the archived copy.
"""
import filecmp, shutil, sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
force = "--force" in sys.argv
n_copy = n_same = n_diff = 0
for line in (CODE / "workspace_map.tsv").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    src_rel, dst_rel = line.split("\t")
    src, dst = ROOT / "data" / src_rel, CODE / dst_rel
    if not src.exists():
        sys.exit(f"ERROR: missing data file data/{src_rel}")
    if dst.exists():
        if filecmp.cmp(src, dst, shallow=False):
            n_same += 1
            continue
        if not force:
            print(f"  differs (kept; use --force to restore the archived copy): code/{dst_rel}")
            n_diff += 1
            continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    n_copy += 1
print(f"prepare_workspace: copied {n_copy}, already present {n_same}, differing kept {n_diff}")
