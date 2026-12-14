#!/usr/bin/env python
"""Compare a re-computed output with its archived copy: JSON (numbers within a relative tolerance, other values
exactly), NPZ (arrays with numpy.allclose, non-numeric arrays exactly) or any other file (bytes).
Usage: python code/tools/compare_outputs.py <archived> <recomputed> [--rtol 1e-9] [--atol 1e-12] [--label NAME]
       [--ignore REGEX]  (JSON keys skipped in the comparison; default: wall-clock times, dates, versions, paths)
Prints one line PASS/FAIL with the largest relative difference; exit code 1 on FAIL. Differences between two text
values (free-text notes, messages) are counted separately and do not make the comparison fail."""
import json, sys
import numpy as np

args = [a for a in sys.argv[1:]]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
RTOL, ATOL, LABEL = opt("--rtol", 1e-9), opt("--atol", 1e-12), opt("--label", "")
import re
IGN = re.compile(opt("--ignore", r"(?i)(time|utc|elapsed|duration|czas|wall|version|wersj|date|host|path)"))
pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
A, B = pos[0], pos[1]
diffs, maxrel, textdiffs = [], [0.0], []


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def walk(a, b, p=""):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append((p, "keys", sorted(set(a) ^ set(b))[:5]))
        for k in set(a) & set(b):
            if not IGN.search(str(k)):
                walk(a[k], b[k], f"{p}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((p, "len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{p}[{i}]")
    elif num(a) and num(b):
        d = abs(a - b); r = d / max(abs(a), abs(b), 1e-300)
        if d > 0:
            maxrel[0] = max(maxrel[0], r)
        if d > ATOL + RTOL * max(abs(a), abs(b)):
            diffs.append((p, a, b))
    elif isinstance(a, str) and isinstance(b, str):
        if a != b:
            textdiffs.append(p)
    elif a != b:
        diffs.append((p, a, b))


if A.endswith(".json"):
    walk(json.load(open(A)), json.load(open(B)))
elif A.endswith(".npz"):
    a, b = np.load(A, allow_pickle=True), np.load(B, allow_pickle=True)
    if set(a.files) != set(b.files):
        diffs.append(("", "keys", sorted(set(a.files) ^ set(b.files))))
    for k in set(a.files) & set(b.files):
        x, y = a[k], b[k]
        if x.shape != y.shape:
            diffs.append((k, "shape", x.shape, y.shape)); continue
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            if x.size:
                d = np.abs(x - y); den = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-300)
                fin = np.isfinite(d)
                if fin.any() and d[fin].max() > 0:
                    maxrel[0] = max(maxrel[0], float((d[fin] / den[fin]).max()))
                if not np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True):
                    diffs.append((k, "values"))
        elif not np.array_equal(x, y):
            textdiffs.append(k)
else:
    if open(A, "rb").read() != open(B, "rb").read():
        diffs.append(("", "bytes differ"))
status = "PASS" if not diffs else "FAIL"
print(f"{status} {LABEL or B}: {len(diffs)} differences beyond rtol {RTOL:g}/atol {ATOL:g}; max relative difference "
      f"{maxrel[0]:.1e}" + (f"; {len(textdiffs)} text values differ" if textdiffs else ""))
for x in diffs[:10]:
    print("     ", x)
sys.exit(0 if not diffs else 1)
