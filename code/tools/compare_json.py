#!/usr/bin/env python
"""Compare two JSON outputs numerically: prints the number of floats differing by more than 1e-9 (relative) and the max relative difference.
Usage: python code/tools/compare_json.py archived.json rerun.json"""
import json, sys, math
def walk(a, b, p=""):
    out = []
    if isinstance(a, dict):
        if set(a) != set(b): out.append((p, "keys differ", sorted(set(a) ^ set(b))[:5]))
        for k in set(a) & set(b): out += walk(a[k], b[k], p + "/" + str(k))
    elif isinstance(a, list):
        if len(a) != len(b): out.append((p, "len", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)): out += walk(x, y, f"{p}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))): out.append((p, a, b))
        else:
            d = abs(a - b); r = d / max(abs(a), abs(b), 1e-300)
            if r > 1e-9 and d > 1e-12: out.append((p, a, b))
            walk.maxrel = max(walk.maxrel, r if d > 0 else 0)
    elif a != b: out.append((p, a, b))
    return out
walk.maxrel = 0.0
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
o = walk(a, b)
print(f"{len(o)} differences beyond rel 1e-9; max relative difference of floats {walk.maxrel:.1e}")
for x in o[:15]: print("  ", x)
