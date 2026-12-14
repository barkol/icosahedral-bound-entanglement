import json, glob
for f in sorted(glob.glob("ckpt_*.json")):
    d = json.load(open(f)); b = max(d.items(), key=lambda kv: kv[1]["best"])
    print(f"{f:28s} n={len(d):3d} best={b[1]['best']:.5f} ({b[0]})")
