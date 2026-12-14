import json
L=[]
for plik,opis in (("b4_heldout.json","stopped family + MN_ + SEP_noise_ (definition e3_experiments.py)"),("b4b_only_pure.json","stopped only pure family (definition scratch/B)")):
    W=json.load(open(plik)); L.append(f"== {opis}")
    for r in ("Pyramid","Tiles","MN_Pyramid","MN_Tiles"):
        for k0 in ("C_Pyramid","C_Tiles"):
            v=[W[f"{k0}_{s}"]["rodziny"].get(r) for s in (42,0,1,2,7) if f"{k0}_{s}" in W]
            v=[x for x in v if x]
            if v: L.append(f"  {r}: zeroFP {[x[0] for x in v]} -> {min(x[0]/x[2] for x in v):.0%}-{max(x[0]/x[2] for x in v):.0%}; FPR<=0.1% {[x[1] for x in v]} -> {min(x[1]/x[2] for x in v):.0%}-{max(x[1]/x[2] for x in v):.0%} (n={v[0][2]})")
W=json.load(open("b4_heldout.json")); L.append("== stopped SEP generator (5 seeds): max fraction of marked BE")
for g in ["sep5","sepN","sepReal","sepSzum","prodMieszany","klasKorel","kulaGB","szum"]:
    a=[];b=[]
    for s in (42,0,1,2,7):
        R=W[f"B_{g}_{s}"]["rodziny"]; n=sum(x[2] for x in R.values()); a.append(sum(x[0] for x in R.values())/n); b.append(sum(x[1] for x in R.values())/n)
    L.append(f"  {g}: zeroFP max {max(a):.1%} (seeds {[round(x*100,1) for x in a]}); FPR<=0.1% max {max(b):.1%}")
print("\n".join(L)); open("b4_summary.log","w").write("\n".join(L)+"\n")
