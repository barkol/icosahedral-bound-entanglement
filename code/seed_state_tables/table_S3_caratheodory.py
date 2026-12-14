"""SI table S3 (Caratheodory distances) recomputed from scratch with the protocol stated in SI section S1.6.

d_F(rho) = min over sigma = sum_k p_k |a_k b_k><a_k b_k| of ||rho - sigma||_F (local optimisation: an UPPER bound
on the distance to the separable set). Parametrisation as in bin/certify_torch.py: unconstrained complex vectors
(normalised), weights = softmax(w). Adam with cosine annealing; per K three phases: 50 random restarts x 2000 steps
(lr 0.01), 50 restarts from the best point x 3000 steps (lr 0.003); then a polish with the largest K
(50 restarts x 5000 steps, lr 0.001). This is find_closest_separable_torch() of bin/certify_torch.py with
n_restarts = 100, batch_size = 50; the only change is a vectorised (mathematically identical) construction of the
batch of sigma (einsum instead of a Python loop over k), float64/complex128 on the CPU.
Runs: each seed state separately for K in {10, 20, 40, 81} and jointly (K_values = [10, 20, 40, 81]);
separable test states (mixtures of k = 2, 3, 5, 8, 10, 20 random product states, rng 42, K = [k, k+3, min(2k, 20)]
as in certify_torch.py); chessboard states with mn = ab; noisy Horodecki (a = 0.5, 0.9; eps = 0..0.3).
Checkpoint: table_S3_ckpt.json after every run (resume skips finished runs). Output: table_S3_caratheodory.json.
Usage: python table_S3_caratheodory.py --code <code directory of the repository> [--procs 18]"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--code", required=True); ap.add_argument("--procs", type=int, default=18)
ap.add_argument("--smoke", action="store_true")
A = ap.parse_args()
TU = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(TU, "table_S3_ckpt.json" if not A.smoke else "table_S3_smoke_ckpt.json")
sys.path.insert(0, os.path.abspath(A.code)); sys.path.insert(0, os.path.join(os.path.abspath(A.code), "classifier_dataset"))
from grobner_negativity_chirality_common import state_generators as sgen
import common as W

D_A = D_B = 3; D = 9
STEPS = (2000, 3000, 5000) if not A.smoke else (40, 40, 40)


def runs():
    R = {}
    seeds = {"Tiles": sgen.tiles_3x3_be_state(), "Pyramid": W.pyramid(),
             "Chess(2,3,1,2,1,3)": sgen.chessboard_3x3(2 + 0j, 3 + 0j, 1 + 0j, 2 + 0j, 1 + 0j, 3 + 0j),
             "Chess(3,1,2,1,2,1)": sgen.chessboard_3x3(3 + 0j, 1 + 0j, 2 + 0j, 1 + 0j, 2 + 0j, 1 + 0j),
             "Horodecki a=0.5": sgen.horodecki_3x3(0.5), "Horodecki a=0.9": sgen.horodecki_3x3(0.9)}
    for nm, r in seeds.items():
        for K in (10, 20, 40, 81):
            R[f"{nm}|K={K}"] = (r, [K], 11 + K)
        R[f"{nm}|K=10,20,40,81"] = (r, [10, 20, 40, 81], 7)
    rng = np.random.default_rng(42)
    for k in (2, 3, 5, 8, 10, 20):
        rho = np.zeros((D, D), complex)
        for wi in rng.dirichlet(np.ones(k)):
            a = rng.standard_normal(3) + 1j * rng.standard_normal(3); a /= np.linalg.norm(a)
            b = rng.standard_normal(3) + 1j * rng.standard_normal(3); b /= np.linalg.norm(b)
            v = np.kron(a, b); rho += wi * np.outer(v, v.conj())
        R[f"SEP k={k}"] = (rho, [k, k + 3, min(2 * k, 20)], 100 + k)
        R[f"SEP k={k}|K=10,20,40,81"] = (rho, [10, 20, 40, 81], 150 + k)   # protocol BE settings (SI: K z {10,20,40,81})
    for p in ((1, 1, 2, 1, 1, 1), (2, 1, 1, 3, 1, 2), (1, 2, 2, 1, 2, 1)):   # mn = ab: separable by construction
        assert p[4] * p[5] == p[0] * p[1]
        R[f"Chess{p} mn=ab"] = (sgen.chessboard_3x3(*[x + 0j for x in p]), [10, 20], 200 + sum(p))
        R[f"Chess{p} mn=ab|K=10,20,40,81"] = (sgen.chessboard_3x3(*[x + 0j for x in p]), [10, 20, 40, 81], 250 + sum(p))
    for a in (0.5, 0.9):
        for e in (0.0, 0.025, 0.05, 0.075, 0.10, 0.20, 0.30):
            R[f"Horodecki a={a} eps={e}"] = ((1 - e) * sgen.horodecki_3x3(a) + e * np.eye(D) / D, [10, 20], 300 + int(1000 * e) + int(10 * a))
    if A.smoke:
        R = {k: v for k, v in R.items() if k in ("Tiles|K=10", "SEP k=3", "Horodecki a=0.5|K=10")}
    return R


def zadanie(arg):
    name, rho, Ks, seed = arg
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed)
    DT = torch.float64

    def build(vA, vB, rw):
        w = torch.softmax(rw, dim=-1)
        a = torch.complex(vA[..., :D_A], vA[..., D_A:]); a = a / torch.linalg.norm(a, dim=-1, keepdim=True).clamp(min=1e-15)
        b = torch.complex(vB[..., :D_B], vB[..., D_B:]); b = b / torch.linalg.norm(b, dim=-1, keepdim=True).clamp(min=1e-15)
        psi = (a[..., :, None] * b[..., None, :]).reshape(*a.shape[:-1], D)            # (R, K, d)
        return torch.einsum("rk,rki,rkj->rij", w.to(psi.dtype), psi, psi.conj())

    def batch(rt, K, R, n, lr, init=None):
        if init is not None:
            vA = init[0][None].repeat(R, 1, 1) + 0.02 * torch.randn(R, K, 2 * D_A, dtype=DT)
            vB = init[1][None].repeat(R, 1, 1) + 0.02 * torch.randn(R, K, 2 * D_B, dtype=DT)
            rw = init[2][None].repeat(R, 1) + 0.02 * torch.randn(R, K, dtype=DT)
        else:
            vA = 0.5 * torch.randn(R, K, 2 * D_A, dtype=DT); vB = 0.5 * torch.randn(R, K, 2 * D_B, dtype=DT); rw = torch.zeros(R, K, dtype=DT)
        for t in (vA, vB, rw): t.requires_grad_(True)
        opt = torch.optim.Adam([vA, vB, rw], lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n, eta_min=lr * 0.001)
        for _ in range(n):
            opt.zero_grad(); df = rt[None] - build(vA, vB, rw)
            torch.real(torch.einsum("rij,rij->r", df, df.conj())).sum().backward(); opt.step(); sch.step()
        with torch.no_grad():
            df = rt[None] - build(vA, vB, rw); d = torch.sqrt(torch.real(torch.einsum("rij,rij->r", df, df.conj())).clamp(min=0))
            i = int(torch.argmin(d))
        return float(d[i]), vA[i].detach(), vB[i].detach(), rw[i].detach()

    t0 = time.time(); rt = torch.tensor(rho, dtype=torch.complex128)
    best = (np.inf, None, None, None, None); hist = []
    for K in Ks:
        d1, *p1 = batch(rt, K, 50, STEPS[0], 0.01)
        if d1 < best[0]: best = (d1, *p1, K)
        if best[0] < 1e-6: hist.append([K, d1, None]); break
        init = (best[1][:K], best[2][:K], best[3][:K]) if best[4] >= K else None
        d2, *p2 = batch(rt, K, 50, STEPS[1], 0.003, init)
        if d2 < best[0]: best = (d2, *p2, K)
        hist.append([K, d1, d2])
        if best[0] < 1e-6: break
    d3 = None; Kf = max(Ks)
    if best[0] > 1e-5 and best[1] is not None:
        vA, vB, rw, Kb = best[1], best[2], best[3], best[4]
        if Kb < Kf:
            vA = torch.cat([vA, 0.1 * torch.randn(Kf - Kb, 2 * D_A, dtype=DT)]); vB = torch.cat([vB, 0.1 * torch.randn(Kf - Kb, 2 * D_B, dtype=DT)])
            rw = torch.cat([rw, torch.full((Kf - Kb,), -5.0, dtype=DT)])
        d3, *_ = batch(rt, Kf, 50, STEPS[2], 0.001, (vA, vB, rw))
        best = (min(best[0], d3),) + best[1:]
    ev = np.linalg.eigvalsh(rho)
    return name, dict(d_F=best[0], phases=hist, polish=d3, K_values=Ks, rank=int((ev > 1e-8).sum()), seed=seed,
                      sec=round(time.time() - t0, 1), torch=torch.__version__)


if __name__ == "__main__":
    ck = json.load(open(CK)) if os.path.exists(CK) else {}
    todo = [(k, r, Ks, s) for k, (r, Ks, s) in runs().items() if k not in ck]
    print(f"runs to do: {len(todo)} (done {len(ck)})", flush=True)
    with Pool(A.procs) as p:
        for name, res in p.imap_unordered(zadanie, todo):
            ck[name] = res; json.dump(ck, open(CK + ".tmp", "w"), indent=1); os.replace(CK + ".tmp", CK)
            print(time.strftime("%H:%M:%S"), name, f"d_F = {res['d_F']:.6f} ({res['sec']} s)", flush=True)
    if not A.smoke:
        json.dump(ck, open(os.path.join(TU, "table_S3_caratheodory.json"), "w"), indent=1)
    print("=== tab_S3 done ===", flush=True)
