"""Staggered XY4 dynamical decoupling in the idle windows of ISA circuits (bipartite colouring of the coupling
graph; DD only in windows of at least 256 ns between two instructions of an active qubit), with the checks of the
schedule. Used by plan.py of the two-copy job and of the null control and by the feasibility study."""
from __future__ import annotations
import argparse
import collections
import copy
import datetime as dt
import hashlib
import io
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit, qpy  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402
from qiskit.circuit.library import XGate, YGate  # noqa: E402
from qiskit.converters import circuit_to_dag  # noqa: E402
from qiskit.transpiler import PassManager  # noqa: E402
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay  # noqa: E402
SPACING = {0: [1 / 8, 1 / 4, 1 / 4, 1 / 4, 1 / 8], 1: [0.0, 1 / 4, 1 / 4, 1 / 4, 1 / 4]}
TAU_MIN_DT = 64               # DD only in idle windows >= 256 ns (4 pulses of 32 ns + >= 128 ns free)
def active_qubits(qc):
    return sorted({qc.find_bit(q).index for ins in qc.data if ins.operation.name not in ("barrier", "delay")
                   for q in ins.qubits})


def bipartite_colours(target):
    adj = collections.defaultdict(set)
    for qs in target["cz"]:
        a, b = qs
        adj[a].add(b); adj[b].add(a)
    col = {}
    for s in range(target.num_qubits):
        if s in col:
            continue
        col[s] = 0
        st = [s]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in col:
                    col[v] = 1 - col[u]; st.append(v)
                elif col[v] == col[u]:
                    raise SystemExit(f"ERROR: graph edge is not bipartite ({u},{v})")
    return col


def durations(target):
    d = target.durations()
    d.update([("y", None, target["x"][(0,)].duration, "s")])
    return d


def add_dd(qcA, target, colours):
    """Arm B from arm A.
    1. qiskit ALAPScheduleAnalysis + PadDelay with the Kingston target durations: the ALAP timeline made explicit.
    2. Every delay of an ACTIVE qubit that lies strictly between two of its instructions (not the leading idle on |0>,
       not the trailing idle after its last instruction) and lasts >= TAU_MIN_DT is replaced by XY4 with the spacing of
       the qubit's colour; Y = RZ(-pi/2) X RZ(pi/2) (virtual Z, zero duration), so the block lasts exactly as long as
       the delay it replaces and no original instruction moves (checked in check_pair).
    Why not qiskit PadDynamicalDecoupling directly: it fills every window >= 128 ns, packing XY4 back to back and
    emitting 1-dt delays (Kingston min_length = 2 dt -> invalid ISA), and has no minimum-window option; see README.
    Delays on qubits the circuit does not use are dropped; the layout is copied from A."""
    act = active_qubits(qcA)
    aset = set(act)
    dur = durations(target)
    pm = PassManager([ALAPScheduleAnalysis(dur), PadDelay(durations=dur)])
    S = pm.run(qcA)
    xd = int(round(target["x"][(act[0],)].duration / target.dt))
    for q in act:
        if int(round(target["x"][(q,)].duration / target.dt)) != xd:
            raise SystemExit("ERROR: different X times on qubits")
    # position of first / last non-delay instruction per qubit
    first, last = {}, {}
    for j, ins in enumerate(S.data):
        if ins.operation.name in ("delay", "barrier"):
            continue
        for qb in ins.qubits:
            q = S.find_bit(qb).index
            first.setdefault(q, j); last[q] = j
    B = QuantumCircuit(*qcA.qregs, *qcA.cregs, name=qcA.name, global_phase=S.global_phase)
    for j, ins in enumerate(S.data):
        qi = [S.find_bit(x).index for x in ins.qubits]
        ci = [S.find_bit(c).index for c in ins.clbits]
        if ins.operation.name == "delay":
            q = qi[0]
            if q not in aset:
                continue
            tau = int(ins.operation.duration)
            if ins.operation.unit != "dt":
                raise SystemExit("ERROR: delay not in dt")
            if first[q] < j < last[q] and tau >= TAU_MIN_DT:
                free = tau - 4 * xd
                sp = SPACING[colours[q]]
                d = [int(math.floor(f * free)) for f in sp]
                d[2] += free - sum(d)
                for k in range(5):
                    if 0 < d[k] < target.timing_constraints().min_length:
                        raise SystemExit("ERROR: too short delay in XY4 block")
                    if d[k]:
                        B.delay(d[k], q, unit="dt")
                    if k < 4:
                        if k % 2 == 0:
                            B.x(q)
                        else:
                            B.rz(-math.pi / 2, q); B.x(q); B.rz(math.pi / 2, q)
                continue
            if tau < target.timing_constraints().min_length:
                # natural 1-dt ALAP gap (exists implicitly in arm A too); an explicit delay(1) is not valid ISA
                # (min_length = 2); dropped -> at most a 1-dt (4 ns) shift absorbed at the next 2q gate
                continue
        B.append(ins.operation, qi, ci)
    B._layout = copy.deepcopy(qcA.layout)
    return B


def schedule_times(qc, target):
    """(name, qubits, start dt) for every instruction, ALAP with target durations."""
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target))
    pa.run(dag)
    st = pa.property_set["node_start_time"]
    out = []
    for node, t in st.items():
        nm = node.op.name
        if nm in ("delay", "barrier"):
            continue
        out.append((nm, tuple(dag.find_bit(q).index for q in node.qargs), int(t),
                    tuple(round(float(p), 12) for p in getattr(node.op, "params", []) if not hasattr(p, "parameters"))))
    return out


def measured_map(qc):
    return {qc.find_bit(i.clbits[0]).index: qc.find_bit(i.qubits[0]).index for i in qc.data if i.operation.name == "measure"}


def per_qubit_program(qc, drop_dd=False):
    """Per physical qubit: ordered list of non-delay instructions (name, qubits, params). Topological order of
    independent instructions in qc.data is irrelevant; per-qubit order is what defines the circuit."""
    out = collections.defaultdict(list)
    for i in qc.data:
        if i.operation.name in ("delay", "barrier"):
            continue
        qs = tuple(qc.find_bit(q).index for q in i.qubits)
        key = (i.operation.name, qs, tuple(round(float(p), 12) for p in i.operation.params))
        for q in qs:
            out[q].append(key)
    return out


def check_pair(A, B, target):
    """Structure, layout, timing, ISA. Raises on any failure; returns statistics."""
    if measured_map(A) != measured_map(B):
        raise AssertionError(f"{A.name}: measurement map differs")
    pa_, pb_ = per_qubit_program(A), per_qubit_program(B)
    for q in pa_:
        twoA = [k for k in pa_[q] if len(k[1]) == 2 or k[0] == "measure"]
        twoB = [k for k in pb_[q] if len(k[1]) == 2 or k[0] == "measure"]
        if twoA != twoB:
            raise AssertionError(f"{A.name}: 2q/gate order on qubit {q} differs")
        # B's program on q = A's program with complete XY4 blocks inserted between instructions
        blk = [("x", (q,), ()), ("rz", (q,), (round(-math.pi / 2, 12),)), ("x", (q,), ()), ("rz", (q,), (round(math.pi / 2, 12),))]
        blk = blk[:1] + blk[1:] + blk[:1] + blk[1:]
        seqB, j, k = pb_[q], 0, 0
        while k < len(seqB):
            if seqB[k:k + 8] == blk and pa_[q][j:j + 8] != blk:
                k += 8
            elif j < len(pa_[q]) and seqB[k] == pa_[q][j]:
                j += 1; k += 1
            else:
                raise AssertionError(f"{A.name}: on qubit {q} instruction B {seqB[k]} is neither from A nor an XY4 block")
        if j != len(pa_[q]):
            raise AssertionError(f"{A.name}: na kubicie {q} B gubi instrukcje A")
    if set(active_qubits(B)) != set(active_qubits(A)):
        raise AssertionError(f"{A.name}: other qubits active")
    la, lb = A.layout, B.layout
    if (la is None) != (lb is None) or (la is not None and (
            list(la.initial_index_layout()) != list(lb.initial_index_layout())
            or list(la.final_index_layout()) != list(lb.final_index_layout()))):
        raise AssertionError(f"{A.name}: uklad (layout) zmieniony")
    # every original instruction keeps its ALAP start time; B only ADDS x / rz
    ta = collections.Counter(schedule_times(A, target))
    tb = collections.Counter(schedule_times(B, target))
    miss = ta - tb
    if miss:
        raise AssertionError(f"{A.name}: {sum(miss.values())} A instructions shifted in time in B, e.g. {list(miss)[:3]}")
    extra = tb - ta
    names = collections.Counter()
    for k, v in extra.items():
        names[k[0]] += v
    if set(names) - {"x", "rz"}:
        raise AssertionError(f"{A.name}: B dodaje {dict(names)}")
    if names["x"] % 4 or names["rz"] != names["x"]:
        raise AssertionError(f"{A.name}: niepelne sekwencje XY4 ({dict(names)})")
    # ISA: every instruction supported on its qubits; delays integer dt >= min_length, multiple of granularity
    tc = target.timing_constraints()
    for ins in B.data:
        nm = ins.operation.name
        qi = tuple(B.find_bit(q).index for q in ins.qubits)
        if nm == "barrier":
            continue
        if nm == "delay":
            d = ins.operation.duration
            if ins.operation.unit != "dt" or int(d) != d or d < tc.min_length or d % tc.granularity:
                raise AssertionError(f"{A.name}: zle opoznienie {d} {ins.operation.unit}")
            continue
        if not target.instruction_supported(nm, qi):
            raise AssertionError(f"{A.name}: {nm} on {qi} not in target")
    return dict(n_dd_blocks=names["x"] // 4, n_x_added=names["x"])


def _busy(qc, target):
    """Per qubit: sorted (start, end, name) of every non-delay instruction, ALAP with target durations."""
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target)); pa.run(dag)
    d = durations(target)
    busy = collections.defaultdict(list)
    for node, t in pa.property_set["node_start_time"].items():
        if node.op.name in ("barrier", "delay"):
            continue
        qs = [dag.find_bit(q).index for q in node.qargs]
        du = d.get(node.op, qs) if node.op.name != "measure" else d.get("measure", qs)
        for q in qs:
            busy[q].append((int(t), int(t + du), node.op.name))
    for q in busy:
        busy[q].sort()
    return busy


def idle_coverage(A, B, target):
    """Idle gaps of arm A on active qubits (after the qubit's first instruction); a gap counts as decoupled when arm B
    places >= 1 XY4 block inside it. Returns (total idle dt, idle dt left without DD in B)."""
    ba, bb = _busy(A, target), _busy(B, target)
    tot = left = 0
    for q, iv in ba.items():
        orig = collections.Counter(iv)
        xs = sorted(t0 for (t0, t1, nm), c in (collections.Counter(bb.get(q, [])) - orig).items() if nm == "x" for _ in range(c))
        for (a0, a1, _), (b0, b1, _) in zip(iv, iv[1:]):
            g = b0 - a1
            if g <= 0:
                continue
            tot += g
            if not any(a1 <= x < b0 for x in xs):
                left += g
    return tot, left


def circuit_duration(qc, target):
    dag = circuit_to_dag(qc)
    pa = ALAPScheduleAnalysis(durations(target)); pa.run(dag)
    st = pa.property_set["node_start_time"]
    d = durations(target)
    end = 0
    for node, t in st.items():
        if node.op.name in ("barrier",):
            continue
        q0 = [dag.find_bit(q).index for q in node.qargs]
        dd = node.op.duration if node.op.name == "delay" else d.get(node.op, q0)
        end = max(end, int(t + dd))
    return end


