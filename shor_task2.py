import csv
import math
import time
from collections import Counter

import numpy as np
from matplotlib.figure import Figure

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from shor_classical import powers_of_a, recover_order, analyse_order, order_candidates_from_x
from shor_task1 import order_finding_circuit, controlled_mod_mult

SIM = AerSimulator(method="statevector")
BASIS = ["rz", "sx", "x", "cx"]
TWO_QUBIT = ("cx", "cz", "ecr")


_U_CACHE, _U_SYNTH_CACHE = {}, {}


def cmult_gate(c, N, n):
    key = (c, N, n)
    if key not in _U_CACHE:
        _U_CACHE[key] = controlled_mod_mult(c, N, n)
    return _U_CACHE[key]


def cmult_gate_synth(c, N, n):
    key = (c, N, n)
    if key not in _U_SYNTH_CACHE:
        tmp = QuantumCircuit(n + 1)
        tmp.append(cmult_gate(c, N, n), range(n + 1))
        circ = transpile(tmp, basis_gates=BASIS, optimization_level=1)
        g = circ.to_gate(label=f"U_{c}")
        _U_SYNTH_CACHE[key] = (g, circ.count_ops().get("cx", 0))

    return _U_SYNTH_CACHE[key][0]


def u_gate(c, N, n, synth):
    return cmult_gate_synth(c, N, n) if synth else cmult_gate(c, N, n)


def aqft_circuit(m, kmax=None, inverse=True):
    qc = QuantumCircuit(m, name="IQFT" if kmax is None else f"IAQFT{kmax}")
    for j in reversed(range(m)):
        qc.h(j)
        for k in reversed(range(j)):
            d = j - k
            if kmax is None or d <= kmax:
                qc.cp(math.pi / 2 ** d, j, k)
    for i in range(m // 2):
        qc.swap(i, m - 1 - i)
    return qc.inverse() if inverse else qc


def standard_circuit(N, a, kmax=None, measure=True, synth=False):
    n = math.ceil(math.log2(N))
    m = 2 * n
    cnt, wrk = QuantumRegister(m, "cnt"), QuantumRegister(n, "wrk")
    qc = QuantumCircuit(cnt, wrk)
    qc.h(cnt)
    qc.x(wrk[0])
    for k, c in enumerate(powers_of_a(a, N, m)):
        qc.append(u_gate(c, N, n, synth), [cnt[k], *wrk])
    qc.compose(aqft_circuit(m, kmax), qubits=list(cnt), inplace=True)
    if measure:
        creg = ClassicalRegister(m, "c")
        qc.add_register(creg)
        qc.measure(cnt, creg)
    return qc, n, m


def semiclassical_circuit(N, a, kmax=None, synth=False):
    n = math.ceil(math.log2(N))
    m = 2 * n
    ctrl, wrk = QuantumRegister(1, "ctrl"), QuantumRegister(n, "wrk")
    c = ClassicalRegister(m, "c")
    qc = QuantumCircuit(ctrl, wrk, c)
    qc.x(wrk[0])
    cs = powers_of_a(a, N, m)
    for j in range(m):
        k = m - 1 - j
        if j > 0:
            qc.reset(ctrl[0])
        qc.h(ctrl[0])
        if cs[k] != 1:
            qc.append(u_gate(cs[k], N, n, synth), [ctrl[0], *wrk])
        for l in range(j):
            d = j - l
            if kmax is not None and d > kmax:
                continue
            with qc.if_test((c[l], 1)):
                qc.p(-math.pi / 2 ** d, ctrl[0])
        qc.h(ctrl[0])
        qc.measure(ctrl[0], c[j])
    return qc, n, m


def run_aer(qc, shots=2048, seed=7):
    t0 = time.perf_counter()
    tqc = transpile(qc, SIM, optimization_level=0)
    t1 = time.perf_counter()
    res = SIM.run(tqc, shots=shots, seed_simulator=seed).result()
    t2 = time.perf_counter()
    counts = {int(k.replace(" ", ""), 2): v for k, v in res.get_counts().items()}
    return counts, t1 - t0, t2 - t1


def count_ops_deep(qc):
    cnt = Counter()
    for inst in qc.data:
        op = inst.operation
        blocks = getattr(op, "blocks", None)
        if blocks:
            cnt[op.name] += 1
            for b in blocks:
                cnt.update(count_ops_deep(b))
        else:
            cnt[op.name] += 1
    return cnt


def basis_metrics(qc_synth):
    t0 = time.perf_counter()
    tqc = transpile(qc_synth, basis_gates=BASIS + ["measure", "reset", "if_else"], optimization_level=0)
    ops = count_ops_deep(tqc)
    non_gates = {"measure", "reset", "barrier", "if_else"}
    return dict(
        qubits=tqc.num_qubits,
        gates=sum(v for k, v in ops.items() if k not in non_gates),
        two_q=sum(ops.get(g, 0) for g in TWO_QUBIT),
        depth=tqc.depth(),
        measures=ops.get("measure", 0),
        resets=ops.get("reset", 0),
        cond=ops.get("if_else", 0),
        decompose_time=time.perf_counter() - t0,
    )


def u_part_cx(N, a):
    n = math.ceil(math.log2(N))
    return sum(_U_SYNTH_CACHE[(c, N, n)][1] for c in powers_of_a(a, N, 2 * n)
               if (c, N, n) in _U_SYNTH_CACHE)


def aqft_study(N, a, shots=2000, tol=0.99):
    qc3, n, m = order_finding_circuit(N, a, stage=3)
    sv3 = Statevector(qc3)
    cnt_q = list(range(m))
    p_exact = sv3.evolve(aqft_circuit(m, None), qargs=cnt_q).probabilities(qargs=cnt_q)

    top = {int(x): 1 for x in np.argsort(-p_exact)[:64]}
    r_ref, _ = recover_order({x: p_exact[x] for x in top}, m, N, a, max_tries=64)
    if r_ref is None:
        raise RuntimeError("Reference order was not recovered from exact QFT")
    good = np.array([order_candidates_from_x(x, m, N, a)[0] == r_ref for x in range(2 ** m)])
    peaks = np.argsort(-p_exact)[:r_ref]
    P_ref = p_exact[good].sum()
    print(f"\nAQFT study  N={N}, a={a}, m={m}, reference r={r_ref}, "
          f"exact P_success (k_max = m-1) = {P_ref:.4f}")
    print(" k_max | CP kept | P_success | P on r peaks | argmax ok | semiclassical: success/shots, sim time")
    rows, kmin = [], None
    for kmax in range(1, m):
        p = sv3.evolve(aqft_circuit(m, kmax), qargs=cnt_q).probabilities(qargs=cnt_q)
        Ps, Pp = p[good].sum(), p[peaks].sum()
        argmax_ok = set(np.argsort(-p)[:r_ref]) == set(peaks)
        n_cp = sum(1 for j in range(m) for k in range(j) if j - k <= kmax)
        qc_sc, _, _ = semiclassical_circuit(N, a, kmax=kmax)
        counts, _, tsim = run_aer(qc_sc, shots=shots, seed=11)
        emp = sum(v for x, v in counts.items() if good[x]) / shots
        rows.append((kmax, n_cp, Ps, Pp, argmax_ok, emp, tsim))
        print(f" {kmax:5d} | {n_cp:7d} | {Ps:9.4f} | {Pp:12.4f} | {str(argmax_ok):9s} | "
              f"{emp:.4f}, {tsim:.2f} s")
        if kmin is None and Ps >= tol * P_ref and argmax_ok:
            kmin = kmax
    print(f"Minimum k_max with matching peaks and P_success >= {tol:.0%} of exact: k_max = {kmin}   "
          f"(theory: k_max ~ log2(m) + 2 = {math.log2(m) + 2:.1f})")

    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot()
    ks = [r[0] for r in rows]
    ax.plot(ks, [r[2] for r in rows], "o-", label="exact P_success (statevector)")
    ax.plot(ks, [r[5] for r in rows], "s--", label=f"semiclassical, Aer ({shots} shots)")
    ax.axhline(P_ref, color="gray", ls=":", label="exact QFT")
    if kmin is not None:
        ax.axvline(kmin, color="red", ls=":", label=f"k_max min = {kmin}")
    ax.set_xlabel("k_max"); ax.set_ylabel("P(single shot gives r)")
    ax.set_title(f"AQFT threshold study, N={N}, a={a}, r={r_ref}")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"aqft_study_N{N}_a{a}.png", dpi=130)
    print(f"   plot saved: aqft_study_N{N}_a{a}.png")
    return kmin, rows


def comparison_table(N, a, kmax, shots=2048):
    n = math.ceil(math.log2(N)); m = 2 * n
    print(f"\nComparison table  N={N}, a={a}, n={n}, m={m}, AQFT k_max={kmax}")
    print("   synthesising modular multiplications into", BASIS, "(done once, cached) ...")
    variants = [
        ("1 original (Task 1, QFT)",
         lambda s: (order_finding_circuit(N, a)[0] if not s
                    else standard_circuit(N, a, None, synth=True)[0])),
        (f"2 original + AQFT(k={kmax})", lambda s: standard_circuit(N, a, kmax, synth=s)[0]),
        ("3 semiclassical, 1 ctrl qubit", lambda s: semiclassical_circuit(N, a, None, synth=s)[0]),
        (f"4 semiclassical + AQFT(k={kmax})", lambda s: semiclassical_circuit(N, a, kmax, synth=s)[0]),
    ]
    rows = []
    for name, build in variants:
        met = basis_metrics(build(True))
        counts, ttr, tsim = run_aer(build(False), shots=shots)
        r, _ = recover_order(counts, m, N, a)
        mem = 16 * 2 ** met["qubits"]
        rows.append(dict(variant=name, **met, cx_outside_U=met["two_q"] - u_part_cx(N, a),
                         sv_memory_MiB=mem / 2 ** 20, sim_time_s=tsim, transpile_s=ttr, r=r))
        print(f"done: {name}")

    hdr = ["variant", "qubits", "gates", "two_q", "cx_outside_U", "depth",
           "measures", "resets", "cond", "sv_memory_MiB", "transpile_s", "sim_time_s", "r"]
    print("\n" + " | ".join(f"{h:>12s}" if h != "variant" else f"{h:32s}" for h in hdr))
    for r_ in rows:
        cells = []
        for h in hdr:
            v = r_[h]
            if h == "variant":
                cells.append(f"{v:32s}")
            elif isinstance(v, float):
                cells.append(f"{v:12.3f}")
            else:
                cells.append(f"{str(v):>12s}")
        print(" | ".join(cells))
    with open(f"task2_comparison_N{N}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows([{h: r_[h] for h in hdr} for r_ in rows])
    print(f"table saved: task2_comparison_N{N}.csv")
    print("two_q = CX/CZ/ECR after decomposition; cx_outside_U = CX of the Fourier part "
          "(U blocks are identical in all variants)")
    return rows


def factor_semiclassical(N, kmax=None, shots=32, seed=2026, max_attempts=8):
    n = math.ceil(math.log2(N)); m = 2 * n
    print("\n" + "=" * 78)
    print(f"N = {N}: n = {n}, m = {m}")
    print(f"standard circuit: {3 * n} qubits, statevector {16 * 2 ** (3 * n) / 2 ** 30:.3f} GiB")
    print(f"semiclassical: {n + 1} qubits, statevector {16 * 2 ** (n + 1) / 2 ** 10:.1f} KiB")
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_attempts + 1):
        a = int(rng.integers(2, N - 1))
        g = math.gcd(a, N)
        if g > 1:
            print(f"a = {a}: gcd(a, N) = {g} (lucky classical factor) - pick another a "
                  f"to demonstrate the quantum part")
            continue
        t0 = time.perf_counter()
        qc, _, _ = semiclassical_circuit(N, a, kmax=kmax)
        tb = time.perf_counter() - t0
        counts, ttr, tsim = run_aer(qc, shots=shots, seed=attempt)
        r, log = recover_order(counts, m, N, a)
        msg = analyse_order(N, a, r)
        print(f"   attempt {attempt}: a = {a}, build {tb:.1f} s, transpile {ttr:.1f} s, "
              f"simulation {tsim:.1f} s ({shots} shots)")
        print("\n".join("      " + s for s in log[:6]))
        print(f"      r = {r}: {msg}")
        if msg.startswith("SUCCESS"):
            return a, r
    return None
