import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
import time

import numpy as np

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from shor_classical import powers_of_a

RESULTS_CSV = "task3_results.csv"
MODES = ["standard", "sc_dynamic", "sc_segmented"]
FIELDS = ["mode", "n", "N", "p", "q", "qubits", "status", "a", "r", "factors", "attempts",
          "shots", "time_total_s", "time_sim_s", "peak_rss_MiB", "predicted_MiB", "note"]
MiB = 2 ** 20


def is_prime(p):
    if p < 2:
        return False
    i = 2
    while i * i <= p:
        if p % i == 0:
            return False
        i += 1
    return True


def pick_semiprime(n):
    best = None
    for N in range(2 ** (n - 1) + 1, 2 ** n, 2):
        for p in range(3, int(N ** 0.5) + 1, 2):
            if N % p == 0:
                q = N // p
                if q != p and is_prime(p) and is_prime(q):
                    if best is None or (p, N) > (best[1], best[0]):
                        best = (N, p, q)
                break
    return best


def total_ram_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    except Exception:
        return 16 * 2 ** 30


def predicted_bytes(mode, n):
    base = 300 * MiB
    mat = 16 * 4 ** (n + 1)
    if mode == "standard":
        return base + 1.3 * 16 * 2 ** (3 * n) + 2 * (2 * n) * mat
    if mode == "sc_dynamic":
        return base + 3 * (2 * n) * mat
    return base + 4 * mat


def qubits_of(mode, n):
    return 3 * n if mode == "standard" else n + 1


def peak_rss_mib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / MiB if sys.platform == "darwin" else r / 1024


def fast_cmult_gate(c, N, n):
    from qiskit.circuit.library import UnitaryGate
    D = 2 ** n
    y = np.arange(D)
    y_new = np.where(y < N, (c * y) % N, y)
    U = np.zeros((2 * D, 2 * D), dtype=complex)
    U[2 * y, 2 * y] = 1
    U[1 + 2 * y_new, 1 + 2 * y] = 1
    try:
        return UnitaryGate(U, label=f"U_{c}", check_input=False)
    except TypeError:
        return UnitaryGate(U, label=f"U_{c}")


def run_sc_segmented(N, a, kmax, shots, seed):
    sim = AerSimulator(method="statevector")
    n = math.ceil(math.log2(N))
    m = 2 * n
    nq = n + 1
    cs = powers_of_a(a, N, m)
    init = np.zeros(2 ** nq, dtype=complex)
    init[2 * 1] = 1
    states = [init.copy() for _ in range(shots)]
    bits = [[] for _ in range(shots)]
    t_sim = 0.0
    for j in range(m):
        k = m - 1 - j
        gate = fast_cmult_gate(cs[k], N, n) if cs[k] != 1 else None
        for s in range(shots):
            phi = -sum(math.pi / 2 ** (j - l) for l in range(j)
                       if bits[s][l] and (kmax is None or j - l <= kmax))
            qc = QuantumCircuit(nq, 1)
            qc.set_statevector(states[s])
            qc.h(0)
            if gate is not None:
                qc.append(gate, list(range(nq)))
            if phi:
                qc.p(phi, 0)
            qc.h(0)
            qc.measure(0, 0)
            qc.reset(0)
            qc.save_statevector()
            t0 = time.perf_counter()
            res = sim.run(qc, shots=1, seed_simulator=seed + 1000 * j + s).result()
            t_sim += time.perf_counter() - t0
            bits[s].append(int(next(iter(res.get_counts()))))
            states[s] = np.asarray(res.get_statevector())
        del gate
    counts = {}
    for b in bits:
        x = sum(v << i for i, v in enumerate(b))
        counts[x] = counts.get(x, 0) + 1
    return counts, t_sim


def worker(mode, n, budget):
    from shor_classical import recover_order, analyse_order
    N, p, q = pick_semiprime(n)
    m = 2 * n
    kmax = math.ceil(math.log2(m)) + 2
    shots = {"standard": 64, "sc_dynamic": 16, "sc_segmented": 4}[mode]
    rng = np.random.default_rng(1000 + n)
    t_start = time.perf_counter()
    deadline = t_start + 0.95 * budget
    attempts, sim_total, a, r, msg, lucky = 0, 0.0, None, None, "", 0

    while time.perf_counter() < deadline:
        a = int(rng.integers(2, N - 1))
        if math.gcd(a, N) > 1:
            lucky += 1
            continue
        attempts += 1
        if mode == "standard":
            from shor_task1 import order_finding_circuit
            from shor_task2 import run_aer
            qc, _, _ = order_finding_circuit(N, a)
            counts, _, tsim = run_aer(qc, shots=shots, seed=attempts)
        elif mode == "sc_dynamic":
            from shor_task2 import semiclassical_circuit, run_aer, _U_CACHE
            _U_CACHE.clear()
            qc, _, _ = semiclassical_circuit(N, a, kmax=kmax)
            counts, _, tsim = run_aer(qc, shots=shots, seed=attempts)
        else:
            counts, tsim = run_sc_segmented(N, a, None, shots, seed=attempts)
        sim_total += tsim
        r, _ = recover_order(counts, m, N, a)
        msg = analyse_order(N, a, r)
        print(f"   [{mode} n={n} N={N}] attempt {attempts}: a={a}, r={r}: {msg}", flush=True)
        if msg.startswith("SUCCESS"):
            break

    ok = msg.startswith("SUCCESS")
    factors = msg.split("->")[-1].strip() if ok else ""
    out = dict(mode=mode, n=n, N=N, p=p, q=q, qubits=qubits_of(mode, n),
               status="success" if ok else "timeout", a=a, r=r, factors=factors,
               attempts=attempts, shots=attempts * shots,
               time_total_s=round(time.perf_counter() - t_start, 3),
               time_sim_s=round(sim_total, 3), peak_rss_MiB=round(peak_rss_mib(), 1),
               predicted_MiB=round(predicted_bytes(mode, n) / MiB, 1),
               note={"sc_dynamic": f"AQFT kmax={kmax}", "sc_segmented": "merged corrections",
                     "standard": "exact QFT"}[mode] + (f"; {lucky} lucky gcd" if lucky else ""))
    print("RESULT " + json.dumps(out), flush=True)


def append_row(row):
    new = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def load_rows():
    if not os.path.exists(RESULTS_CSV):
        return []
    with open(RESULTS_CSV) as f:
        return list(csv.DictReader(f))


def scan(modes, nmin, nmax, timeout, resume):
    ram = total_ram_bytes()
    print(f"RAM = {ram / 2 ** 30:.1f} GiB, time limit per run = {timeout} s, "
          f"memory guard = 70% of RAM\n")
    if not resume and os.path.exists(RESULTS_CSV):
        os.remove(RESULTS_CSV)
    done = {(r["mode"], int(r["n"])) for r in load_rows()}
    stopped = {m: False for m in modes}
    for n in range(nmin, nmax + 1):
        N, p, q = pick_semiprime(n)
        for mode in modes:
            if stopped[mode] or (mode, n) in done:
                continue
            pred = predicted_bytes(mode, n)
            base = dict(mode=mode, n=n, N=N, p=p, q=q, qubits=qubits_of(mode, n),
                        predicted_MiB=round(pred / MiB, 1))
            if pred > 0.7 * ram:
                row = dict(base, status="no_memory",
                           note=f"needs ~{pred / 2 ** 30:.1f} GiB > 70% RAM")
                print(f"-- {mode:12s} n={n:2d} N={N:6d}: SKIPPED, {row['note']}")
                append_row(row)
                stopped[mode] = True
                continue
            print(f"-- {mode:12s} n={n:2d} N={N:6d} ({qubits_of(mode, n)} qubits, "
                  f"predicted {pred / 2 ** 30:.2f} GiB) ...", flush=True)
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), "--worker", mode, str(n),
                     str(timeout)], capture_output=True, text=True, timeout=timeout)
                lines = proc.stdout.splitlines()
                for ln in lines:
                    if not ln.startswith("RESULT"):
                        print(ln)
                res = [ln for ln in lines if ln.startswith("RESULT ")]
                if res:
                    row = json.loads(res[-1][7:])
                else:
                    tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
                    row = dict(base, status="crashed",
                               note=f"exit {proc.returncode}: {tail[0][:120]}",
                               time_total_s=round(time.perf_counter() - t0, 1))
            except subprocess.TimeoutExpired:
                row = dict(base, status="timeout", time_total_s=timeout,
                           note="killed after time limit")
            append_row(row)
            print(f"   => {row['status']}, total {row.get('time_total_s')} s, "
                  f"sim {row.get('time_sim_s', '')} s, peak RSS {row.get('peak_rss_MiB', '')} MiB"
                  f"  {row.get('factors', '')}\n", flush=True)
            if row["status"] != "success":
                stopped[mode] = True
        if all(stopped.values()):
            break


def summarize_and_plot(timeout=900):
    from matplotlib.figure import Figure
    rows = load_rows()
    if not rows:
        print("No benchmark results. Run Task 3 first.")
        return
    by_mode = {}
    for r in rows:
        by_mode.setdefault(r["mode"], {})[int(r["n"])] = r

    print("\n" + "=" * 96)
    print(f"{'mode':13s} {'n':>3s} {'N':>6s} {'qubits':>6s} {'status':>10s} {'r':>6s} "
          f"{'factors':>14s} {'total s':>9s} {'sim s':>9s} {'peak MiB':>9s}")
    for mode in MODES:
        for n in sorted(by_mode.get(mode, {})):
            r = by_mode[mode][n]
            print(f"{mode:13s} {n:3d} {r['N']:>6s} {r['qubits']:>6s} {r['status']:>10s} "
                  f"{r.get('r') or '':>6s} {r.get('factors') or '':>14s} "
                  f"{r.get('time_total_s') or '':>9s} {r.get('time_sim_s') or '':>9s} "
                  f"{r.get('peak_rss_MiB') or '':>9s}")
    print("=" * 96)
    best = {}
    for mode in MODES:
        ok = [n for n, r in by_mode.get(mode, {}).items() if r["status"] == "success"]
        if ok:
            n = max(ok)
            r = by_mode[mode][n]
            best[mode] = n
            print(f"MAX for {mode:13s}: n = {n} bits, N = {r['N']} = {r['p']} x {r['q']}, "
                  f"{r['qubits']} qubits, {float(r['time_total_s']):.1f} s")
    if "standard" in best:
        for mode in ("sc_dynamic", "sc_segmented"):
            if mode in best:
                print(f"   {mode}: +{best[mode] - best['standard']} bits compared with the "
                      f"standard 3n-qubit circuit")

    styles = {"standard": ("o-", "standard 3n qubits"),
              "sc_dynamic": ("s-", "semiclassical, one dynamic circuit"),
              "sc_segmented": ("^-", "semiclassical, segmented")}
    fig = Figure(figsize=(12, 4.5))
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    for mode, (st, lab) in styles.items():
        pts = sorted((n, r) for n, r in by_mode.get(mode, {}).items() if r["status"] == "success")
        if not pts:
            continue
        ns = [n for n, _ in pts]
        ax1.semilogy(ns, [float(r["time_total_s"]) for _, r in pts], st, label=lab)
        ax2.semilogy(ns, [float(r["peak_rss_MiB"]) for _, r in pts], st, label=lab)
        if mode in best:
            ax1.annotate(f"max n={best[mode]}", (ns[-1], float(pts[-1][1]["time_total_s"])),
                         textcoords="offset points", xytext=(5, 5), fontsize=8)
    nn = np.arange(4, max(int(r["n"]) for r in rows) + 1)
    ax2.semilogy(nn, 16 * 2.0 ** (3 * nn) / MiB, "k:", lw=1, label="statevector 3n qubits (theory)")
    ax2.semilogy(nn, 16 * 2.0 ** (nn + 1) / MiB, "k--", lw=1, label="statevector n+1 qubits (theory)")
    ax2.semilogy(nn, 16 * 4.0 ** (nn + 1) / MiB, "c-.", lw=1, label="one dense U matrix (theory)")
    ax2.axhline(total_ram_bytes() / MiB, color="red", lw=1, label="RAM of this computer")
    for ax, t in ((ax1, "Time to factor N (incl. retries), s"), (ax2, "Peak memory (RSS), MiB")):
        ax.set_xlabel("bit length n  (qubits: 3n standard, n+1 semiclassical)")
        ax.set_title(t)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    ax1.axhline(timeout, color="red", lw=1, ls="--", label=f"Time limit: {timeout} s")
    ax1.legend(fontsize=8)
    ax2.set_ylim(1e-3, 50 * total_ram_bytes() / MiB)
    fig.tight_layout()
    fig.savefig("task3_scaling.png", dpi=130)
    print("plot saved: task3_scaling.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--nmin", type=int, default=4)
    ap.add_argument("--nmax", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    if not args.plot:
        scan(args.modes, args.nmin, args.nmax, args.timeout, args.resume)
    summarize_and_plot(args.timeout)
