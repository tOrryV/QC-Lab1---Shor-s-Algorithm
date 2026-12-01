import math
import numpy as np

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from qiskit.primitives import StatevectorSampler
from matplotlib.figure import Figure

from shor_classical import powers_of_a, recover_order, analyse_order


try:
    from qiskit.circuit.library import QFTGate

    def iqft_gate(m_):
        g = QFTGate(m_).inverse()
        g.name = "IQFT"
        return g
except ImportError:
    from qiskit.circuit.library import QFT

    def iqft_gate(m_):
        return QFT(m_, inverse=True, do_swaps=True, name="IQFT").to_gate()


def controlled_mod_mult(c, N, n_):
    assert math.gcd(c, N) == 1
    D = 2 ** n_
    U = np.zeros((2 * D, 2 * D))
    for y in range(D):
        U[2 * y, 2 * y] = 1
        y_new = (c * y) % N if y < N else y
        U[1 + 2 * y_new, 1 + 2 * y] = 1
    return UnitaryGate(U, label=f"U_{c}")


def order_finding_circuit(N, a, stage=5):
    n_ = math.ceil(math.log2(N))
    m_ = 2 * n_
    cnt = QuantumRegister(m_, "cnt")
    wrk = QuantumRegister(n_, "wrk")
    qc_ = QuantumCircuit(cnt, wrk)
    if stage >= 2:
        qc_.h(cnt)
        qc_.x(wrk[0])
        qc_.barrier()
    if stage >= 3:
        for k, c in enumerate(powers_of_a(a, N, m_)):
            qc_.append(controlled_mod_mult(c, N, n_), [cnt[k], *wrk])
        qc_.barrier()
    if stage >= 4:
        qc_.append(iqft_gate(m_), cnt)
        qc_.barrier()
    if stage >= 5:
        creg = ClassicalRegister(m_, "c")
        qc_.add_register(creg)
        qc_.measure(cnt, creg)
    return qc_, n_, m_


def state_table(qc_, n_, m_):
    sv = Statevector(qc_).data
    return sv.reshape(2 ** n_, 2 ** m_).T


def print_state(psi, n_, m_, title, max_terms=12, tol=1e-9):
    nz = np.argwhere(np.abs(psi) > tol)
    print(f"\n{title}:  nonzero terms = {len(nz)}")
    for x, y in nz[:max_terms]:
        amp = psi[x, y]
        print(f"   ({amp.real:+.4f}{amp.imag:+.4f}j) |{x}>_{m_} |{y}>_{n_}"
              f"    |{x:0{m_}b}>|{y:0{n_}b}>")
    if len(nz) > max_terms:
        print("   ...")


def print_state3_grouped(psi, n_, m_, N, a):
    M = 2 ** m_
    print(f"\nState 3 (grouped):  1/sqrt({M}) Σ_x |x>|{a}^x mod {N}>")
    for y in range(2 ** n_):
        xs = np.nonzero(np.abs(psi[:, y]) > 1e-9)[0]
        if len(xs):
            print(f"   y = {y:>3}:  x ∈ {{{', '.join(map(str, xs[:5]))}, ...}}"
                  f"  ({len(xs)} terms, amplitude {abs(psi[xs[0], y]):.4f})")


def print_state4(psi, top=10):
    probs = (np.abs(psi) ** 2).sum(axis=1)
    M = psi.shape[0]
    print("\nState 4 (after IQFT): most likely x")
    for x in np.argsort(-probs)[:top]:
        if probs[x] < 1e-6:
            break
        ys = [int(y) for y in np.nonzero(np.abs(psi[x]) > 1e-9)[0]]
        print(f"   x = {int(x):>5}  (x/2^m = {x / M:.4f})   P = {probs[x]:.4f}"
              f"   entangled with y ∈ {ys}")
    return probs


def plot_histogram(counts, probs, M, N, a, m_, shots, show=False):


    xs = np.array(sorted(counts))
    freq = np.array([counts[x] / shots for x in xs])
    top = max(freq.max(), 0 if probs is None else probs.max()) * 1.3

    def draw(ax):
        if probs is not None:
            nz = np.nonzero(probs > 1e-4)[0]
            ax.plot(nz, probs[nz], "r.", ms=4, label="theory |amplitude|²", zorder=3)
        ax.vlines(xs, 0, freq, colors="#2f6db5", lw=1.2, label="measurement (frequency)")
        ax.set_xlim(-M * 0.01, M * 1.01)
        ax.set_ylim(0, top)
        ax.set_xlabel("x")
        ax.set_ylabel("probability")
        ax.set_title(f"Histogram of measurements, N={N}, a={a}, m={m_}, shots={shots}")
        ax.legend(loc="upper center", ncol=2, framealpha=0.95)

    fig = Figure(figsize=(11, 4))
    draw(fig.add_subplot())
    fig.tight_layout()
    fig.savefig(f"hist_N{N}_a{a}.png", dpi=130)
    print(f"   histogram saved: hist_N{N}_a{a}.png")
    if show:
        import matplotlib.pyplot as plt
        f2, ax2 = plt.subplots(figsize=(11, 4))
        draw(ax2)
        f2.tight_layout()
        plt.show()
        plt.close(f2)


def run_order_finding(N, a, shots=2048, seed=7, show_states=True, plot=True, show_plot=True):
    g = math.gcd(a, N)
    if g != 1:
        print(f"gcd({a}, {N}) = {g} :  a factor of N found classically, no quantum part needed")
        return None
    qc_full, n_, m_ = order_finding_circuit(N, a, stage=5)
    M = 2 ** m_
    print(f"N = {N}, a = {a}:  n = {n_}, m = {m_}, qubits = {qc_full.num_qubits}")
    print(f"c_k = a^(2^k) mod N = {powers_of_a(a, N, m_)}")

    probs = None
    if show_states:
        for stage in range(1, 5):
            psi = state_table(order_finding_circuit(N, a, stage)[0], n_, m_)
            if stage == 1:
                print_state(psi, n_, m_, "State 1: initial registers")
            elif stage == 2:
                print_state(psi, n_, m_, "State 2: Hadamard gates and work register preparation", max_terms=6)
            elif stage == 3:
                print_state3_grouped(psi, n_, m_, N, a)
            else:
                probs = print_state4(psi)

    sampler = StatevectorSampler(seed=seed)
    result = sampler.run([qc_full], shots=shots).result()[0]
    counts = {int(b, 2): v for b, v in result.data.c.get_counts().items()}
    print("\nState 5: Measurement Results (Top 8):")
    for x, v in sorted(counts.items(), key=lambda kv: -kv[1])[:8]:
        print(f"   x = {x:>5}  ({x:0{m_}b})  {v} times")

    if plot:
        plot_histogram(counts, probs, M, N, a, m_, shots, show=show_plot)

    print("\nOrder recovery via continued fractions:")
    r, log = recover_order(counts, m_, N, a)
    print("\n".join("   " + s for s in log))
    print(f"\nOrder r = {r}\n{analyse_order(N, a, r)}")
    return dict(r=r, counts=counts, circuit=qc_full)


def run_variant(N, bases, shots=2048):
    summary = []
    for a in bases:
        print("\n" + "=" * 70)
        res = run_order_finding(N, a, shots=shots, show_states=False, show_plot=False)
        r = None if res is None else res["r"]
        summary.append((a, r, analyse_order(N, a, r) if res else "gcd(a,N) > 1"))
    print("\n" + "=" * 70 + "\nSUMMARY")
    for a, r, msg in summary:
        print(f"a = {a:>3}: r = {r}   {msg}")
