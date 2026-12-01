# Shor's Algorithm: Quantum Circuit and Optimisations

Laboratory work on the order-finding circuit of Shor's factoring algorithm, implemented in **Qiskit** and simulated with **Qiskit Aer**.

**Variant 1:** N = 119, bases a = 2, 18, 33.

The project covers:

1. **Standard circuit** — the textbook order-finding circuit with 3n qubits (n work qubits, 2n phase-estimation qubits), the five intermediate states for N = 15, a = 7, and continued-fraction post-processing for all three bases of the variant.
2. **Optimisations** — the semiclassical QFT on a single control qubit (Griffiths–Niu; dynamic circuit with mid-circuit measurement, reset and classically controlled phases) and the approximate QFT (AQFT) with a study of the minimal rotation cutoff `k_max`, plus a resource comparison table.
3. **Emulator limits** — the largest N = p·q that can be factored within a time limit for the standard and the optimised circuits, with plots of run time and memory versus bit length.

The circuit is built **only from the pair (N, a)**: each controlled operator U is a permutation matrix computed classically by repeated squaring, c = a^(2^k) mod N. No prior knowledge of the period r or of the factors of N is used.

## Requirements

- Python 3.10+
- `qiskit>=1.2`, `qiskit-aer`, `numpy`, `matplotlib`
- Task 3 uses `resource` and runs on macOS or Linux

```bash
python3 -m pip install -r requirements.txt
```

## Usage

Run with an interactive menu:

```bash
python3 main.py
```

or choose a task directly:

```bash
python3 main.py 1      # standard circuit
python3 main.py 2      # optimisations (gate decomposition may take a few minutes)
python3 main.py 3      # emulator limits (can take 30–60 minutes)
python3 main.py all    # everything
```

### Options

| Option | Default | Description |
|---|---|---|
| `--shots` | 2048 | number of measurements for Tasks 1 and 2 |
| `--nmin`, `--nmax` | 4, 15 | range of bit lengths n for Task 3 |
| `--timeout` | 900 | time limit in seconds for **one** Task 3 run (not for the whole task) |
| `--modes` | all three | Task 3 modes: `standard`, `sc_dynamic`, `sc_segmented` |
| `--resume` | off | continue Task 3, skipping (mode, n) pairs already in the CSV |
| `--plot` | off | only rebuild the Task 3 table and plot from the existing CSV |

Examples:

```bash
python3 main.py 1 --shots 1024
python3 main.py 3 --nmin 4 --nmax 7 --timeout 600
python3 main.py 3 --modes sc_dynamic sc_segmented --resume
python3 main.py 3 --plot
```

Without `--resume`, Task 3 starts a new `task3_results.csv` and overwrites the previous one.

### Task 3 modes

- `standard` — the original 3n-qubit circuit with the exact QFT.
- `sc_dynamic` — the semiclassical circuit on n + 1 qubits as one dynamic circuit, with AQFT.
- `sc_segmented` — the same semiclassical algorithm executed step by step: each step is a separate Aer run, and a Python classical controller keeps the measured bits and computes the correction angle. Only one dense U matrix is held in memory at a time.

Each (mode, n) pair runs in a separate process with its own time limit, so the peak memory is measured per run and a crash does not stop the scan. A mode stops at the first n that exceeds the time limit or is predicted to need more than 70% of RAM.

## Output

All plots, CSV tables and logs are written to `results/`:

| File | Content |
|---|---|
| `hist_N15_a7.png`, `hist_N119_a*.png` | measurement histograms (Task 1) |
| `aqft_study_N119_a2.png` | success probability vs AQFT cutoff (Task 2) |
| `task2_comparison_N119.csv` | resource comparison of the four circuit variants (Task 2) |
| `task3_results.csv`, `task3_scaling.png` | emulator limits, run time and memory vs n (Task 3) |
| `task*_log.txt` | console logs, if the tasks are run with `tee` |

To save a console log:

```bash
python3 -u main.py 1 2>&1 | tee results/task1_log.txt
```

## Results (MacBook Pro, 36 GiB RAM)

| Circuit | Largest N factored | Qubits |
|---|---|---|
| standard (3n qubits) | 247 = 13 × 19 (n = 8) | 24 |
| semiclassical, one dynamic circuit | 2021 = 43 × 47 (n = 11) | 12 |
| semiclassical, segmented | 4087 = 61 × 67 (n = 12) | 13 |

The semiclassical QFT reduces the width for N = 119 from 21 to 8 qubits and removes all two-qubit gates of the Fourier part. AQFT with `k_max = 5` keeps 55 of 91 rotations with 99.8% of the exact success probability. Run time and limits depend on the machine and should be measured on your own computer.

## Project structure

```
main.py             menu, command-line options, runs the tasks
shor_classical.py   modular powers, continued fractions, order recovery, factor check
shor_task1.py       standard circuit, intermediate states, histograms (Task 1)
shor_task2.py       semiclassical circuit, AQFT, resource comparison (Task 2)
shor_task3.py       emulator-limit scan, time and memory measurement, plots (Task 3)
requirements.txt    Python dependencies
results/            generated plots, tables and logs
report/             LaTeX report (Ukrainian) and report.pdf
```

## Notes

- Qiskit is used for building circuits, statevectors, sampling and gate decomposition; Qiskit Aer is used for simulation, including dynamic circuits. The modular-multiplication matrices, continued fractions, phase corrections and the experiment pipeline are implemented in this project.
- The factors of the test numbers in Task 3 are used only to choose and verify the numbers, never to build the circuit.
- The depth of a dynamic circuit is the value of Qiskit's `depth()`, while the gate count also includes the gates inside conditional blocks; these are different metrics.
