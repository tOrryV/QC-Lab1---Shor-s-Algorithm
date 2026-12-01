import argparse
from pathlib import Path
import os

from shor_task1 import order_finding_circuit, run_order_finding, run_variant
from shor_task2 import semiclassical_circuit, run_aer, aqft_study, comparison_table, factor_semiclassical
from shor_classical import recover_order, analyse_order

N = 119
BASES = (2, 18, 33)
SHOTS = 2048


def heading(title):
    print(f'\n{"=" * 60}\n{title}\n{"=" * 60}', flush=True)


def task1(shots):
    heading('Task 1. Standard Shor circuit')
    print('1.1. Example: N = 15, a = 7. Five intermediate states.')
    circuit, n, m = order_finding_circuit(15, 7)
    print(circuit.draw('text', fold=120))
    print(f'Work qubits: {n}; phase qubits: {m}; depth: {circuit.depth()}')
    run_order_finding(15, 7, shots=shots, show_plot=False)
    print(f'\n1.2. Individual variant: N = {N}, bases = {BASES}')
    run_variant(N, BASES, shots=shots)


def task2(shots):
    heading('Task 2. Width and depth optimisation')
    print('2.1. Semiclassical circuit: example N = 15, a = 7')
    circuit, _, m = semiclassical_circuit(15, 7)
    print(circuit.draw('text', fold=120))
    counts, _, elapsed = run_aer(circuit, shots=shots)
    order, _ = recover_order(counts, m, 15, 7)
    print(f'Order: {order}; simulation: {elapsed:.2f} s')
    print(analyse_order(15, 7, order))
    print('\n2.2. Semiclassical circuit for all three bases')
    for a in BASES:
        circuit, _, m = semiclassical_circuit(N, a)
        counts, _, elapsed = run_aer(circuit, shots=shots)
        order, _ = recover_order(counts, m, N, a)
        print(f'a = {a}; qubits = {circuit.num_qubits}; r = {order}; time = {elapsed:.2f} s')
        print(analyse_order(N, a, order))
    print('\n2.3. Approximate QFT: finding the rotation cutoff')
    cutoff, _ = aqft_study(N, BASES[0], shots=shots)
    if cutoff is None:
        raise RuntimeError('No AQFT cutoff met the selected criteria')
    print('\n2.4. Resource comparison (gate decomposition may take time)')
    comparison_table(N, BASES[0], cutoff, shots=shots)
    print('\n2.5. Examples with larger numbers')
    for number in (391, 899):
        factor_semiclassical(number, kmax=cutoff)


def task3(args):
    from shor_task3 import scan, summarize_and_plot

    heading('Task 3. Experimental emulator limits')
    if not args.plot:
        scan(args.modes, args.nmin, args.nmax, args.timeout, args.resume)
    summarize_and_plot(args.timeout)


def main():
    parser = argparse.ArgumentParser(description='Shor algorithm laboratory, variant 1')
    parser.add_argument('task', nargs='?', choices=['1', '2', '3', 'all'])
    parser.add_argument('--shots', type=int, default=SHOTS)
    parser.add_argument('--nmin', type=int, default=4)
    parser.add_argument('--nmax', type=int, default=15)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--modes', nargs='+', choices=['standard', 'sc_dynamic', 'sc_segmented'], default=['standard', 'sc_dynamic', 'sc_segmented'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if args.shots < 1 or args.timeout < 1 or not 4 <= args.nmin <= args.nmax <= 15:
        parser.error('Use positive shots and timeout, and 4 <= nmin <= nmax <= 15')
    if args.task is None:
        print('Shor algorithm — variant 1 (N = 119)\n1. Standard circuit\n2. Optimisation\n3. Emulator limits\nall. All tasks\n0. Exit')
        args.task = input('Select task: ').strip()
        if args.task == '0':
            return
        if args.task not in ('1', '2', '3', 'all'):
            parser.error('Select 1, 2, 3 or all')
    output = Path(__file__).resolve().parent / 'results'
    output.mkdir(exist_ok=True)
    os.chdir(output)
    if args.task in ('1', 'all'):
        task1(args.shots)
    if args.task in ('2', 'all'):
        task2(args.shots)
    if args.task in ('3', 'all'):
        task3(args)
    print(f'\nResults folder: {output}')


if __name__ == '__main__':
    main()
