"""Builds task3_table.tex from ../task3_results.csv (helper for the report)."""
import csv
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "../task3_results.csv"
rows = list(csv.DictReader(open(src)))
names = {"standard": "стандартна $3n$", "sc_dynamic": "напівкл. динамічна",
         "sc_segmented": "напівкл. сегментована"}
status = {"success": "успіх", "timeout": "ліміт часу", "no_memory": "нестача RAM",
          "crashed": "аварія"}


def num(v, fmt):
    try:
        return fmt.format(float(v)).replace(".", ",")
    except (TypeError, ValueError):
        return "---"


out = [r"\begingroup\small\setlength{\tabcolsep}{3.5pt}", r"\begin{longtable}{l c r c c r r r r}", r"\caption{Результати сканування за бітовою довжиною $n$}\label{tab:task3}\\",
       r"\toprule",
       r"Режим & $n$ & $N$ & кубіти & статус & $r$ & час, с & моделюв., с & пам'ять, МіБ \\",
       r"\midrule\endfirsthead", r"\toprule",
       r"Режим & $n$ & $N$ & кубіти & статус & $r$ & час, с & моделюв., с & пам'ять, МіБ \\",
       r"\midrule\endhead"]
order = {"standard": 0, "sc_dynamic": 1, "sc_segmented": 2}
for r in sorted(rows, key=lambda r: (order[r["mode"]], int(r["n"]))):
    st = status.get(r["status"], r["status"])
    if r["status"] == "no_memory":
        st += f" (${num(float(r['predicted_MiB']) / 1024, '{:.0f}')}$~ГіБ)"
    mem = num(r["peak_rss_MiB"], "{:.0f}") if r["peak_rss_MiB"] else "---"
    out.append(f"{names[r['mode']]} & {r['n']} & {r['N']} & {r['qubits']} & {st} & "
               f"{r['r'] or '---'} & {num(r['time_total_s'], '{:.1f}')} & "
               f"{num(r['time_sim_s'], '{:.1f}')} & {mem} \\\\")
out += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
open("task3_table.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out))
