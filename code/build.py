"""Rebuild everything derived from the numbered scripts:   python3 build.py   (or only some notebooks: build.py 03 05)
1. listings/*.py from the blocks marked  # [snippet: name] ... # [end]
2. one executed notebook per script, in notebooks/
3. results/tables.tex, the tables quoted in the notes."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
scripts = sorted(HERE.glob("0*.py"))

for path in scripts:
    for name, body in re.findall(r"# \[snippet: (\w+)\]\n(.*?)# \[end\]", path.read_text(), re.S):
        (ROOT / "listings" / f"{name}.py").write_text(body.rstrip() + "\n")

def notebook(path):
    nb = nbformat.v4.new_notebook(); nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, body in re.findall(r"# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", path.read_text(), re.S | re.M):
        body = re.sub(r"# \[(snippet: \w+|end)\]\n", "", body).strip("\n")
        if kind: nb.cells.append(nbformat.v4.new_markdown_cell(re.sub(r"^# ?", "", body, flags=re.M)))
        else:
            body = body.replace("from common import *", "import sys; sys.path.insert(0, \"..\")      # common.py is one folder up\n%matplotlib inline\nfrom common import *")
            body = re.sub(r"save_figure\((\w+), \"([\w-]+)\"\)", r"display(\1); plt.close(\1)", body); body = re.sub(r"^save_results\(.*", "", body, flags=re.M | re.S)
            if body.strip(): nb.cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
    for i, c in enumerate(nb.cells): c["id"] = f"cell-{i}"
    (HERE / "notebooks").mkdir(exist_ok=True)
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE / "notebooks")}}).execute()
    for c in nb.cells: c.metadata.pop("execution", None)
    nbformat.write(nb, HERE / "notebooks" / f"{path.stem}.ipynb"); return path.stem

def tables():
    load = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text()); pm = lambda v: f"${v[0]:.3f}\\pm{v[1]:.3f}$"
    ci = lambda v: f"${v[0]:+.3f}$ $[{v[1]:+.3f},{v[2]:+.3f}]$"
    b = load("benchmark"); names = list(b["scores"]); out = ["\\newcommand{\\benchmarktable}{%"]
    out += [k + " & " + " & ".join(pm(b["scores"][d][k]) for d in names) + " \\\\" for k in b["scores"][names[0]]] + ["\\midrule"]
    gain = [ci(b["gains"][d]["entanglement"]).split(" ") for d in names]
    out += ["Gain from entanglement & " + " & ".join(g[0] for g in gain) + " \\\\", "\\quad 95\\% interval & " + " & ".join(g[1] for g in gain) + " \\\\"]
    q = load("kernels"); out += ["}", "\\newcommand{\\kerneltable}{%"]
    out += [f"{k} & {pm(v)} & {ci(q['gains'][k]) if k in q['gains'] else '---'} \\\\" for k, v in q["scores"].items()]
    q = load("iqp"); out += ["}", "\\newcommand{\\iqptable}{%"]
    q = q["summary"]; mmd = lambda v: f"${1000*v[0]:.1f}\\pm{1000*v[1]:.1f}$"
    for k in q["chain"]: out.append(k[0].upper() + k[1:] + " & " + " & ".join(f"{pm(q[d][k]['two_body'])} & {mmd(q[d][k]['mmd'])}" for d in ("chain", "patterns")) + " \\\\")
    (ROOT / "results" / "tables.tex").write_text("\n".join(out + ["}"]) + "\n")

tables()
wanted = [s for s in scripts if not sys.argv[1:] or any(s.name.startswith(a) for a in sys.argv[1:])]   # e.g.  build.py 03;  build.py none
if wanted:
    with ThreadPoolExecutor(3) as pool: print("executed:", *pool.map(notebook, wanted))
