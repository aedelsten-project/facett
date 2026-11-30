# The gradient stage of a job against central differences of its SCF energy, through the program.
#
#   python3 -I fd_check.py <facett> <directory> [step in bohr, default 1e-4]
#
# <directory> holds `job.toml` (a [system] and one `scf` stage, then one `gradient` stage), the input it names and
# whatever else the run needs (basis files, potential files). Every displaced geometry runs in a copy of the directory
# (`fd_runs/` inside it); the energies are read at full precision from the orbital file (the `ENERGY` attribute of
# `<stem>.scf.h5`, h5py). The input's coordinate lines are `label x y z` with an optional `Angstrom` (bohr otherwise).
# Prints the analytic gradient, the differences and the largest deviation over the moving coordinates.
import os
import re
import shutil
import subprocess
import sys

import h5py

BOHR_IN_ANGSTROM = 0.529177210544
COORDINATE = re.compile(r"^(\s+)(\w+)\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s+(-?[\d.]+(?:[eE][-+]?\d+)?)(\s+Angstrom)?\s*$", re.M | re.I)


def run(source, target, inp_name, inp_text, job_text):
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("fd_runs", "*.h5", "*.out", "*.bib"))
    with open(os.path.join(target, inp_name), "w") as f:
        f.write(inp_text)
    with open(os.path.join(target, "job.toml"), "w") as f:
        f.write(job_text)
    out = subprocess.run([facett, "job", "job.toml"], cwd=target, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if out.returncode != 0:
        sys.exit(f"run in {target} failed:\n{out.stdout[-2000:]}")
    stem = os.path.splitext(inp_name)[0]
    with h5py.File(os.path.join(target, f"{stem}.scf.h5"), "r") as h5:
        return h5.attrs["ENERGY"], out.stdout


facett, directory = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
step = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
job = open(os.path.join(directory, "job.toml")).read()
inp_name = re.search(r'^file\s*=\s*"([^"]+)"', job, re.M).group(1)
inp = open(os.path.join(directory, inp_name)).read()
gradient_at = job.index("method = \"gradient\"")
scf_only = job[: job.rindex("[[stage]]", 0, gradient_at)]
runs = os.path.join(directory, "fd_runs")

_, out = run(directory, os.path.join(runs, "reference"), inp_name, inp, job)
table = out.split("x (Eh/bohr)")[1].strip().splitlines()[1:]
analytic = {}
for row in table:
    cells = row.split()
    if not cells or not cells[0].isdigit():
        break
    analytic[cells[1]] = cells[2:5]

worst = 0.0
for match in COORDINATE.finditer(inp):
    label, unit = match.group(2), (BOHR_IN_ANGSTROM if match.group(6) else 1.0)
    if label not in analytic:
        continue
    position = [float(match.group(k)) for k in (3, 4, 5)]
    differences = []
    for axis in range(3):
        if analytic[label][axis] == "frozen":
            differences.append(None)
            continue
        energies = []
        for sign in (1, -1):
            moved = list(position)
            moved[axis] += sign * step * unit
            line = f"{match.group(1)}{label} {moved[0]:.12f} {moved[1]:.12f} {moved[2]:.12f}{match.group(6) or ''}"
            text = inp[: match.start()] + line + inp[match.end():]
            energies.append(run(directory, os.path.join(runs, f"{label}_{axis}_{sign:+d}"), inp_name, text, scf_only)[0])
        differences.append((energies[0] - energies[1]) / (2 * step))
    for axis, d in enumerate(differences):
        if d is not None:
            worst = max(worst, abs(d - float(analytic[label][axis])))
    shown = "  ".join("frozen".rjust(16) if d is None else f"{d:16.10f}" for d in differences)
    print(f"{label:6} analytic    {'  '.join(a.rjust(16) for a in analytic[label])}")
    print(f"{'':6} difference  {shown}")
print(f"largest |analytic - difference| = {worst:.2e} Eh/bohr (step {step} bohr)")
shutil.rmtree(runs)
