# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT
# PySCF's Kohn-Sham energies and nuclear gradients for `dft_water` and `dft_water_presets` (RKS) and `dft_nh2` (UKS doublet), on the grid and
# basis of ../dft/pyscf_reference.py (whose helpers this uses), with the grid weights' derivatives
# (`grid_response = True`). The basis is read from the `cc-pVDZ` file in each case's directory.
# Run with `python3 -I pyscf_dft_reference.py [case ...]` from this directory.
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dft"))
import pyscf_reference as reference  # noqa: E402
from pyscf import dft, gto  # noqa: E402

FUNCTIONALS = dict(reference.FUNCTIONALS, cam_b3lyp="HYB_GGA_XC_CAM_B3LYP")
# Case: its input's stem, 2S, the functionals of its job.
CASES = {
    "dft_water": ("water", 0, ["lda", "pbe", "tpss", "b3lyp", "cam_b3lyp"]),
    "dft_water_presets": ("water", 0, ["hse06", "r2scan", "r2scan0"]),
    "dft_nh2": ("nh2", 1, ["lda", "pbe", "tpss", "b3lyp"]),
}


def atoms(case, stem):
    """The centres of `<case>/<stem>.inp`, read as ../dft/pyscf_reference.py's `atoms` reads its cases'."""
    result, element = [], None
    with open(os.path.join(HERE, case, f"{stem}.inp")) as f:
        for line in f:
            words = line.split()
            if not words or words[0] in ("Basis", "End"):
                element = None if words[:1] == ["End"] else element
                continue
            if element is None:
                element = re.match(r"[A-Z][a-z]?", words[0]).group(0)
                continue
            result.append(f"{element} {words[1]} {words[2]} {words[3]}")
    return "; ".join(result)


for case in sys.argv[1:] or CASES:
    stem, spin, functionals = CASES[case]
    geometry = atoms(case, stem)
    elements = sorted({centre.split()[0] for centre in geometry.split("; ")})
    basis = {e: reference.molcas_basis(os.path.join(HERE, case, "cc-pVDZ"), e) for e in elements}
    mol = gto.M(atom=geometry, unit="bohr", basis=basis, spin=spin, verbose=0)
    for key in functionals:
        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        energy = reference.run(mf, FUNCTIONALS[key], 1e-12)
        gradient = mf.nuc_grad_method()
        gradient.grid_response = True
        g = gradient.kernel()
        print(f"{case} {key}: {energy:.10f}")
        for label, row in zip(geometry.split("; "), g):
            print(f"  {label.split()[0]:2s} " + " ".join(f"{x:16.10f}" for x in row), flush=True)
