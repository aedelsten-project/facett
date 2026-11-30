# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT
# The minima of the `optimize_*` cases from PySCF: its energy and analytic gradient (the grid weights' derivatives
# included for Kohn-Sham, on the grid of ../dft/pyscf_reference.py) minimized by scipy's BFGS from the geometry of each
# case's input, its frozen coordinates held and its point charges in place, until the largest gradient element is below
# 1e-8 Eh/bohr. The basis is ../basis/cc-pVDZ. Prints the energy, the bond lengths and angle, and the Cartesians.
# Run with `python3 -I pyscf_optimize_reference.py [case ...]` from this directory.
import os
import sys

import numpy as np
import scipy.optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dft"))
import pyscf_reference as reference  # noqa: E402
from pyscf import dft, gto, qmmm, scf  # noqa: E402

# Case: functional (None for Hartree-Fock), frozen Cartesians (3 centre + axis), point charge file.
CASES = {
    "optimize_water": (None, [], None),
    "optimize_embedded": ("pbe", [0, 1, 2, 5], "charges.xfield"),
}


def charges(path):
    """The point charges of an xfield file in bohr: positions and charges."""
    with open(path) as f:
        lines = f.read().split("\n")
    n = int(lines[0].split()[0])
    rows = np.array([[float(v) for v in line.split()[:4]] for line in lines[1:1 + n]])
    return rows[:, :3], rows[:, 3]


for case in sys.argv[1:] or CASES:
    xc, frozen, xfield = CASES[case]
    geometry = []
    with open(os.path.join(HERE, case, "water.inp")) as f:
        element = None
        for line in f:
            words = line.split()
            if not words or words[0] in ("Basis", "End"):
                element = None if words[:1] == ["End"] else element
                continue
            if element is None:
                element = words[0].split(".")[0]
                continue
            geometry.append((element, [float(v) for v in words[1:4]]))
    elements = [e for e, _ in geometry]
    basis = {e: reference.molcas_basis(os.path.join(HERE, "..", "basis", "cc-pVDZ"), e) for e in set(elements)}
    environment = charges(os.path.join(HERE, case, xfield)) if xfield else None
    start = np.array([x for _, xyz in geometry for x in xyz])
    free = [k for k in range(start.size) if k not in frozen]

    def energy_gradient(y):
        x = start.copy()
        x[free] = y
        mol = gto.M(atom=[(e, x[3 * i:3 * i + 3]) for i, e in enumerate(elements)], unit="bohr", basis=basis, verbose=0)
        mf = scf.RHF(mol) if xc is None else dft.RKS(mol)
        if environment is not None:
            mf = qmmm.mm_charge(mf, environment[0], environment[1], unit="bohr")
        if xc is None:
            mf.conv_tol = 1e-12
            mf.kernel()
        else:
            reference.run(mf, reference.FUNCTIONALS[xc], 1e-12)
        gradient = mf.nuc_grad_method()
        if xc is not None:
            gradient.grid_response = True
        return mf.e_tot, gradient.kernel().ravel()[free]

    result = scipy.optimize.minimize(energy_gradient, start[free], jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 200})
    x = start.copy()
    x[free] = result.x
    xyz = x.reshape(-1, 3)
    r1, r2 = np.linalg.norm(xyz[1] - xyz[0]), np.linalg.norm(xyz[2] - xyz[0])
    angle = np.degrees(np.arccos(np.dot(xyz[1] - xyz[0], xyz[2] - xyz[0]) / (r1 * r2)))
    print(f"{case}: energy {result.fun:.10f}, largest gradient element {np.abs(result.jac).max():.1e}, {result.nit} iterations")
    print(f"  r(O-H1) {r1:.8f}  r(O-H2) {r2:.8f} bohr  angle {angle:.6f} degrees")
    for (element, _), row in zip(geometry, xyz):
        print(f"  {element:2s} " + " ".join(f"{v:16.10f}" for v in row), flush=True)
