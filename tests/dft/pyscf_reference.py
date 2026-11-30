# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT
# PySCF's reference values for the DFT jobs in this directory (README.md), in cc-pVDZ (spherical) with the same libxc
# functionals and the same grid as Facett's default: Treutler-Ahlrichs M4 radial times Lebedev, the sizes by the
# element's row (PySCF's level 3: H 50 x 302, Li-Ne 75 x 302, Na-Ar 80 x 434, K-Kr 90 x 434), unpruned, Becke's
# partition with the size adjustment from the Bragg radii, no point dropped for its density. The geometries
# are read from each case's input file (bohr), the basis from the Molcas-format `cc-pVDZ` file in its directory (the
# one Facett reads), not PySCF's own copy.
# Run with `python3 -I pyscf_reference.py [case ...]` (PySCF 2.x) from this directory; no argument runs every case.
import os
import re
import sys

from pyscf import gto, dft
from pyscf.dft import gen_grid, radi

HERE = os.path.dirname(os.path.abspath(__file__))

# Facett's presets, as libxc ids.
FUNCTIONALS = {
    "lda": "LDA_X,LDA_C_PW",
    "pbe": "GGA_X_PBE,GGA_C_PBE",
    "tpss": "MGGA_X_TPSS,MGGA_C_TPSS",
    "b3lyp": "HYB_GGA_XC_B3LYP",
    "pbesol": "GGA_X_PBE_SOL,GGA_C_PBE_SOL",
    "pbe0": "HYB_GGA_XC_PBEH",
    "hse06": "HYB_GGA_XC_HSE06",
    "r2scan": "MGGA_X_R2SCAN,MGGA_C_R2SCAN",
    "r2scan0": "HYB_MGGA_XC_R2SCAN0",
}

# Case: 2S, the functionals of its job, the energy convergence.
CASES = {
    "water": (0, ["lda", "pbe", "tpss", "b3lyp", "pbesol", "pbe0", "hse06", "r2scan", "r2scan0"], 1e-12),
    "nh2": (1, ["lda", "pbe", "tpss", "b3lyp"], 1e-12),
    "zncl2": (0, ["pbe", "tpss"], 1e-12),
}


def atoms(case):
    """The centres of `<case>/<case>.inp`: the element from each basis block's first line, then its labelled lines."""
    result, element = [], None
    with open(os.path.join(HERE, case, f"{case}.inp")) as f:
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


def molcas_basis(path, element):
    """The basis of `element` in the Molcas-format file `path`, in PySCF's form: per shell [l, [exponent, c_1, ...], ...]
    (coefficients of normalized primitives in both)."""
    with open(path) as f:
        lines = f.read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"/{element}."))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("/")), len(lines))
    _, lmax = lines[start + 3].split()
    tokens = " ".join(line for line in lines[start + 4:end] if not line.lstrip().startswith("*")).split()
    shells, k = [], 0
    for l in range(int(lmax) + 1):
        n_prim, n_cont = int(tokens[k]), int(tokens[k + 1])
        k += 2
        exponents = [float(x) for x in tokens[k:k + n_prim]]
        k += n_prim
        rows = [[float(x) for x in tokens[k + i * n_cont:k + (i + 1) * n_cont]] for i in range(n_prim)]
        k += n_prim * n_cont
        shells.append([l] + [[e] + row for e, row in zip(exponents, rows)])
    return shells


def run(mf, xc, conv_tol):
    mf.xc = xc
    mf.grids.level = 3
    mf.grids.prune = None
    mf.grids.radi_method = radi.treutler
    mf.grids.becke_scheme = gen_grid.original_becke
    mf.grids.radii_adjust = radi.becke_atomic_radii_adjust
    mf.grids.atomic_radii = radi.BRAGG_RADII
    mf.small_rho_cutoff = 0.0
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = conv_tol, 1e-3 * conv_tol**0.5, 100
    mf.kernel()
    assert mf.converged
    return mf.e_tot


if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        spin, functionals, conv_tol = CASES[case]
        geometry = atoms(case)
        elements = sorted({centre.split()[0] for centre in geometry.split("; ")})
        basis = {e: molcas_basis(os.path.join(HERE, case, "cc-pVDZ"), e) for e in elements}
        mol = gto.M(atom=geometry, unit="bohr", basis=basis, spin=spin, verbose=0)
        for key in functionals:
            mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
            print(f"{case} {key}: {run(mf, FUNCTIONALS[key], conv_tol):.10f} ({mf.grids.weights.size} points)", flush=True)
