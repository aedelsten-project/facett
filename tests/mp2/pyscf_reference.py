# SPDX-FileCopyrightText: 2026 Ernst D. Larsson
# SPDX-License-Identifier: MIT
# PySCF's reference values for the MP2 jobs in this directory (README.md): SCF and MP2 energies, the spin parts, the
# density traces and the natural occupations, for the same molecules, basis and frozen and deleted orbitals.
# Run with `python3 -I pyscf_reference.py` (PySCF 2.x).
import numpy as np
import scipy.linalg
from pyscf import gto, scf, mp

WATER = "O 0 0 0.2217; H 0 1.4309 -0.8867; H 0 -1.4309 -0.8867"
NH2 = "N 0 0 0; H 0 1.5186 -1.1993; H 0 -1.5186 -1.1993"


def converged(mf):
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
    mf.kernel()
    return mf


def occupations(values, n=8):
    return " ".join(f"{x:.6f}" for x in values[:n])


def restricted(name, atom):
    mol = gto.M(atom=atom, unit="bohr", basis="cc-pvdz", verbose=0)
    mf = converged(scf.RHF(mol))
    nmo = mf.mo_coeff.shape[1]
    print(f"{name}: RHF {mf.e_tot:.10f}")
    for label, frozen in [("all electrons", None), ("frozen 1, deleted 2", [0, nmo - 2, nmo - 1])]:
        pt = mp.MP2(mf, frozen=frozen)
        pt.kernel()
        dm = pt.make_rdm1()
        nocc = mol.nelectron // 2
        n = np.linalg.eigvalsh(dm)[::-1]
        print(f"  {label}: E2 {pt.e_corr:.10f}  same spin {pt.e_corr_ss:.10f}  opposite spin {pt.e_corr_os:.10f}")
        print(f"    traces: occupied {np.trace(dm[:nocc, :nocc]):.6f}, virtual {np.trace(dm[nocc:, nocc:]):.6f}")
        print(f"    natural occupations: {occupations(n[:nocc][::-1])} ... {occupations(n[nocc:])}")


def unrestricted(name, atom, charge):
    mol = gto.M(atom=atom, unit="bohr", basis="cc-pvdz", charge=charge, spin=1, verbose=0)
    mf = converged(scf.UHF(mol))
    print(f"{name}: UHF {mf.e_tot:.10f}  <S^2> {mf.spin_square()[0]:.6f}")
    for label, frozen in [("all electrons", None), ("frozen 1", 1)]:
        pt = mp.UMP2(mf, frozen=frozen)
        pt.kernel()
        dma, dmb = pt.make_rdm1()
        na, nb = mol.nelec
        ca, cb = mf.mo_coeff
        s = mol.intor("int1e_ovlp")
        total = ca @ dma @ ca.T + cb @ dmb @ cb.T
        n = scipy.linalg.eigh(s @ total @ s, s, eigvals_only=True)[::-1]
        print(f"  {label}: E2 {pt.e_corr:.10f}  same spin {pt.e_corr_ss:.10f}  opposite spin {pt.e_corr_os:.10f}")
        print(f"    traces: alpha {np.trace(dma[:na, :na]):.6f} / {np.trace(dma[na:, na:]):.6f}, beta {np.trace(dmb[:nb, :nb]):.6f} / {np.trace(dmb[nb:, nb:]):.6f}")
        print(f"    total natural occupations: {occupations(n, 10)}")


restricted("water", WATER)
unrestricted("water cation", WATER, 1)
unrestricted("NH2", NH2, 0)
