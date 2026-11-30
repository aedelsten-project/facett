# PySCF's side of tests/response (`python3 -I pyscf_reference.py`): TDHF (RPA) excitation energies and oscillator
# strengths of water/cc-pVDZ (RHF) and its cation (UHF doublet), and the dipole polarizability from PySCF's A and B
# matrices, alpha(omega) = 2 c^2 V . [(A + B) - omega^2 (A - B)^-1]^-1 V (c^2 = 2 restricted, 1 per spin unrestricted).
# The geometry as in water/water.inp (bohr); PySCF's own cc-pVDZ (the same exponents and coefficients as the
# Molcas-format file Facett reads).
import os
import numpy as np
from pyscf import gto, scf, tdscf

# PySCF would take a file named like the basis in the working directory for the basis itself.
os.chdir("/")
FREQUENCIES = [0.0, 0.0656]
for charge, spin, nstates in [(0, 0, 8), (1, 1, 6)]:
    mol = gto.M(atom="O 0 0 0.2217; H 0 1.4309 -0.8867; H 0 -1.4309 -0.8867", basis="cc-pvdz", unit="Bohr", charge=charge, spin=spin, verbose=0)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = tdscf.TDHF(mf)
    td.nstates = nstates
    td.conv_tol = 1e-12
    td.kernel()
    print(f"charge {charge}, 2S {spin}: SCF {mf.e_tot:.10f}")
    for n, (e, f) in enumerate(zip(td.e, td.oscillator_strength())):
        print(f"  root {n + 1}  omega {e:.10f}  f {f:.6f}")
    r = mol.intor("int1e_r")
    a, b = td.get_ab()
    if spin == 0:
        nocc = int((mf.mo_occ > 0).sum())
        co, cv = mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:]
        nov = co.shape[1] * cv.shape[1]
        apb, amb = (a + b).reshape(nov, nov), (a - b).reshape(nov, nov)
        v = np.array([-(co.T @ r[x] @ cv).ravel() for x in range(3)])
        c2 = 2.0
    else:
        blocks = []
        for s in range(2):
            occ = mf.mo_occ[s] > 0
            blocks.append((mf.mo_coeff[s][:, occ], mf.mo_coeff[s][:, ~occ]))
        sizes = [co.shape[1] * cv.shape[1] for co, cv in blocks]
        (aaa, aab, abb), (baa, bab, bbb) = a, b
        def whole(xaa, xab, xbb):
            return np.block([[xaa.reshape(sizes[0], sizes[0]), xab.reshape(sizes[0], sizes[1])],
                             [xab.reshape(sizes[0], sizes[1]).T, xbb.reshape(sizes[1], sizes[1])]])
        aw, bw = whole(aaa, aab, abb), whole(baa, bab, bbb)
        apb, amb = aw + bw, aw - bw
        v = np.array([np.concatenate([-(co.T @ r[x] @ cv).ravel() for co, cv in blocks]) for x in range(3)])
        c2 = 1.0
    for omega in FREQUENCIES:
        u = np.linalg.solve(apb - omega**2 * np.linalg.inv(amb), v.T)
        alpha = 2 * c2 * v @ u
        print(f"  alpha({omega}) diagonal {alpha[0, 0]:.6f} {alpha[1, 1]:.6f} {alpha[2, 2]:.6f}")

# TDDFT (RPA, adiabatic kernel) on the same molecule, PySCF's own cc-pVDZ, with the grid of tests/dft (Treutler-Ahlrichs
# M4 radial times Lebedev, the sizes by row as PySCF's level 3, unpruned, Becke's partition with the Bragg radii's size
# adjustment, no point dropped for its density): the kernel is evaluated on the SCF's grid in both programs.
from pyscf import dft
from pyscf.dft import gen_grid, radi

TDDFT_CASES = [
    (0, 0, "GGA_X_PBE,GGA_C_PBE", "pbe"),
    (0, 0, "MGGA_X_TPSS,MGGA_C_TPSS", "tpss"),
    (0, 0, "HYB_GGA_XC_B3LYP", "b3lyp"),
    (0, 0, "HYB_GGA_XC_CAM_B3LYP", "cam-b3lyp"),
    (1, 1, "HYB_GGA_XC_B3LYP", "b3lyp, cation"),
]
for charge, spin, xc, label in TDDFT_CASES:
    mol = gto.M(atom="O 0 0 0.2217; H 0 1.4309 -0.8867; H 0 -1.4309 -0.8867", basis="cc-pvdz", unit="Bohr", charge=charge, spin=spin, verbose=0)
    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf.xc = xc
    mf.grids.level = 3
    mf.grids.prune = None
    mf.grids.radi_method = radi.treutler
    mf.grids.becke_scheme = gen_grid.original_becke
    mf.grids.radii_adjust = radi.becke_atomic_radii_adjust
    mf.grids.atomic_radii = radi.BRAGG_RADII
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = 1e-12
    mf.kernel()
    td = tdscf.TDDFT(mf)
    td.nstates = 6
    td.conv_tol = 1e-12
    td.kernel()
    print(f"TDDFT {label}: SCF {mf.e_tot:.10f}")
    for n, (e, f) in enumerate(zip(td.e, td.oscillator_strength())):
        print(f"  root {n + 1}  omega {e:.10f}  f {f:.6f}")
