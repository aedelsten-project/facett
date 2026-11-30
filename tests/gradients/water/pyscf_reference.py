# PySCF's RHF and UHF (cation) gradients of water in cc-pVDZ at the geometry of water.inp (bohr).
from pyscf import gto, scf

mol = gto.M(atom="O 0 0 0.2217; H 0 1.4309 -0.8867; H 0 -1.4309 -0.8867", unit="Bohr", basis="cc-pvdz", verbose=0)
rhf = scf.RHF(mol)
rhf.conv_tol = 1e-12
print("RHF", rhf.kernel())
print(rhf.nuc_grad_method().kernel())
mol.charge, mol.spin = 1, 1
mol.build()
uhf = scf.UHF(mol)
uhf.conv_tol = 1e-12
print("UHF", uhf.kernel())
print(uhf.nuc_grad_method().kernel())
