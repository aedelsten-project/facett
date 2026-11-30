# Linear response against PySCF and Dalton

TDHF (RPA) and TDDFT (below) in cc-pVDZ (spherical) against PySCF 2.11's `tdscf.TDHF` and `tdscf.TDDFT`: water (RHF,
singlet excitations) and its cation (UHF doublet, spin-conserving excitations), the geometry of `tests/dft/water`
(bohr). `pyscf_reference.py` prints PySCF's side: the SCF (to 1e-12), the TDHF roots (to 1e-12) and oscillator
strengths, and the dipole polarizability from PySCF's A and B matrices solved whole. The basis file is
`tests/basis/cc-pVDZ`: copy it into `water`, then `facett job job.toml` there (`job.out` is that run). The job tightens
the integral screening (`schwarz-threshold = 1e-14`, `overlap-threshold = 1e-16`), the SCF (`max-orbital-gradient =
2e-10`) and the response (`residual = 1e-8`).

At the SCF's default convergence (1e-6) the excitation energies are 2-5e-7 Eh lower than here (water): they are first
order in the orbitals' error. The stage warns when its SCF was converged more loosely than 1e-8.

| Water (RHF) | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -76.0267709334 | -76.0267709334 | | |
| 1 | 0.3365449622 | 0.3365449652 | 0.02922 | 0.029220 |
| 2 | 0.4013871140 | 0.4013871167 | 0.00000 | 0.000000 |
| 3 | 0.4323338443 | 0.4323338421 | 0.10133 | 0.101330 |
| 4 | 0.4971212303 | 0.4971212276 | 0.08392 | 0.083924 |
| 5 | 0.5521459994 | 0.5521460019 | 0.29841 | 0.298407 |
| 6 | 0.6668343933 | 0.6668343947 | 0.13554 | 0.135544 |
| 7 | 0.8461804252 | 0.8461804277 | 0.00000 | 0.000000 |
| 8 | 0.9146598824 | 0.9146598860 | 0.07542 | 0.075422 |

| Water cation (UHF) | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -75.6318742081 | -75.6318742081 | | |
| 1 | 0.0910756210 | 0.0910756324 | 0.00143 | 0.001430 |
| 2 | 0.2552223476 | 0.2552223463 | 0.00000 | 0.000000 |
| 3 | 0.5296566091 | 0.5296566138 | 0.00518 | 0.005180 |
| 4 | 0.5792153358 | 0.5792153405 | 0.00755 | 0.007554 |
| 5 | 0.5987090625 | 0.5987090615 | 0.02862 | 0.028617 |
| 6 | 0.5997119396 | 0.5997119336 | 0.08820 | 0.088199 |

The excitation energies agree to 1e-8 Eh, the response's convergence; the oscillator strengths to all digits printed.

| Dipole polarizability (a.u.), xx, yy, zz | Facett | PySCF |
|---|---|---|
| Water, omega = 0 | 3.040133, 6.917511, 5.092144 | 3.040133, 6.917511, 5.092144 |
| Water, omega = 0.0656 Eh | 3.074394, 6.985022, 5.144386 | 3.074394, 6.985022, 5.144386 |
| Cation, omega = 0 | 2.818728, 4.665093, 3.561650 | 2.818728, 4.665093, 3.561650 |
| Cation, omega = 0.0656 Eh | 3.384098, 4.691782, 3.579974 | 3.384098, 4.691782, 3.579974 |

The off-diagonal elements are zero (C2v, the molecule in the yz plane).

## TDDFT

`tddft.toml` against the second part of `pyscf_reference.py` (`tdscf.TDDFT`, RPA with the adiabatic kernel): RKS
PBE, TPSS, B3LYP and CAM-B3LYP (range-separated: the stored long- and short-range ERIs), and the cation's UKS B3LYP, on
the grid of `tests/dft` (the default: Treutler-Ahlrichs and Lebedev-Laikov, the sizes by row, unpruned; PySCF set to the
same grid and Becke partition, `tests/dft/README.md`), the kernel on the SCF's grid in both. The SCF energies agree to
all printed digits (the `tests/dft` values). The excitation energies agree to 1e-8 Eh or better (B3LYP restricted: 2e-8,
systematically above PySCF's), the oscillator strengths to all printed digits.

| PBE | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -76.3334445386 | -76.3334445386 | | |
| 1 | 0.2697054092 | 0.2697054101 | 0.02314 | 0.023137 |
| 2 | 0.3392282611 | 0.3392282619 | 0.00000 | 0.000000 |
| 3 | 0.3537889608 | 0.3537889616 | 0.07969 | 0.079689 |
| 4 | 0.4280428300 | 0.4280428308 | 0.05568 | 0.055678 |
| 5 | 0.5102579156 | 0.5102579160 | 0.27085 | 0.270853 |
| 6 | 0.6134377144 | 0.6134377148 | 0.10980 | 0.109798 |

| TPSS | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -76.4231220741 | -76.4231220741 | | |
| 1 | 0.2812055916 | 0.2812055913 | 0.02514 | 0.025137 |
| 2 | 0.3504446303 | 0.3504446294 | 0.00000 | 0.000000 |
| 3 | 0.3668209556 | 0.3668209564 | 0.08694 | 0.086943 |
| 4 | 0.4403178932 | 0.4403178934 | 0.06717 | 0.067165 |
| 5 | 0.5198924958 | 0.5198924969 | 0.27901 | 0.279006 |
| 6 | 0.6223390354 | 0.6223390360 | 0.11375 | 0.113748 |

| B3LYP | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -76.4203703569 | -76.4203703569 | | |
| 1 | 0.2796580199 | 0.2796579974 | 0.02332 | 0.023317 |
| 2 | 0.3481493325 | 0.3481493117 | 0.00000 | 0.000000 |
| 3 | 0.3652042324 | 0.3652042113 | 0.08033 | 0.080330 |
| 4 | 0.4375748865 | 0.4375748666 | 0.05635 | 0.056352 |
| 5 | 0.5155858129 | 0.5155858001 | 0.28024 | 0.280239 |
| 6 | 0.6219464487 | 0.6219464371 | 0.11702 | 0.117015 |

| CAM-B3LYP | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -76.3917967362 | -76.3917967362 | | |
| 1 | 0.2823576419 | 0.2823576412 | 0.02322 | 0.023220 |
| 2 | 0.3529975318 | 0.3529975314 | 0.00000 | 0.000000 |
| 3 | 0.3683354144 | 0.3683354138 | 0.07938 | 0.079383 |
| 4 | 0.4430881126 | 0.4430881125 | 0.05526 | 0.055257 |
| 5 | 0.5164807852 | 0.5164807840 | 0.27979 | 0.279790 |
| 6 | 0.6267889268 | 0.6267889262 | 0.11831 | 0.118314 |

| B3LYP, cation (UKS) | Facett omega (Eh) | PySCF | Facett f | PySCF |
|---|---|---|---|---|
| SCF | -75.9674246115 | -75.9674246115 | | |
| 1 | 0.0886967538 | 0.0886967524 | 0.00122 | 0.001224 |
| 2 | 0.2369327865 | 0.2369327880 | 0.00000 | 0.000000 |
| 3 | 0.4818344852 | 0.4818344750 | 0.00395 | 0.003947 |
| 4 | 0.5171240705 | 0.5171240637 | 0.02102 | 0.021019 |
| 5 | 0.5265311273 | 0.5265311201 | 0.07637 | 0.076374 |
| 6 | 0.5466319731 | 0.5466319651 | 0.00375 | 0.003748 |

A job that holds a range-separated functional keeps the ERIs range-split for every stage; a Hartree-Fock or
global-hybrid SCF there takes its full-range exchange as one coefficient for both parts (`scf`'s test
`full_range_exchange_on_range_split_eris_is_the_full_exchange`).

## Polarizable embedding against Dalton

`pe_formaldehyde`: Dalton's test `pemcscf_1` (Dalton2026.0-dev with the polarizable-embedding library): formaldehyde
in 3-21G (angstrom) in two waters' sites (`2h2o.pot`: charges, dipoles and quadrupoles, anisotropic dipole-dipole
polarizabilities, each water's sites excluding each other), read with `pot = "2h2o.pot"` (converted to an xfield file,
the exclusion lists as one fragment per water). `2h2o.pot` holds the numbers of Dalton's test file (generated data,
under this repository's licence); the basis file is `tests/basis/3-21G`: copy it into `pe_formaldehyde` before running
the jobs by hand (`tests/jobs.rs` does so for its runs). `facett job rhf.toml` and `facett job pbe.toml` in
`pe_formaldehyde` (`rhf.out`, `pbe.out`). Dalton converged its SCF to a gradient of 1e-5 and the response to 1e-3; ours
to 1e-8 and 1e-7.

| RHF | Facett | Dalton |
|---|---|---|
| SCF (Eh) | -113.2472387106 | -113.2472387537 |
| omega 1 (Eh), f | 0.1637786304, 7.48e-6 | 0.16377869, 7.505e-6 |
| omega 2 (Eh), f | 0.3490559034, 1.73e-3 | 0.34905596, 1.727e-3 |

| PBE | Facett | Dalton |
|---|---|---|
| SCF (Eh) | -113.7483564637 | -113.7483522150 |
| omega 1 (Eh), f | 0.1510239687, 1.096e-5 | 0.15102433, 1.0957e-5 |
| omega 2 (Eh), f | 0.3406498464, 2.33e-3 | 0.34064994, 2.3257e-3 |

Our f from the printed moments (2/3 omega |mu|^2), Dalton's the sum of its three components. The RHF agrees to 6e-8 Eh
in the excitation energies and 4e-8 in the SCF; the PBE excitation energies to 4e-7 and 9e-8, the SCF to 4e-6, the
grids' difference (ours the default, Treutler-Ahlrichs and Lebedev-Laikov by row, Dalton's own). The quadrupoles
interact with the electrons contact-free (their traceless part) in both.

Dalton's polarizable CASSCF(4,4) of the same case (6 inactive) is -113.322692050211 Eh, its response omega
0.15477137 and 0.35873741 Eh. Ours of the response (`pe_casscf_response.toml`, `pe_casscf_response.out`; the CASSCF's
dipoles in h1, the induced dipoles' response in the products): 0.1547703171 and 0.3587365032 Eh, 1.0e-6 and 9.1e-7
below Dalton's, whose CASSCF was converged to a gradient of 1e-5 only (its log; the response first order in that), so
not tighter than that; the induced dipoles' response moves them by 3.8e-5 and 1.0e-4 Eh. The polarizability
(alpha_xx, yy, zz 11.242215, 15.346939, 4.974886; Dalton's run has none) is checked against finite fields instead
(`stages::tests::the_polarizable_casscf_polarizability_matches_finite_fields`, water, 1e-5 relative). The same on 3
ranks. Ours (`pe_casscf.toml`, the induction in the MCSCF's functional, state-averaged;
`pe_casscf.out`): -113.3226920115 Eh, 3.9e-8 above Dalton's, the polarizable RHF's difference; E_ind -0.0089018361 Eh.
The same on 3 ranks.

The effective external field is on by default with polarizable sites; `rhf.toml`, `pbe.toml` and
`pe_casscf_response.toml` turn it off (`no-eef = true`), as Dalton's `pemcscf_1` has no `.EEF`. With it
(`rhf_eef.toml`, `rhf_eef.out`, three roots): Dalton2025.0-dev on the same case with `.EEF` under `*PELIB`, RHF to
1e-10, response to 1e-8 (`.THCLR`); its f per component from the printed transition moments (2/3 omega mu_i^2). The
EEF multiplies f_z of root 1 by 9 and f_y of root 3 by 0.91; ours follows Dalton's to the level of the plain dipole's
agreement above (Dalton's run without `.EEF` against `rhf.toml`'s three roots: 0.1 to 0.8 %).

| RHF + EEF | omega (Eh) | f_x | f_y | f_z |
|---|---|---|---|---|
| root 1, Facett | 0.1637786304 | 7.3670e-7 | 1.3357e-7 | 6.6299e-5 |
| root 1, Dalton | 0.16377867 | 7.3896e-7 | 1.3409e-7 | 6.6179e-5 |
| root 2, Facett | 0.3490559033 | 1.3363e-6 | 3.6873e-6 | 1.1346e-3 |
| root 2, Dalton | 0.34905593 | 1.3355e-6 | 3.6936e-6 | 1.1329e-3 |
| root 3, Facett | 0.3720822955 | 5.3238e-5 | 1.8425e-1 | 2.1189e-4 |
| root 3, Dalton | 0.37208244 | 5.2389e-5 | 1.8409e-1 | 2.1140e-4 |

## The polarizable SI's environment response against the CI-only response

The SI after a polarizable SA-CASSCF adds the environment's response to the transitions from the ground level: the
induction kernel `K_nm = -f(rho_0n) R f(rho_0m)` between the transition densities and the RPA in the space of the
computed excitations (`state_interaction::environment`). On a complete CASCI with all its roots, the orbitals fixed and
the states those of the ground state's own environment, that RPA is the CI part of MC-RPA, which is then all of it: an
exact equality, from independent code (the kernel through Ädelsten's `compute_induction_couplings`, MC-RPA's through
`compute_induction_response` in its products).

The jobs, in `pe_formaldehyde` beside the two waters (`2h2o.pot`, `no-eef = true`): H2 in 3-21G (`h2.inp`, angstrom),
CAS(2,4) over every orbital, so no orbital rotations. `h2_si.toml`: SA-CASSCF of all 10 singlet roots with the weights
on the ground state (`1,0,...`, so the environment is the ground state's), its automatic SI (`h2_si.out`);
`h2_rpa.toml`: the ground state's CASSCF and its MC-RPA, 9 roots (`h2_rpa.out`, "0 orbital rotations"). Converged
to a CI residual of 1e-10, a largest orbital gradient element of 1e-9 and a response residual of 1e-9.

All 9 excitation energies and oscillator strengths agree to every printed digit (omega to 1e-10 Eh):

| Level | omega (Eh), both | f, both | first order shift K_nn (cm-1) |
|---|---|---|---|
| 1 | 0.5553864608 | 6.6694e-1 | -607.6 |
| 2 | 1.0300541374 | 2.1312e-5 | -1.5 |
| 4 | 1.4462388386 | 1.5134e-2 | -6.2 |
| 8 | 2.8178745017 | 1.0968e-3 | -0.2 |

The bright sigma_g -> sigma_u excitation is lowered by 608 cm-1 at first order and by 609 cm-1 in the RPA (against
the uncoupled 0.5581620834 Eh).

The SI of several runs, the same way (`h2_si_runs.toml`, `h2_si_runs.out`): the complete CASCI as two CASSCF runs of
the singlets, both weighted on the ground state (so in its environment), 10 and 5 roots, and an `si` stage. The runs
span the same CI space: 10 states kept from 15 (5 dropped by the overlap's eigenvalues), and their coupled
excitations, through the densities between the runs (the doubly occupied part included) and the generalized
eigenproblem, are MC-RPA's to every printed digit again (`h2_polarizable_si_of_several_runs_is_the_ci_only_response`).
With SOC the SO states go through the same pair kernel; there is no CI-only response with SOC to compare against:
the algebra is checked in `state_interaction::environment` (the complex RPA of a rephased real problem is the real
one; the SO route on singlets is the spin-free one). `tests/jobs.rs`'s `h2_polarizable_si_is_the_ci_only_response` runs
both jobs against their stored outputs and compares the stored outputs with each other. The RPA itself (the closed form
of one excitation, the sum rule `Sum omega |M|^2` kept by any kernel, the averaging over the ground level's components)
has unit tests in `state_interaction::environment`.

## CASSCF response against Dalton

The same formaldehyde without the sites, CASSCF(4,4) with 6 inactive orbitals (Dalton's `pemcscf_1` without `.PELIB`;
its MCSCF to a gradient norm of 6e-6, its response to 1e-3). Facett's from the products and solver called directly
(`CasProducts`; the CASSCF to a largest gradient element of 1e-8, the response to 1e-8), with a CSF and with a
determinant reference (the latter also finds the M_s = 0 triplets, 0.2232044 and 0.4063924 Eh, between them):

| CASSCF(4,4) | Facett | Dalton |
|---|---|---|
| Energy (Eh) | -113.2795294652 | -113.2795295099 |
| omega 1 (Eh) | 0.1345384021 | 0.13453847 |
| omega 2 (Eh) | 0.3198717379 | 0.31987190 |

The excitation energies agree to 7e-8 and 2e-7 Eh, within Dalton's response threshold; the CSF and determinant
references to 1e-15.

The job: `casscf.toml` in `pe_formaldehyde` (the same geometry and basis, no `pot`): scf, casscf (4,4), response with
two roots and alpha(0) (`casscf.out`). Its oscillator strengths against Dalton's (the sum of its three components):

| CASSCF(4,4) | Facett f | Dalton f |
|---|---|---|
| Root 1 | 5.0e-7 (mu 0.000044, -0.000075, -0.002366) | 4.53e-7 |
| Root 2 | 1.030e-2 (z: 1.0289e-2) | 1.0309e-2 (z: 1.0298e-2) |

Root 1 (n -> pi*) is nearly forbidden; its 10% is within what Dalton's response threshold (1e-3) leaves of so small a
moment. The polarizability is the CASSCF's finite-field one (five-point, field 2e-3, the CASSCF reoptimized in the
field): alpha_yy 14.831066 and alpha_zz 5.069149, the same to every printed digit.
