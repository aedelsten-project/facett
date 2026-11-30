# Nuclear gradients and geometry optimization

## What has a gradient

Hartree-Fock and Kohn-Sham ground states, restricted and unrestricted (LDA, GGA, meta-GGA, global and range-separated
hybrids), in every embedding term (point charges, multipoles, embedding AIMPs, polarizable sites) and with X2C. Not a
CASSCF or any correlated method. Validated against PySCF (within 1e-10 Eh/bohr) and against finite differences.

A job's stage `method = "gradient"` after an `scf` stage takes that SCF and prints the gradient per centre (Eh/bohr),
its largest and RMS element over the moving coordinates. The options: [gradient](options/gradient.md).

- **Only the QM atoms move.** The environment (point charges, multipoles, embedding AIMPs, polarizable sites) and ghost
  centres stay where they are and have no gradient. In an embedding the gradient's translations and rotations are
  therefore not zero, and a converged geometry is a minimum in the environment's frame.
- **X2C: the decoupling is held at the current geometry.** The gradient is the exact derivative of the energy with
  the decoupling frozen there, not full X2C's; the part left out is small (2.4e-5 Eh/bohr at most on a bent ZnCl2).
  The induction, the effective external field and the embedding AIMPs' projector and exchange are not picture-changed
  (as in the energy).
- **The SCF's convergence:** the default is enough for a gradient at the optimizer's thresholds; comparisons with
  other programs need a tighter SCF (2e-8) and tighter screening.
- **`frozen`:** zero-based centres or ranges, each optionally with components: `"2-3, 5z, 7-9xy"`. A frozen atom's
  gradient is printed as `frozen`. Whole frozen atoms save work; single frozen components do not.
- **`rigid-motions`:** `auto` (the default) projects translations and rotations out of a free molecule's gradient
  and steps exactly when nothing fixes the frame (no environment, nothing frozen, no ghost centres); `project` where
  something fixes the frame is refused, since there they are not zero modes; `keep` never projects.

## Geometry optimization

A job's stage `method = "optimize"` after an `scf` stage (or another `optimize`) runs that SCF at every geometry,
started from the previous geometry's orbitals (and induced dipoles). Cartesian coordinates in the input's frame,
rational-function steps within a trust radius, BFGS updates from a model Hessian (Lindh's, the embedding AIMPs that
name an element counted as fixed atoms, so the bonds to the first shell are stiff from the start). The options:
[optimize](options/optimize.md).

It converges when the largest and RMS gradient, the largest and RMS step and the energy change all meet their
thresholds, or when the gradient and step criteria hold with the gradient at most a third of its thresholds (an
energy change held above its threshold by the SCF's noise does not keep it going). A step that raises the energy is
taken back and retried shorter.

**What it writes:** a row per geometry (energy, its change, the gradient's and step's largest and RMS elements, the
trust radius, the SCF's Fock builds, the time), the trajectory in `<name>.opt.xyz` as it goes, the final geometry's
gradient, and its orbitals in `<name>.scf.h5`. A stage after it runs at the final geometry. A geometry whose SCF fails
stops the optimization with that SCF's report.

**Point groups:** with `--symmetry`, the optimization searches the totally symmetric displacements only: the geometry
keeps the start's symmetry exactly and cannot leave it, so a symmetric saddle point (a Jahn-Teller distortion not yet
taken) stays one; optimize in a lower group, or without one, to let it break. A frozen component must be frozen with
every component the group maps it onto (both hydrogens' z in C2v water, not one), else the run is refused.
