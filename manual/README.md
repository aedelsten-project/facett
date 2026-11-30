# Facett user manual

1. [Running Facett](running.md): one stage from the command line, a job of several stages, files, restarts, MPI and
   threads.
2. [The system file and basis sets](system-file.md): centres, basis sets, ghosts, charges, AIMPs.
3. [System options](options/system.md): the options every stage shares (the system file, resources, Hamiltonian,
   embedding, screening, symmetry).
4. [SCF](scf.md): Hartree-Fock and Kohn-Sham, functionals, the grid, convergence, screening, starts.
5. [CASCI and CASSCF](casscf.md).
6. [CASPT2, NEVPT2 and MP2](pt2.md).
7. [The state interaction and spin-orbit coupling](state-interaction.md).
8. [Linear response and natural transition orbitals](response.md).
9. [Nuclear gradients and geometry optimization](gradients.md).
10. [Embedding](embedding.md): point multipoles, polarizable sites, AIMPs, and the AIMP optimization (SCEI).
11. [Output](output.md): what a run prints and writes.

The options of every stage and of the system are in [options/](options/), generated from the program's own tables;
`facett help <stage>` and `facett help system` print the same.
