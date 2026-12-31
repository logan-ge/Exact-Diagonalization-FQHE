# Disorder in a half-filled second Landau level

The [original 2023 thesis code and notebooks](https://github.com/logan-ge/Exact-Diagonalization-FQHE/tree/legacy-thesis-2023) are preserved on the `legacy-thesis-2023` branch.

This is an independent reimplementation of the calculations behind the 10-electron overlap and 12-electron entanglement figures in Logan Ge’s undergraduate thesis. The original scripts, notebooks, saved data and website are not dependencies. The checked-in CSV files are raw or derived outputs, not inputs to the diagonalization.

Open [the local report](report.html) for the conclusions, plots and per-strength tables. No server or internet connection is needed to read the report.

## Reproduce

Use Python 3.12 on a machine with at least 8 GB of available RAM. The largest dense random matrix is approximately 2.22 GB. Run the commands below in this folder. The sweep scripts resume complete rows from the CSV files. For an independent run or after any parameter change, copy the source files to an empty directory as shown. This avoids mixing runs or reusing stale matrices.

```sh
mkdir ../fqhe-reproduction
cp *.py requirements.txt run.sh ../fqhe-reproduction/
cd ../fqhe-reproduction
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
sh run.sh
```

The runner sets BLAS thread limits. Do not use Python's -O flag because it would disable assertions. The scripts use deterministic seeds. Different BLAS versions can change last digits. The Hamiltonian cache lives under cache/ and can be regenerated. The raw sweeps can take several minutes or longer depending on memory bandwidth. To check the supplied results without rerunning the eigensolvers, use `python3 statistics_run.py` followed by `python3 report.py`.

## What changed

* **Units and shell.** Magnetic length and Coulomb energy are the units. The shell label is 2l = 2N − 3, n = 1, physical monopole strength Q = l − n. model.py uses Wooten and Macek Eq. 5 with the 1/√Q prefactor. The old 1/√l convention multiplies clean energies by √(Q/l). A thesis matrix strength w in that convention maps to w√(l/Q) here for an otherwise identical perturbation. The new runs use the quoted numeric settings in corrected units. Matching numerical settings is not an exact replication of the former noise-to-interaction ratios.
* **Hamiltonian.** Bitstring occupations are ordered by increasing integer value. Sparse two-body scattering conserves pair momentum. Fermionic parity is evaluated after removing the two occupied orbitals. Zero width is used throughout. Optional softening d implements 1/√(r²+d²) for chord r, with Legendre coefficients t^(k+1/2), t = exp(−acosh(1+d²/(2Q))). This is an explicit softened interaction, not a reconstruction of the well thickness in an experiment.
* **Solver.** Each Hermitian problem is solved for its smallest algebraic eigenvalue. The normalized residual norm ||Hψ−Eψ|| must be below 10⁻⁸. There is no assumption that the eigenvalue nearest zero is the ground state. The reported overlaps are absolute inner products of normalized vectors, not probabilities. The exact Moore–Read reference is obtained within the singlet space by excluding the highest-weight triplet of relative angular momentum three. Rotations exclude all its partners. The code checks uniqueness.
* **Entanglement.** A comprises the N highest orbitals, with N/2 active electrons in A. Build the coefficient array by explicit bit labels, and compute ξ = −2 log σ from its singular values. The numerical rank threshold is ε max(rows, columns) σmax. No negative-log transformation is applied to roundoff eigenvalues of a rank-deficient density matrix. The spacing is ξ₂−ξ₁ in each realization. For N=12 in the conserved M=0 subspace we also restrict to M_A=36, a 39 × 18 block. The full-space runs pool subsystem momenta and have different spacings. Do not overlay those spacings with the sector gap.
* **Uncertainty.** Independent realization IDs are paired across strengths, with a fixed disorder draw scaled by the strength. The reported intervals are pointwise 95% percentile bootstrap intervals of the mean over 20,000 resamples. The change intervals in paired.csv bootstrap within-trial differences. Clean points are deterministic. No smoothing, binning or interpolation is used for estimates. These intervals cannot account for finite-size or model bias.

## Which noise?

1. **dense12 and overlap10.** Mirror one real i.i.d. Gaussian triangle, including diagonal entries with the same variance. This matches how a dense symmetric eigensolver would read a single triangle, and gives the sparse solver a well-defined operator too. w is the standard deviation per many-body entry, not its variance. No dimension scaling is applied, so the typical perturbation norm grows with basis size. This is a diagnostic of the original model, not a local disorder potential. Seeds are 20261231 + trial for N=12 and 4100000 + trial for N=10. The 12-electron run targets the two highlighted examples and the proposed threshold, rather than every original grid point. The 10-electron runs cover 0.001 through 0.019 every 0.001.
2. **full8 and full10.** Represent a real Gaussian scalar potential with covariance W²δ_area on the sphere. Project it into the n=1 shell. Independent real spherical harmonic coefficients have standard deviation W/√Q in these units. Include both real modes for each positive azimuthal order. The constant term shifts all energies equally and is dropped. Degrees above 2l vanish under projection. The resulting complex Hermitian one-body operator is lifted to Fock space as Σ Uᵢⱼ c†ᵢ cⱼ. Retain all total angular momenta (3,003 and 43,758 basis vectors). Seeds are 3100000 + 100N + trial. W has units of energy times length. It cannot be equated to w.
3. **axial12.** Keep only azimuthal order zero in the same harmonic expansion. This disorder is constant along each latitude. It permits the thesis sector diagnostic but is not general spatial white noise. The run is restricted to total M=0. validate.py verifies the clean ground state is a singlet and bounds all other M sectors above it through W=0.005 for every sampled axial potential. For larger W the results are sector minima only. The seed convention matches the full-space calculation.
4. **Reference spacing.** For a uniformly random real state in the same M=0 space the selected block is Gaussian up to normalization. Normalization cancels in the gap. statistics_run.py uses 25,000 such 39 × 18 matrices and 50,000 resampled means of size 20. This is a generic finite-size comparison, not a phase classification test.

## Outputs and checks

- results/dense12.csv, overlap10.csv, axial12.csv, full8.csv and full10.csv contain the individual solves. Trial −1 is the clean state. residual is an absolute norm. overlap compares against that model's clean ground state. mr_overlap compares to the exact Pfaffian. ξ₁ and ξ₂ are the two lowest entanglement energies in the indicated block.
- results/summary.csv contains the means, intervals, medians and extrema. results/paired.csv reports changes in trial means between adjacent settings. results/random_reference.csv gives the reference distribution. results/checks.csv summarizes solve counts and residuals.
- results/clean12.csv contains the 210 finite clean levels. results/validation.txt records the comparisons against Eq. 10, the Moore–Read overlap, Hermiticity and the independent free-particle test of the one-body lift.
- results/direct-checks.txt compares selected iterative solutions with independent dense diagonalizations, including a complex spatial sample and a Gram-matrix cross-check.
- No archived random seeds or complete disordered spectra were assumed. The goal is to retest the claims rather than reproduce a particular notebook random draw.

## References

- [Wooten and Macek, Eqs. 5 and 10](https://arxiv.org/pdf/1408.5379) for spherical Coulomb matrix elements.
- [Wójs and Quinn](https://arxiv.org/abs/cond-mat/0407448) for the three-body characterization of the Moore–Read state.
- [Liu and Bhatt, Sec. II](https://arxiv.org/pdf/1706.08819) for the spatial Gaussian disorder convention. Their geometry differs. Here the projection is performed on a sphere.
- [SciPy eigsh](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html) for Hermitian solver requirements and eigenvalue selection.
