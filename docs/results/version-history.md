# Version History (`v0.13.1` to `v0.13.3`)

Starting with `v0.13.1`, every benchmark campaign archives its six complete CSV metric tables alongside a `metadata.json` provenance manifest (Git commits, hardware CPU/GPU specs, and Python/NumPy/SciPy/CuPy versions) inside `results/history/<tag>/`. This layout makes regressions impossible to hide and lets anyone compare two releases directly with `codes/compare_versions.py`.

## `v0.13.2` vs `v0.13.3`: compute speedup with matched accuracy

Running `python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot` compares all 9 PDE families at fourth spatial order across 20 lakes. Across all **4,590 primary runs**, aggregate compute time drops from `80,577.1 s` to `38,400.4 s` (**2.10x faster overall**, **1.98x on CPU**, and **3.12x on CUDA**), while numerical accuracy stays invariant (median RMSE ratio `1.000000`, median $|\Delta p| = 0.000000$ across all 4,572 mutually converged runs).

| PDE family | CPU `spsolve` (`v0.13.2` -> `v0.13.3`) | CPU `AMG` (`v0.13.2` -> `v0.13.3`) | CUDA `AMG` (`v0.13.2` -> `v0.13.3`) | `O4` RMSE parity |
| :--- | :---: | :---: | :---: | :---: |
| `Poisson` | `2.84 s` -> `2.48 s` (`1.14x`) | `1.48 s` -> `1.37 s` (`1.08x`) | `1.10 s` -> `0.95 s` (`1.16x`) | `1.00x` |
| `Poisson_Neumann` | `3.03 s` -> `2.49 s` (`1.22x`) | `2.03 s` -> `1.51 s` (`1.35x`) | `2.54 s` -> `1.02 s` (`2.50x`) | `1.00x` |
| `Perturbation` | `11.79 s` -> `11.74 s` (`1.00x`) | `17.29 s` -> `14.66 s` (`1.18x`) | `13.16 s` -> `5.00 s` (`2.63x`) | `1.00x` |
| `Heat` | `30.06 s` -> `20.00 s` (`1.50x`) | `90.99 s` -> `39.15 s` (`2.32x`) | `23.09 s` -> `6.72 s` (`3.44x`) | `1.00x` |
| `Heat_Neumann` | `18.26 s` -> `11.90 s` (`1.53x`) | `60.64 s` -> `28.87 s` (`2.10x`) | `17.22 s` -> `5.05 s` (`3.41x`) | `1.00x` |
| `Advection_Diffusion` | `78.75 s` -> `47.17 s` (`1.67x`) | `172.15 s` -> `82.32 s` (`2.09x`) | `37.32 s` -> `11.38 s` (`3.28x`) | `1.00x` |
| `Advection_Reaction_Diffusion` | `132.53 s` -> `90.04 s` (`1.47x`) | `315.64 s` -> `137.75 s` (`2.29x`) | `49.06 s` -> `17.64 s` (`2.78x`) | `1.00x` |
| `Wave` | `322.16 s` -> `198.65 s` (`1.62x`) | `341.34 s` -> `96.54 s` (`3.54x`) | `54.11 s` -> `16.27 s` (`3.33x`) | `1.00x` |
| `Wave_Neumann` | `132.12 s` -> `90.39 s` (`1.46x`) | `150.23 s` -> `50.59 s` (`2.97x`) | `31.12 s` -> `9.13 s` (`3.41x`) | `1.00x` |

<figure class="mgfd-figure" markdown="block">
![Scale 5 compute speedup comparison v0.13.2 vs v0.13.3](../figures/fig_compare_v0.13.2_vs_v0.13.3.png)
<figcaption markdown="span">Fig 3a. Scale 5 median wall-clock speedup from mGFD v0.13.2 to v0.13.3 across all 20 lakes and 9 PDE families at fourth order with matched numerical accuracy.</figcaption>
</figure>

### What changed between `v0.13.2` and `v0.13.3`

All speedups stay in pure Python + Numba + CuPy (`py3-none-any.whl`) with zero public API changes:

- Native CUDA C `RawModule` kernels wrapped in CUDA Graphs eliminate Python/CuPy dispatch overhead inside GPU `NativeAMG` V-cycles (`0.827 ms` -> `0.197 ms`, `4.20x` faster) and the 4-iteration Jacobi-BiCGSTAB wave velocity filter (`4.87x` faster), cutting Scale 5 CUDA transient runtimes by `2.63x` to `3.44x`.
- Pre-allocated CPU and CUDA Krylov workspaces (`_krylov.py`), pure-Numba dense LU coarse AMG (`n_c <= 400`), and deterministic Hybrid Block-Parallel Symmetric Gauss-Seidel (enabled for `nnz >= 450,000` with block locality `>= 0.80`) eliminate OpenMP/OpenBLAS contention and speed up CPU `NativeAMG` by `2.09x` to `3.54x` on Scale 5 transients.
- Batched KD-tree queries with closed-form 2x2 Numba PCA normals (`24x` faster) and direct `O(nnz)` CSR row splicing in ghost-node Neumann elimination (`7.8x` faster) cut assembly overhead on fine irregular domains.
- In `CloudGenerator`, a Numba-compiled 2D Bridson Poisson-disk sampler, exact polyline segment distance kernels, buffered CSV export, and rasterized scatter plots (`>10,000` nodes) cut a 12-case 5-lake benchmark from `152.85 s` to `5.58 s` (`27.4x` overall; `22x` to `183x` on natural clouds; `0.0e+00` diff on all 153,933 regular nodes).

## `v0.13.1` vs `v0.13.2`: accuracy and stability leap

Running `python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot` compares all 9 PDE families side by side at both second and fourth spatial order (20-lake medians, CPU):

| PDE family | `O2` `v0.13.1` | `O2` `v0.13.2` | `O2` gain | `O4` `v0.13.1` | `O4` `v0.13.2` | `O4` gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` | `1.11e-04` | `1.31e-06` | `84.9x` | `6.44e-11` | `6.44e-11` | `1.00x` |
| `Poisson_Neumann` | `2.25e-02` | `9.34e-06` | `2,408x` | `2.02e-02` | `5.80e-07` | `34,797x` |
| `Perturbation` | `2.55e-06` | `2.24e-06` | `1.14x` | `7.82e-07` | `7.82e-07` | `1.00x` |
| `Heat` | `8.65e-06` | `2.05e-07` | `42.2x` | `1.07e-07` | `9.16e-11` | `1,172x` |
| `Heat_Neumann` | `5.71e-04` | `2.46e-06` | `233x` | `4.67e-04` | `1.18e-07` | `3,955x` |
| `Advection_Diffusion` | `1.27e-05` | `8.52e-07` | `14.9x` | `1.49e-07` | `1.75e-09` | `85.6x` |
| `Advection_Reaction_Diffusion` | `2.28e-05` | `5.17e-07` | `44.0x` | `5.46e-10` | `4.30e-10` | `1.27x` |
| `Wave` | `1.46e-03` | `1.19e-06` | `1,227x` | `3.97e+15` | `8.58e-08` | `4.6e+22x` (stabilized) |
| `Wave_Neumann` | `1.48e-02` | `4.94e-06` | `2,993x` | `2.62e-01` | `3.29e-07` | `796,971x` |

<figure class="mgfd-figure" markdown="block">
![Scale 5 accuracy comparison v0.13.1 vs v0.13.2](../figures/fig_compare_v0.13.1_vs_v0.13.2.png)
<figcaption markdown="span">Fig 3b. Scale 5 median RMSE improvement factor from mGFD v0.13.1 to v0.13.2 across all 20 lakes and 9 PDE families. Hatched bar indicates stabilization of the v0.13.1 fourth-order Wave blowup.</figcaption>
</figure>

### What changed between `v0.13.1` and `v0.13.2`

Every accuracy jump in the table maps to one specific numerical improvement:

- Cubic error cancellation on non-symmetric `O(h^2)` interior stars lifted second-order Dirichlet convergence slopes from `~1.05` to `2.13`–`2.26`, cutting `Poisson O2` by `84.9x`, `Heat O2` by `42.2x`, and `Advection_Reaction_Diffusion O2` by `44.0x`.
- Parameter-free ghost-node Neumann elimination (`apply_ghost_neumann`) plus separated-boundary quadratic and corner-bisector normals cut `Poisson_Neumann` error by `2,408x` (`O2`) and `34,797x` (`O4`), and `Heat_Neumann` by `233x` (`O2`) and `3,955x` (`O4`).
- Automatic `BDF4` parabolic integration (`time_scheme="auto"`) removed the second-order Crank-Nicolson temporal floor on `O(h^4)` problems, improving `Heat O4` by `1,172x` and `Advection_Diffusion O4` by `85.6x`.
- The third-order real resolvent velocity filter $F_3$ (`wave_filter=True`, `symmetric=False`, $\beta = 0.25$) stabilized `Wave O4` from `3.97e+15` down to `8.58e-08` (order `3.16`), improved `Wave O2` by `1,227x` (removing the diffusive accuracy penalty of forced symmetrization), and cut `Wave_Neumann O4` by `796,971x` to `3.29e-07` (order `4.03`).

## Comparing versions locally

Any archived snapshot under `results/history/<tag>/` (or the live `latest` directory under `results/metrics/`) can be compared from the terminal. `--metric auto` plots wall-clock speedup when accuracy matches and RMSE gain otherwise:

```bash
python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot
python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot
```

Next: examine the Biharmonic, $h$-adaptivity, and `NativeAMG` scaling studies in [Focused Scientific Studies](studies.md).
