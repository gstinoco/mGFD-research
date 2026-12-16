<div align="center">

# Experimental Results (mGFD v0.13.3)

*Validation of second- and fourth-order mGFD stencils, ghost-node Neumann elimination, automatic BDF4, third-order resolvent wave filtering, adaptivity, Algebraic Multigrid, and CPU/CUDA acceleration across 20 real-world lakes and 5 refinement scales*

</div>

This report summarizes the full experimental validation of `mGFD v0.13.3` on the **100 regenerated geographic point clouds** (20 real lakes $\times$ 5 uniform refinement scales) cataloged in [DATASETS.md](DATASETS.md). The suite comprises **5,770 numerical simulations** with zero execution errors: a primary benchmark of **4,590 runs** spanning 9 canonical PDE families across 20 lakes and Scales 1 through 5 (`3,600 CPU + 990 CUDA`), paired with **1,180 runs** across three targeted scientific studies on the five representative lakes (fourth-order Biharmonic operators across Scales 1 to 5, meshless $h$-adaptivity, and `NativeAMG` scalability across Scales 1 to 5). Across the 4,590 primary runs, `v0.13.3` lowers aggregate compute time from `80,577.1 s` to `38,400.4 s` (**2.10x faster overall**, **1.98x on CPU**, and **3.12x on CUDA**) while matching `v0.13.2` numerical accuracy (median RMSE ratio `1.000000` across all mutually converged runs).

Active metrics live in `results/metrics/`, historical release snapshots with provenance metadata live under `results/history/` (`v0.13.1/`, `v0.13.2/`, and `v0.13.3/`), analytical figures live in `results/figures/`, and the 100 pre-generated lake point clouds plus Scale 2 visual assets (`results/showcase/`) are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186); or regenerated locally via `codes/run_benchmark.py`).

## 1. Master 20-Lake $\times$ 5-Scale Benchmark (4,590 Runs)

Each of the 9 PDE benchmarks in [problems.py](codes/problems.py) is solved across all 20 lakes and Scales 1 through 5 under four CPU configurations (`o2_spsolve`, `o2_amg`, `o4_spsolve`, `o4_amg`) plus CUDA `NativeAMG` on all five scales for the five representative lakes and at Scales 4 and 5 for all 20 lakes.

### Scale 5 Accuracy and Runtime Across All 9 PDE Families

Median values over all 20 lake geometries at Scale 5 (median $N = 36{,}501$ nodes), compiled from [benchmark_summary_by_problem.csv](results/metrics/benchmark_summary_by_problem.csv) and [convergence_orders.csv](results/metrics/convergence_orders.csv):

| PDE Family | Runs | O2 RMSE | O4 RMSE | O4 Gain vs O2 | 5-Scale $p$ (O4) | Scale 5 CPU `spsolve` (O4) | Scale 5 CPU `AMG` (O4) | Scale 5 CUDA `AMG` (O4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | 510 | `1.312e-06` | **`6.435e-11`** | **17.7kx** | `3.96` | `2.485 s` | `1.372 s` (`1.81x`) | **`0.951 s`** (`2.61x`) |
| **Poisson_Neumann** (Mixed) | 510 | `9.338e-06` | **`5.795e-07`** | **8.3x** | `4.75` | `2.492 s` | `1.505 s` (`1.66x`) | **`1.017 s`** (`2.45x`) |
| **Perturbation** ($D=10^{-5}$) | 510 | `2.242e-06` | **`7.822e-07`** | **3.2x** | `1.11` | `11.74 s` | `14.66 s` | **`5.00 s`** (`2.35x`) |
| **Heat** (Dirichlet) | 510 | `2.048e-07` | **`9.157e-11`** | **2,227x** | `3.37` | `20.00 s` | `39.15 s` | **`6.72 s`** (`2.98x`) |
| **Heat_Neumann** (Mixed) | 510 | `2.456e-06` | **`1.181e-07`** | **5.8x** | `4.43` | `11.90 s` | `28.87 s` | **`5.05 s`** (`2.36x`) |
| **Advection_Diffusion** | 510 | `8.516e-07` | **`1.746e-09`** | **432x** | `3.66` | `47.17 s` | `82.32 s` | **`11.38 s`** (`4.14x`) |
| **Advection_Reaction_Diffusion** | 510 | `5.168e-07` | **`4.295e-10`** | **856x** | `3.69` | `90.04 s` | `137.75 s` | **`17.64 s`** (`5.10x`) |
| **Wave** (Dirichlet) | 510 | `1.190e-06` | **`8.578e-08`** | **16.7x** | `3.16` | `198.65 s` | `96.54 s` (`2.06x`) | **`16.27 s`** (`12.21x`) |
| **Wave_Neumann** (Mixed) | 510 | `4.941e-06` | **`3.288e-07`** | **6.5x** | `4.03` | `90.39 s` | `50.59 s` (`1.79x`) | **`9.13 s`** (`9.90x`) |

<div align="center">
  <img src="results/figures/fig1_convergence_o2_vs_o4.png" alt="Spatial convergence across 20 lakes and 5 scales" width="940"><br/>
  <sub><em>Fig 1. Log-log spatial convergence across all 9 PDE families and Scales 1 to 5 (median and interquartile range over 20 lakes), comparing O(h<sup>2</sup>) and O(h<sup>4</sup>) mGFD stencils.</em></sub>
</div>

### 1.1 Accuracy of Row-Scaled Moore-Penrose SVD Stencils, Ghost-Node Neumann, and Auto-BDF4

`mGFD` operates directly with parameter-free, row-scaled Moore-Penrose SVD Taylor stencils, maintaining monotonic convergence across all five scales and all 20 lakes. All **4,590** primary runs (`2,295 O(h^2)` and `2,295 O(h^4)`) finish with zero execution errors and zero divergences. At `spatial_order=2`, cubic error cancellation on non-symmetric interior stars lifts empirical convergence orders from ~1.05 to `2.13`–`2.26` across Dirichlet elliptic, parabolic, and hyperbolic benchmarks.

At `spatial_order=4`, 14-monomial Taylor stencils drive `Poisson` median RMSE down to **`6.44e-11`** (up to `115kx` below `O(h^2)` on `Ladoga`, median curve slope $p = 4.20$). Automatic `BDF4` time integration (`time_scheme="auto"`) removes the second-order Crank-Nicolson temporal ceiling on parabolic problems: `Heat` reaches **`9.16e-11`** (`2,227x` below `O(h^2)`, up to `3,474x` on `Malawi`), `Advection_Diffusion` reaches **`1.75e-09`** (`432x` below `O(h^2)`, up to `1,064x` on `Baikal`), and `Advection_Reaction_Diffusion` reaches **`4.30e-10`** (`856x` below `O(h^2)`, up to `2,945x` on `Cuitzeo`).

Parameter-free ghost-node Neumann elimination (`apply_ghost_neumann`) paired with separated-boundary quadratic and corner-bisector normals transforms mixed Dirichlet-Neumann accuracy without expanding the $m \times m$ sparse matrix: `Poisson_Neumann` drops to **`9.34e-06`** at `O(h^2)` and **`5.80e-07`** at `O(h^4)` (relative $`L_2 = 6.32 \times 10^{-8}`$, reaching `1.45e-08` on `Malawi` and `2.53e-08` on `Zirahuen`), `Heat_Neumann` reaches **`2.46e-06`** at `O(h^2)` and **`1.18e-07`** at `O(h^4)` (reaching `3.16e-09` on `Malawi`), and `Wave_Neumann` reaches **`4.94e-06`** at `O(h^2)` and **`3.29e-07`** at `O(h^4)` (reaching `1.14e-08` on `Malawi` and `1.49e-08` on `Ness`).

<div align="center">
  <img src="results/figures/fig2_accuracy_gain_heatmap.png" alt="Scale 5 20-lake x 9-PDE accuracy gain heatmap" width="920"><br/>
  <sub><em>Fig 2. Scale 5 accuracy improvement factor (RMSE of O(h<sup>2</sup>) divided by RMSE of O(h<sup>4</sup>)) across all 20 lakes and 9 PDE families.</em></sub>
</div>

### 1.2 Performance Comparison (`v0.13.2` vs `v0.13.3`)

Both complete metric snapshots live in `results/history/v0.13.2/` and `results/history/v0.13.3/` and are compared via `python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot`. `v0.13.3` replaces high-overhead Python and CuPy launch paths with pre-allocated Krylov workspaces, zero-OpenBLAS Numba coarse LU and Hybrid Block-Parallel Symmetric Gauss-Seidel, native CUDA C `RawModule` CUDA Graph AMG V-cycles and 4-iteration Jacobi-BiCGSTAB wave filters, batched KD-tree normals, direct CSR ghost-Neumann row splicing, and Numba Bridson 2D Poisson-disk sampling in `CloudGenerator`.

At Scale 5 (20-lake median `O(h^4)` compute time, with median RMSE ratio `1.000000` and median $|\Delta p| = 0.000000$ across all 4,572 mutually converged runs):

| PDE Family | CPU `spsolve` (`v0.13.2` -> `v0.13.3`) | CPU `AMG` (`v0.13.2` -> `v0.13.3`) | CUDA `AMG` (`v0.13.2` -> `v0.13.3`) | `O4` RMSE Parity |
| :--- | :---: | :---: | :---: | :---: |
| **Poisson** | `2.84 s` -> `2.48 s` (**1.14x**) | `1.48 s` -> `1.37 s` (**1.08x**) | `1.10 s` -> `0.95 s` (**1.16x**) | `1.00x` |
| **Poisson_Neumann** | `3.03 s` -> `2.49 s` (**1.22x**) | `2.03 s` -> `1.51 s` (**1.35x**) | `2.54 s` -> `1.02 s` (**2.50x**) | `1.00x` |
| **Perturbation** | `11.79 s` -> `11.74 s` (`1.00x`) | `17.29 s` -> `14.66 s` (**1.18x**) | `13.16 s` -> `5.00 s` (**2.63x**) | `1.00x` |
| **Heat** | `30.06 s` -> `20.00 s` (**1.50x**) | `90.99 s` -> `39.15 s` (**2.32x**) | `23.09 s` -> `6.72 s` (**3.44x**) | `1.00x` |
| **Heat_Neumann** | `18.26 s` -> `11.90 s` (**1.53x**) | `60.64 s` -> `28.87 s` (**2.10x**) | `17.22 s` -> `5.05 s` (**3.41x**) | `1.00x` |
| **Advection_Diffusion** | `78.75 s` -> `47.17 s` (**1.67x**) | `172.15 s` -> `82.32 s` (**2.09x**) | `37.32 s` -> `11.38 s` (**3.28x**) | `1.00x` |
| **Advection_Reaction_Diffusion** | `132.53 s` -> `90.04 s` (**1.47x**) | `315.64 s` -> `137.75 s` (**2.29x**) | `49.06 s` -> `17.64 s` (**2.78x**) | `1.00x` |
| **Wave** | `322.16 s` -> `198.65 s` (**1.62x**) | `341.34 s` -> `96.54 s` (**3.54x**) | `54.11 s` -> `16.27 s` (**3.33x**) | `1.00x` |
| **Wave_Neumann** | `132.12 s` -> `90.39 s` (**1.46x**) | `150.23 s` -> `50.59 s` (**2.97x**) | `31.12 s` -> `9.13 s` (**3.41x**) | `1.00x` |

<div align="center">
  <img src="results/figures/fig_compare_v0.13.2_vs_v0.13.3.png" alt="Scale 5 compute speedup comparison v0.13.2 vs v0.13.3" width="900"><br/>
  <sub><em>Fig 3a. Scale 5 median wall-clock speedup from mGFD v0.13.2 to v0.13.3 across all 20 lakes and 9 PDE families at fourth order with matched numerical accuracy.</em></sub>
</div>

In controlled 12-case `CloudGenerator` benchmarks across five lakes (`Zirahuen`, `Patzcuaro`, `Ness`, `Huron`, `Titicaca`), total cloud generation time drops from `152.85 s` to `5.58 s` (**27.4x faster overall**): **22x to 183x faster** on natural Poisson-disk clouds (cutting 31k-node `Patzcuaro` from `49.91 s` to `1.68 s`) and **1.8x to 3.9x faster** on regular clouds with `0.0e+00` coordinate and classification difference across all 153,933 nodes.

### 1.3 Accuracy Comparison (`v0.13.1` vs `v0.13.2`)

Both complete metric snapshots are stored in `results/history/v0.13.1/` and `results/history/v0.13.2/` and compared directly via `python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot`. At Scale 5 (20-lake median RMSE, CPU):

| PDE Family | `O2` `v0.13.1` | `O2` `v0.13.2` | `O2` Gain | `O4` `v0.13.1` | `O4` `v0.13.2` | `O4` Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** | `1.11e-04` | **`1.31e-06`** | **84.9x** | `6.44e-11` | `6.44e-11` | `1.00x` |
| **Poisson_Neumann** | `2.25e-02` | **`9.34e-06`** | **2,408x** | `2.02e-02` | **`5.80e-07`** | **34,797x** |
| **Perturbation** | `2.55e-06` | **`2.24e-06`** | **1.14x** | `7.82e-07` | `7.82e-07` | `1.00x` |
| **Heat** | `8.65e-06` | **`2.05e-07`** | **42.2x** | `1.07e-07` | **`9.16e-11`** | **1,172x** |
| **Heat_Neumann** | `5.71e-04` | **`2.46e-06`** | **233x** | `4.67e-04` | **`1.18e-07`** | **3,955x** |
| **Advection_Diffusion** | `1.27e-05` | **`8.52e-07`** | **14.9x** | `1.49e-07` | **`1.75e-09`** | **85.6x** |
| **Advection_Reaction_Diffusion** | `2.28e-05` | **`5.17e-07`** | **44.0x** | `5.46e-10` | **`4.30e-10`** | **1.27x** |
| **Wave** | `1.46e-03` | **`1.19e-06`** | **1,227x** | `3.97e+15` | **`8.58e-08`** | **`4.6e+22x`** (stabilized) |
| **Wave_Neumann** | `1.48e-02` | **`4.94e-06`** | **2,993x** | `2.62e-01` | **`3.29e-07`** | **796,971x** |

<div align="center">
  <img src="results/figures/fig_compare_v0.13.1_vs_v0.13.2.png" alt="Scale 5 accuracy comparison v0.13.1 vs v0.13.2" width="900"><br/>
  <sub><em>Fig 3b. Scale 5 median RMSE improvement factor from mGFD v0.13.1 to v0.13.2 across all 20 lakes and 9 PDE families.</em></sub>
</div>

### 1.4 Third-Order Real Resolvent Filtering on Long-Horizon Hyperbolic Waves

On unstructured $k$-NN clouds, directional neighbor stars make the discrete spatial Laplacian $K$ slightly non-symmetric ($K \ne K^T$). Even when every eigenvalue lies in the open left half-plane ($\max \operatorname{Re}(\lambda) < 0$), high-frequency grid modes form complex pairs $\lambda = -\mu \pm i \omega$ with growth rate $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$. In `v0.13.1`, second-order runs suppressed this instability with `symmetric=True` (trading $O(h^2)$ accuracy down to `1.46e-03`). Unsymmetrized `O(h^4)` runs blew up on Scale 5 (`3.97e+15`).

Starting in `v0.13.2`, implicit hyperbolic solves default to the unsymmetrized Taylor SVD operator (`symmetric=False`), trapezoidal Newmark-$\beta$ ($\beta = 0.25$), and a parameter-free third-order real resolvent velocity filter (`wave_filter=True`):

$$F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v}, \qquad R = (I - \tau_f K)^{-1}, \qquad \tau_f = \frac{h_{\text{avg}}^2}{c^2}.$$

Because $F_3(\lambda) = 1 + (\tau_f \lambda)^3 / (1 - \tau_f \lambda)^3 = 1 - O((k h_{\text{avg}})^6)$ per step, physical waves accumulate $O(h^5)$ global filter error (below both $O(h^2)$ and $O(h^4)$ spatial truncation error) while high-frequency grid modes decay at rate $O(c/h)$. Across all **1,020** primary `Wave` and `Wave_Neumann` runs (20 lakes $\times$ 5 scales, CPU `spsolve`, CPU `NativeAMG`, and CUDA `NativeAMG`), zero geometries diverge:

- `Wave` `O(h^2)` drops monotonically from `8.23e-05` (Scale 1) to **`1.19e-06`** (Scale 5, max `1.50e-05` over all 20 lakes, median order `2.24`), a **1,227x** improvement over `v0.13.1`.
- `Wave` `O(h^4)` drops monotonically from `2.69e-05` (Scale 1) to **`8.58e-08`** (Scale 5, down to `7.34e-09` on `Baikal` and `7.37e-09` on `Malawi`, max `5.58e-07` across all 20 lakes, median order `3.16`), delivering **16.7x** median gain (up to `29x`) over `O(h^2)`.
- `Wave_Neumann` combines `F_3` with ghost-node elimination to reach **`4.94e-06`** at `O(h^2)` (order `3.05`, **2,993x** below `v0.13.1`) and **`3.29e-07`** at `O(h^4)` (order `4.03`, **796,971x** below `v0.13.1`, down to `1.14e-08` on `Malawi` and `1.49e-08` on `Ness`).
- On `CUDA NativeAMG`, the constant $O(1)$ condition number of $A_f = I_{\text{pde}}(I - \tau_f K) + I_D + I_{\text{fb}} K$ is solved through a captured 4-iteration CUDA Graph Jacobi-BiCGSTAB kernel without building a second AMG hierarchy, giving **12.21x** speedup on `Wave` `O(h^4)` (`16.27 s` vs `198.65 s`) and **9.90x** on `Wave_Neumann` `O(h^4)` (`9.13 s` vs `90.39 s`). Under the benchmark default iterative tolerance `tol=1e-9` across several thousand Scale 5 time steps, accumulated iterative residual floors CUDA `O(h^4)` RMSE at `1.51e-06` (`Wave`) and `1.67e-06` (`Wave_Neumann`); tightening `tol` recovers the `1e-8` direct-solver floor when required. At `spatial_order=2`, optional Conservative Laplacian Symmetrization (`symmetric=True`) remains available for strictly symmetric interior matrices.

## 2. Focused Scientific Studies (1,180 Runs on 5 Representative Lakes)

### 2.1 Study 1: Fourth-Order Biharmonic Operators and Coupled BVP (100 Runs, Scales 1–5)

Using $u(x, y) = \sin(\pi x)\sin(\pi y)$, `run_studies.py` evaluates direct 14-term ($\nabla^4 u = 4\pi^4 u$) and 15-term ($\nabla^4 u + 3u$) operator assembly alongside the coupled simply-supported Biharmonic BVP ($\nabla^2 v = f$, $\nabla^2 u = v$) across all five scales on the five representative lakes ([study_biharmonic.csv](results/metrics/study_biharmonic.csv)).

| Mode | Spatial Order | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct $\nabla^4 u$ (14-term, rel. $L_2$) | `O(h^4)` | `3.893e-02` | `2.617e-02` | `1.484e-02` | `7.927e-03` | **`3.192e-03`** |
| Direct $\nabla^4 u + 3u$ (15-term, rel. $L_2$) | `O(h^4)` | `3.864e-02` | `2.597e-02` | `1.473e-02` | `7.867e-03` | **`3.168e-03`** |
| Coupled BVP (RMSE) | `O(h^2)` | `7.258e-05` | `3.295e-05` | `1.377e-05` | `5.503e-06` | `1.329e-06` |
| Coupled BVP (RMSE) | **`O(h^4)`** | `3.630e-07` | `7.117e-08` | `1.269e-08` | `1.401e-09` | **`8.158e-11`** |

Direct fourth-derivative evaluation converges steadily from `3.89%` (Scale 1) to `0.319%` (Scale 5) without auxiliary variables, assembling in `0.284 s` at Scale 5 (**3.12x** faster than `v0.13.2`). For the coupled simply-supported BVP, cubic error cancellation lowers `O(h^2)` RMSE by 31x compared to `v0.13.1` (to `1.33e-06`), while `O(h^4)` reaches median RMSE **`8.16e-11`** (relative $L_2 = 1.59 \times 10^{-10}$) at Scale 5 in `1.22 s` with `NativeAMG`, **16,291x** more accurate than `O(h^2)` on the same clouds.

<div align="center">
  <img src="results/figures/fig3_biharmonic_convergence.png" alt="Biharmonic operator and BVP convergence across Scales 1 to 5" width="880"><br/>
  <sub><em>Fig 4. Direct 14-term and 15-term Biharmonic operator accuracy (left) and coupled simply-supported Biharmonic BVP convergence (right) across Scales 1 to 5 on the five representative lakes.</em></sub>
</div>

### 2.2 Study 2: Meshless $h$-Adaptivity on a Localized Peak (80 Runs)

A stationary Poisson problem with a sharp interior Gaussian peak $`u(x, y) = \exp\!\left(-80[(x - x_c)^2 + (y - y_c)^2]\right)`$ tests `Solver.solve_adaptive(dorfler_theta=0.45, indicator="combined")` starting from Scale 1 against uniform refinement across Scales 1 to 4 ([study_adaptivity.csv](results/metrics/study_adaptivity.csv)).

On `Patzcuaro`, fourth-order adaptive refinement (`N = 1,051` at Level 3, `N = 1,322` at Level 4) reaches `RMSE = 9.19e-05`–`9.40e-05`, surpassing uniform second-order Scale 4 (`RMSE = 1.36e-04`, `N = 8,993`) with **6.8x to 8.6x fewer nodes** and zero exterior leakage around the four internal islands. Across all five representative lakes, adaptive `O(h^2)` surpasses uniform `O(h^2)` Scale 2 (`1.33e-03` at `N = 1,310` vs `2.20e-03` at `N = 1,661`), and adaptive `O(h^4)` cuts median peak error (`max_abs_error`) from `1.54e-03` (`N = 818`) to `7.28e-04` (`N = 1,322`).

<div align="center">
  <img src="results/figures/fig4_h_adaptivity_efficiency.png" alt="Meshless h-adaptivity efficiency" width="940"><br/>
  <sub><em>Fig 5. Solution RMSE versus total node count N comparing Dörfler h-adaptivity against uniform refinement across all five representative lakes.</em></sub>
</div>

<div align="center">
  <img src="results/figures/preview_patzcuaro_h_adaptivity.png" alt="Patzcuaro adaptive node refinement" width="880"><br/>
  <sub><em>Fig 6. Local node clustering around the &alpha; = 80 Gaussian peak on Lake Patzcuaro (4 islands), preserving strict interior containment with zero exterior node leakage.</em></sub>
</div>

### 2.3 Study 3: Linear Solver and `NativeAMG` Scaling Across Scales 1–5 (1,000 Runs)

To profile solver crossover across all five representative geometries (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**), [study_amg_scaling.csv](results/metrics/study_amg_scaling.csv) compares CPU `spsolve`, CPU `Krylov + ILU`, CPU `NativeAMG`, and CUDA `NativeAMG` across Scales 1 through 5 on five PDEs at both `O(h^2)` and `O(h^4)` (`1,000 / 1,000 ok`). At Scale 5, transient horizons use $t \in [0, 0.1]$ identically across all four solvers; Figure 7 plots amortized time per step (`compute_time_s / t_steps`) so scaling slopes remain directly comparable across scales.

#### Scale 5 Median Runtime and Speedup vs CPU `spsolve` (`O(h^4)`, 5 Representative Lakes, $N_{\text{med}} = 36{,}702$)

| PDE Family | CPU `spsolve` | CPU `Krylov+ILU` | CPU `NativeAMG` | CUDA `NativeAMG` | Best Speedup vs `spsolve` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | `1.481 s` | `1.473 s` (436 it) | `0.530 s` (20 it) | **`0.446 s`** (29 it) | **3.32x** (CUDA AMG) / **2.79x** (CPU AMG) |
| **Poisson_Neumann** (Mixed) | `1.352 s` | `2.182 s` (868 it) | `0.609 s` (25 it) | **`0.499 s`** (29 it) | **2.71x** (CUDA AMG) / **2.22x** (CPU AMG) |
| **Perturbation** ($D=10^{-5}$) | `3.171 s` | **`3.040 s`** (2 it) | `5.099 s` (550 it) | `3.259 s` (1,530 it) | **1.04x** (CPU BiCGSTAB+ILU) |
| **Heat** (Dirichlet, 36 steps) | `2.444 s` (`67.9 ms/st`) | `3.052 s` (`84.8 ms/st`) | `2.515 s` (`69.9 ms/st`) | **`1.069 s`** (`29.7 ms/st`) | **2.28x** (CUDA AMG) |
| **Wave** (Dirichlet, 125 steps) | `5.625 s` (`45.0 ms/st`) | `4.261 s` (`34.1 ms/st`) | `2.762 s` (`22.1 ms/st`) | **`1.167 s`** (`9.3 ms/st`) | **4.82x** (CUDA AMG) / **2.04x** (CPU AMG) |

On full-horizon Scale 5 runs across all 20 lakes (Figure 8), `CUDA NativeAMG` outperforms `CPU spsolve` on **all 9 PDE families** at both `O(h^4)` and `O(h^2)`. At `O(h^4)`, speedups reach **12.21x** on `Wave`, **9.90x** on `Wave_Neumann`, **5.10x** on `Advection_Reaction_Diffusion`, **4.14x** on `Advection_Diffusion`, **2.98x** on `Heat`, **2.61x** on `Poisson`, **2.45x** on `Poisson_Neumann`, **2.36x** on `Heat_Neumann`, and **2.35x** on `Perturbation`. At `O(h^2)` Scale 5, `CUDA NativeAMG` reaches **8.84x** on `Wave`, **7.12x** on `Wave_Neumann`, **5.29x** on `Advection_Reaction_Diffusion`, **4.40x** on `Advection_Diffusion`, **2.68x** on `Heat`, **2.50x** on `Heat_Neumann`, **2.41x** on `Perturbation`, **1.67x** on `Poisson_Neumann`, and **1.44x** on `Poisson`. On strongly non-symmetric upwind `Perturbation` ($D = 10^{-5}$), `CPU BiCGSTAB + ILU` solves Scale 5 in **2 iterations** (`3.04 s`), remaining the fastest CPU iterative option for advection-dominated stationary layers.

<div align="center">
  <img src="results/figures/fig5_amg_scaling_cpu_vs_gpu.png" alt="Linear solver and AMG scaling across Scales 1 to 5" width="940"><br/>
  <sub><em>Fig 7. Amortized time per step across Scales 1 to 5 (median over the five representative lakes) for O(h<sup>2</sup>) (top) and O(h<sup>4</sup>) (bottom).</em></sub>
</div>

<div align="center">
  <img src="results/figures/fig6_cpu_vs_cuda_speedup.png" alt="Scale 5 AMG speedup vs spsolve across 9 PDEs" width="940"><br/>
  <sub><em>Fig 8. Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 9 PDE families and 20 lakes.</em></sub>
</div>

## 3. Curated Visual Gallery (`results/showcase/` Archive)

Scale 2 reference media (196 files across **Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**) are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) and can be fetched via `python3 codes/download_data.py --with-showcase` or regenerated locally via `codes/run_benchmark.py`. Each lake directory contains 3D perspective and top-view PNGs plus ParaView `.vtp` surfaces for the three stationary PDEs, and MP4 animations plus final-state PNG snapshots for all six transient PDEs.

<div align="center">
  <img src="results/figures/preview_zirahuen_poisson_o4.png" alt="Zirahuen Poisson O(h^4)" width="440">
  <img src="results/figures/preview_huron_wave_o4.png" alt="Huron Wave O(h^4) final state" width="440"><br/>
  <sub><em>Fig 9. Curated Scale 2 O(h<sup>4</sup>) solutions from the visual archive: stationary Poisson on Zirahuen (left) and transient Wave final state on Huron with three interior islands (right).</em></sub>
</div>
