<div align="center">

# Experimental Results (mGFD v0.13.0)

*Validation of smooth radial kernels, fourth-order reconstruction, adaptivity, and Algebraic Multigrid across 20 real-world lakes and 5 refinement scales*

</div>

This report summarizes the full experimental validation of `mGFD v0.13.0` on the **100 regenerated geographic point clouds** (20 real lakes $\times$ 5 uniform refinement scales) cataloged in [DATASETS.md](DATASETS.md). The suite comprises **7,270 numerical simulations** with zero execution errors: a primary benchmark of **5,490 runs** spanning 9 canonical PDE families across 20 lakes and Scales 1 through 5 (`4,500 CPU + 990 CUDA`), paired with **1,780 runs** across four targeted scientific studies on the five representative lakes (radial weight kernels, fourth-order Biharmonic operators across Scales 1 to 5, meshless $h$-adaptivity, and `NativeAMG` scalability across Scales 1 to 5).

All raw metrics live in `results/metrics/`, all analytical figures and preview snapshots live in `results/figures/`, and the full 196-file Scale 2 visual archive (`results/showcase/`, PNG, MP4, and ParaView VTP files across **Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**) is archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186); or regenerated locally via `codes/run_benchmark.py`).

## 1. Master 20-Lake $\times$ 5-Scale Benchmark (5,490 Runs)

Each of the 9 PDE benchmarks in [problems.py](codes/problems.py) is solved across all 20 lakes and Scales 1 through 5 under five CPU configurations (`o2_unweighted_spsolve`, `o2_wendland_c4_spsolve`, `o2_wendland_c4_amg`, `o4_wendland_c4_spsolve`, `o4_wendland_c4_amg`) plus CUDA `NativeAMG` on all five scales for the five representative lakes and at Scales 4 and 5 for all 20 lakes.

### Scale 5 Accuracy and Runtime Across All 9 PDE Families

Median values over all 20 lake geometries at Scale 5 (median $N = 36{,}501$ nodes), compiled from [benchmark_summary_by_problem.csv](results/metrics/benchmark_summary_by_problem.csv) and [convergence_orders.csv](results/metrics/convergence_orders.csv):

| PDE Family | Runs | O2 Unweighted RMSE | O2 Wendland C4 RMSE | O4 Wendland C4 RMSE | O4 Gain vs O2 Unw. | 5-Scale $p$ (O4) | Scale 5 CPU `spsolve` (O4) | Scale 5 CPU `AMG` (O4) | Scale 5 CUDA `AMG` (O4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | 610 | `1.444e-04` | `8.384e-06` | **`7.419e-11`** | **1.95Mx** | `3.88` | `2.350 s` | `1.578 s` (`1.49x`) | **`1.437 s`** (`1.64x`) |
| **Poisson_Neumann** (Mixed) | 610 | **`2.650e-02`** | `2.813e-02` | `2.923e-02` | `0.9x` | `1.47` | `2.341 s` | `1.549 s` (`1.51x`) | **`1.540 s`** (`1.52x`) |
| **Perturbation** ($D=10^{-5}$) | 610 | `6.805e-06` | `8.745e-07` | **`5.546e-07`** | **12.3x** | `0.70` | **`13.196 s`** | `130.93 s` | `19.653 s` |
| **Heat** (Dirichlet) | 610 | `4.810e-05` | `5.875e-07` | **`1.078e-07`** | **446.4x** | `1.88` | `18.001 s` | `55.968 s` | **`12.799 s`** (`1.41x`) |
| **Heat_Neumann** (Mixed) | 610 | `1.098e-03` | `9.937e-04` | **`9.855e-04`** | `1.1x` | `1.79` | `10.031 s` | `33.494 s` | **`8.299 s`** (`1.21x`) |
| **Advection_Diffusion** | 610 | `5.564e-05` | `1.177e-06` | **`1.488e-07`** | **374.0x** | `1.91` | `47.981 s` | `110.40 s` | **`25.702 s`** (`1.87x`) |
| **Advection_Reaction_Diffusion** | 610 | `1.568e-04` | `1.711e-06` | **`2.619e-10`** | **599kx** | `3.66` | `87.327 s` | `197.66 s` | **`39.313 s`** (`2.22x`) |
| **Wave** (Dirichlet) | 610 | `9.100e-03` | **`7.496e-03`** | `2.501e+14`* | -* | -* | `76.061 s` | `55.276 s` (`1.38x`) | **`24.018 s`** (`3.17x`) |
| **Wave_Neumann** (Mixed) | 610 | `1.902e-02` | **`1.242e-02`** | `2.711e+00`* | -* | -* | `30.227 s` | `26.342 s` (`1.15x`) | **`16.043 s`** (`1.88x`) |

\* *Note on undamped hyperbolic `Wave` and `Wave_Neumann` at* $`O(h^4)`$: *see Subsection 1.2 for the spectral explanation and verified production settings.*

<div align="center">
  <img src="results/figures/fig1_convergence_o2_vs_o4.png" alt="Spatial convergence across 20 lakes and 5 scales" width="940"><br/>
  <sub><em>Fig 1. Log-log spatial convergence across all 9 PDE families and Scales 1 to 5 (median and interquartile range over 20 lakes), comparing O(h<sup>2</sup>) Unweighted, O(h<sup>2</sup>) Wendland C4, and O(h<sup>4</sup>) Wendland C4.</em></sub>
</div>

### 1.1 Accuracy Gains from Smooth Kernels and Fourth-Order Stencils

Adding Scale 5 ($N_{\text{med}} = 36{,}501$) exposes a sharp contrast between unweighted and smooth-kernel stencils at fine resolutions. Unweighted second-order stencils stall or even tick upward at Scale 5 on `Heat` (`1.12e-05` to `4.81e-05`) and `Advection_Reaction_Diffusion` (`6.90e-05` to `1.57e-04`) because uniform weights give distant star neighbors disproportionate influence near irregular boundary layers. Replacing unweighted stencils with `wendland_c4` restores clean monotonic convergence across all five scales, cutting Scale 5 error by **17.2x** on `Poisson`, **47.3x** on `Advection_Diffusion`, **81.9x** on `Heat`, and **91.6x** on `Advection_Reaction_Diffusion`.

Moving to `spatial_order=4` with `wendland_c4` drives `Poisson` median RMSE down to **`7.42e-11`** across all 20 lakes (a **1.95Mx** median reduction over unweighted `O(h^2)`, peaking at **29.32Mx** on `Malawi` and **25.23Mx** on `Baikal`, with log-log slope $p = 4.12$ on the median curve). On `Advection_Reaction_Diffusion`, fourth-order stencils reach **`2.62e-10`** (**599kx** median gain, up to **5.56Mx** on `Malawi`, median slope $p = 4.11$). On transient `Heat` and `Advection_Diffusion`, fourth-order spatial accuracy hits **`1.08e-07`** (**446x** median gain, up to **18kx** on `Ness`) and **`1.49e-07`** (**374x** median gain, up to **6,464x** on `Baikal`), with slopes near $p \approx 1.93$ set by the second-order Crank-Nicolson time integrator. On `Poisson_Neumann` ($`u = 2e^{2x+y} \in [2, 40]`$) and `Heat_Neumann`, all 20 lakes converge smoothly across all five scales to `2.65e-02` (relative $`L_2 \approx 0.25\%`$) and `9.86e-04`, governed by the first-order M-matrix normal flux stencil.

<div align="center">
  <img src="results/figures/fig2_accuracy_gain_heatmap.png" alt="Scale 5 20-lake x 9-PDE accuracy gain heatmap" width="920"><br/>
  <sub><em>Fig 2. Scale 5 accuracy improvement factor (RMSE of O(h<sup>2</sup>) Unweighted divided by RMSE of O(h<sup>4</sup>) Wendland C4) across all 20 lakes and 9 PDE families.</em></sub>
</div>

### 1.2 Spectral Boundary of Unsymmetrized $`O(h^4)`$ on Long-Horizon Hyperbolic Waves

At `spatial_order=2`, Conservative Laplacian Symmetrization enforces $`K_{\text{cons}} = K_{\text{cons}}^T \le 0`$ so every eigenvalue satisfies $`\operatorname{Im}(\lambda) \equiv 0`$. Across all **200** second-order `Wave` runs and **200** second-order `Wave_Neumann` runs (20 lakes $\times$ 5 scales $\times$ 2 kernels, reaching over 5,000 time steps at Scale 5), not a single geometry diverges; `Wave` `O(h^2)` `wendland_c4` drops monotonically from `2.03e-02` (Scale 1) to `7.50e-03` (Scale 5).

At `spatial_order=4`, outer-ring stencil weights carry alternating signs and cannot be clipped to $W \ge 0$, so graph-Laplacian symmetrization is bypassed. Direct eigenvalue checks on Scale 4 and Scale 5 clouds confirm that although $`\max \operatorname{Re}(\lambda) < 0`$ holds everywhere (guaranteeing unconditional stability for elliptic and parabolic PDEs), directed $k$-NN asymmetry leaves complex conjugate eigenvalues $`\lambda = -\mu \pm i \omega_{\text{im}}`$ whose square root $`\operatorname{Re}(\sqrt{\lambda}) > 0`$ grows exponentially over long undamped horizons. At Scale 5, this affects both `Wave` (`2.50e+14`) and `Wave_Neumann` (`2.71e+00`). In `v0.13.0`, second-order `wendland_c4` with Conservative Laplacian Symmetrization is therefore the verified production configuration for undamped hyperbolic wave propagation on irregular clouds.

## 2. Focused Scientific Studies (1,780 Runs on 5 Representative Lakes)

### 2.1 Study 1: Six-Kernel Radial Weight Ablation (600 Runs)

All six weight kernels (`unweighted`, `inverse_distance`, `wendland_c2`, `wendland_c4`, `cubic_spline`, `quartic_spline`) were evaluated across the five representative lakes on five PDEs at Scales 2 and 3 ([study_weight_kernels.csv](results/metrics/study_weight_kernels.csv)).

| Spatial Order | Weight Kernel | `Poisson` | `Poisson_Neumann` | `Heat` | `Advection_Diffusion` | `Wave` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `O(h^2)` | `unweighted` | `4.014e-04` | `1.815e-01` | `2.542e-05` | `1.511e-04` | `1.431e-02` |
| `O(h^2)` | `inverse_distance` | `4.493e-04` | `1.882e-01` | `2.252e-05` | `3.340e-05` | `1.350e-02` |
| `O(h^2)` | `quartic_spline` | `2.399e-04` | `2.004e-01` | `1.115e-05` | `2.158e-05` | `1.217e-02` |
| `O(h^2)` | `cubic_spline` | `1.949e-04` | `2.015e-01` | `8.967e-06` | `1.969e-05` | `1.195e-02` |
| `O(h^2)` | `wendland_c2` | `1.323e-04` | `1.885e-01` | `6.007e-06` | `1.727e-05` | `1.169e-02` |
| `O(h^2)` | **`wendland_c4`** | **`5.789e-05`** | `1.963e-01` | **`2.945e-06`** | **`1.109e-05`** | **`1.133e-02`** |
| `O(h^4)` | `unweighted` | `7.400e-09` | `1.967e-01` | `8.878e-07` | `1.663e-06` | `4.495e-01` |
| `O(h^4)` | `wendland_c2` | **`5.601e-09`** | `1.834e-01` | `8.849e-07` | `1.413e-06` | `1.097e-02` |
| `O(h^4)` | **`wendland_c4`** | `9.710e-09` | **`1.479e-01`** | **`8.838e-07`** | **`1.412e-06`** | **`1.091e-02`** |

At second order, `wendland_c4` achieves the lowest error on every Dirichlet PDE, cutting error by **6.9x** on `Poisson`, **8.6x** on `Heat`, and **13.6x** on `Advection_Diffusion` relative to `unweighted`. At fourth order, smooth compact decay cuts Scale 3 `Wave` error **41.2x** compared to unweighted quartic stencils (`4.50e-01` down to `1.09e-02`).

<div align="center">
  <img src="results/figures/fig3_weight_kernel_ablation.png" alt="Radial weight kernel ablation at Scale 3" width="940"><br/>
  <sub><em>Fig 3. Scale 3 median RMSE across the six radial weight kernels for O(h<sup>2</sup>) and O(h<sup>4</sup>) over the five representative lakes.</em></sub>
</div>

### 2.2 Study 2: Fourth-Order Biharmonic Operators and Coupled BVP (100 Runs, Scales 1–5)

Using $u(x, y) = \sin(\pi x)\sin(\pi y)$, `run_studies.py` evaluates direct 14-term ($\nabla^4 u = 4\pi^4 u$) and 15-term ($\nabla^4 u + 3u$) operator assembly alongside the coupled simply-supported Biharmonic BVP ($\nabla^2 v = f$, $\nabla^2 u = v$) across all five scales on the five representative lakes ([study_biharmonic.csv](results/metrics/study_biharmonic.csv)).

| Mode | Spatial Order | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct $\nabla^4 u$ (14-term, rel. $L_2$) | `O(h^4)` | `2.464e-02` | `2.009e-02` | `1.160e-02` | `5.034e-03` | **`2.161e-03`** |
| Direct $\nabla^4 u + 3u$ (15-term, rel. $L_2$) | `O(h^4)` | `2.445e-02` | `1.994e-02` | `1.151e-02` | `4.996e-03` | **`2.145e-03`** |
| Coupled BVP (RMSE) | `O(h^2)` | `8.376e-05` | `2.403e-05` | `1.459e-05` | `5.917e-06` | `2.359e-06` |
| Coupled BVP (RMSE) | **`O(h^4)`** | `1.383e-06` | `9.694e-08` | `1.259e-08` | `9.934e-10` | **`8.292e-11`** |

Direct fourth-derivative evaluation converges steadily from `2.46%` (Scale 1) to `0.216%` (Scale 5, $p = 1.48$) without auxiliary variables. For the coupled simply-supported BVP, `O(h^4)` reaches median RMSE **`8.29e-11`** (relative $L_2 = 1.62 \times 10^{-10}$) at Scale 5, **28,450x** more accurate than `O(h^2)` (`2.36e-06`) on the same clouds.

<div align="center">
  <img src="results/figures/fig4_biharmonic_convergence.png" alt="Biharmonic operator and BVP convergence across Scales 1 to 5" width="880"><br/>
  <sub><em>Fig 4. Direct 14-term and 15-term Biharmonic operator accuracy (left) and coupled simply-supported Biharmonic BVP convergence (right) across Scales 1 to 5 on the five representative lakes.</em></sub>
</div>

### 2.3 Study 3: Meshless $h$-Adaptivity on a Localized Peak (80 Runs)

A stationary Poisson problem with a sharp interior Gaussian peak $`u(x, y) = \exp\!\left(-80[(x - x_c)^2 + (y - y_c)^2]\right)`$ tests `Solver.solve_adaptive(dorfler_theta=0.45, indicator="combined")` starting from Scale 1 against uniform refinement across Scales 1 to 4 ([study_adaptivity.csv](results/metrics/study_adaptivity.csv)).

On `Patzcuaro`, fourth-order adaptive refinement (`N = 1,321` at Level 4) reaches `RMSE = 5.00e-05`, surpassing uniform second-order Scale 4 (`RMSE = 5.71e-05`, `N = 8,993`) with **6.8x fewer nodes** and zero exterior leakage around the four internal islands. Across all five representative lakes, adaptive `O(h^4)` cuts median peak error (`max_abs_error`) from `1.58e-03` (`N = 818`) to `3.87e-04` (`N = 1,049`) by Level 3. Beyond Level 3, repeated pure insertion without local Lloyd re-relaxation increases spacing anisotropy across coarse-fine transitions, causing unweighted global RMSE to plateau while uniform `O(h^4)` continues dropping smoothly to `4.44e-07` at `N = 8,951`.

<div align="center">
  <img src="results/figures/fig5_h_adaptivity_efficiency.png" alt="Meshless h-adaptivity efficiency" width="940"><br/>
  <sub><em>Fig 5. Solution RMSE versus total node count N comparing Dörfler h-adaptivity against uniform refinement across all five representative lakes.</em></sub>
</div>

<div align="center">
  <img src="results/figures/preview_patzcuaro_h_adaptivity.png" alt="Patzcuaro adaptive node refinement" width="880"><br/>
  <sub><em>Fig 6. Local node clustering around the &alpha; = 80 Gaussian peak on Lake Patzcuaro (4 islands), preserving strict interior containment with zero exterior node leakage.</em></sub>
</div>

### 2.4 Study 4: Linear Solver and `NativeAMG` Scaling Across Scales 1–5 (1,000 Runs)

To profile solver crossover across all five representative geometries (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**), [study_amg_scaling.csv](results/metrics/study_amg_scaling.csv) compares CPU `spsolve`, CPU `Krylov + ILU`, CPU `NativeAMG`, and CUDA `NativeAMG` across Scales 1 through 5 on five PDEs at both `O(h^2)` and `O(h^4)` (`1,000 / 1,000 ok`). At Scale 5, transient horizons use $t \in [0, 0.1]$ identically across all four solvers; Figure 7 therefore plots amortized time per step (`compute_time_s / t_steps`) so scaling slopes remain directly comparable across scales.

#### Scale 5 Median Runtime and Speedup vs CPU `spsolve` (`O(h^4)`, 5 Representative Lakes, $N_{\text{med}} = 36{,}702$)

| PDE Family | CPU `spsolve` | CPU `Krylov+ILU` | CPU `NativeAMG` | CUDA `NativeAMG` | Best Speedup vs `spsolve` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | `1.447 s` | `2.579 s` (580 it) | `0.746 s` (20 it) | **`0.574 s`** (31 it) | **2.52x** (CUDA AMG) / **1.94x** (CPU AMG) |
| **Poisson_Neumann** (Mixed) | `1.447 s` | `3.661 s` (1,104 it) | `0.732 s` (22 it) | **`0.559 s`** (34 it) | **2.59x** (CUDA AMG) / **1.98x** (CPU AMG) |
| **Perturbation** ($D=10^{-5}$) | `3.490 s` | **`3.076 s`** (2 it) | `11.49 s` (549 it) | `7.649 s` (1,775 it) | **1.13x** (CPU BiCGSTAB+ILU) |
| **Heat** (Dirichlet, 34 steps) | `1.574 s` (`45.0 ms/st`) | `2.546 s` (`82.1 ms/st`) | `3.477 s` (`115.0 ms/st`) | **`1.298 s`** (`38.9 ms/st`) | **1.21x** (CUDA AMG) |
| **Wave** (Dirichlet, 174 steps) | `3.430 s` (`19.6 ms/st`) | `3.036 s` (`18.2 ms/st`) | `3.156 s` (`18.9 ms/st`) | **`1.329 s`** (`7.7 ms/st`) | **2.58x** (CUDA AMG) |

On full-horizon Scale 5 runs across all 20 lakes (Figure 8), `CUDA NativeAMG` outperforms `CPU spsolve` on **8 of the 9 PDE families** at `O(h^4)`: **3.17x** on `Wave`, **2.22x** on `Advection_Reaction_Diffusion`, **1.88x** on `Wave_Neumann`, **1.87x** on `Advection_Diffusion`, **1.64x** on `Poisson`, **1.52x** on `Poisson_Neumann`, **1.41x** on `Heat`, and **1.21x** on `Heat_Neumann`. On `Wave O(h^4)` in Study 4, warm-started `CUDA NativeAMG` converges in 1 iteration per step and climbs only **2.3x** in per-step time (`3.35` to `7.66 ms/step`) across a **45x** jump in node count, whereas `CPU spsolve` climbs **81.7x** (`0.24` to `19.60 ms/step`). On strongly non-symmetric upwind `Perturbation` ($D = 10^{-5}$), `CPU BiCGSTAB + ILU` solves Scale 5 in **2 iterations** (`3.08 s`), remaining the fastest iterative choice for advection-dominated stationary layers.

<div align="center">
  <img src="results/figures/fig6_amg_scaling_cpu_vs_gpu.png" alt="Linear solver and AMG scaling across Scales 1 to 5" width="940"><br/>
  <sub><em>Fig 7. Amortized time per step across Scales 1 to 5 (median over the five representative lakes) for O(h<sup>2</sup>) (top) and O(h<sup>4</sup>) (bottom).</em></sub>
</div>

<div align="center">
  <img src="results/figures/fig7_cpu_vs_cuda_speedup.png" alt="Scale 5 AMG speedup vs spsolve across 9 PDEs" width="940"><br/>
  <sub><em>Fig 8. Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 9 PDE families and 20 lakes.</em></sub>
</div>

## 3. Curated Visual Gallery (`results/showcase/` Archive)

Scale 2 reference media (`o4_wendland_c4_amg`, 196 files across **Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**) are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186), `mGFD-v0.13.0-showcase-media.tar.gz`) and can be fetched via `python3 codes/download_data.py --with-showcase` or regenerated locally via `codes/run_benchmark.py`. Each lake directory contains 3D perspective and top-view PNGs plus ParaView `.vtp` surfaces for the three stationary PDEs, and MP4 animations plus final-state PNG snapshots for all six transient PDEs.

<div align="center">
  <img src="results/figures/preview_zirahuen_poisson_o4.png" alt="Zirahuen Poisson O(h^4)" width="440">
  <img src="results/figures/preview_huron_wave_o4.png" alt="Huron Wave O(h^4) final state" width="440"><br/>
  <sub><em>Fig 9. Curated Scale 2 O(h<sup>4</sup>) Wendland C4 solutions from the Zenodo visual archive: stationary Poisson on Zirahuen (left) and transient Wave final state on Huron with three interior islands (right).</em></sub>
</div>
