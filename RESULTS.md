<div align="center">

# Experimental Results (mGFD v0.13.1)

*Validation of second- and fourth-order mGFD stencils, adaptivity, and Algebraic Multigrid across 20 real-world lakes and 5 refinement scales*

</div>

This report summarizes the full experimental validation of `mGFD v0.13.1` on the **100 regenerated geographic point clouds** (20 real lakes $\times$ 5 uniform refinement scales) cataloged in [DATASETS.md](DATASETS.md). The suite comprises **5,770 numerical simulations** with zero execution errors: a primary benchmark of **4,590 runs** spanning 9 canonical PDE families across 20 lakes and Scales 1 through 5 (`3,600 CPU + 990 CUDA`), paired with **1,180 runs** across three targeted scientific studies on the five representative lakes (fourth-order Biharmonic operators across Scales 1 to 5, meshless $h$-adaptivity, and `NativeAMG` scalability across Scales 1 to 5).

All raw metrics live in `results/metrics/`, all analytical figures and preview snapshots live in `results/figures/`, and the 100 pre-generated lake point clouds plus Scale 2 visual assets (`results/showcase/`) are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186); or regenerated locally via `codes/run_benchmark.py`).

## 1. Master 20-Lake $\times$ 5-Scale Benchmark (4,590 Runs)

Each of the 9 PDE benchmarks in [problems.py](codes/problems.py) is solved across all 20 lakes and Scales 1 through 5 under four CPU configurations (`o2_spsolve`, `o2_amg`, `o4_spsolve`, `o4_amg`) plus CUDA `NativeAMG` on all five scales for the five representative lakes and at Scales 4 and 5 for all 20 lakes.

### Scale 5 Accuracy and Runtime Across All 9 PDE Families

Median values over all 20 lake geometries at Scale 5 (median $N = 36{,}501$ nodes), compiled from [benchmark_summary_by_problem.csv](results/metrics/benchmark_summary_by_problem.csv) and [convergence_orders.csv](results/metrics/convergence_orders.csv):

| PDE Family | Runs | O2 RMSE | O4 RMSE | O4 Gain vs O2 | 5-Scale $p$ (O4) | Scale 5 CPU `spsolve` (O4) | Scale 5 CPU `AMG` (O4) | Scale 5 CUDA `AMG` (O4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | 510 | `1.114e-04` | **`6.435e-11`** | **1.50Mx** | `3.96` | `2.037 s` | `0.971 s` (`2.10x`) | **`0.789 s`** (`2.58x`) |
| **Poisson_Neumann** (Mixed) | 510 | `2.249e-02` | **`2.017e-02`** | `1.0x` | `1.16` | `1.872 s` | `1.059 s` (`1.77x`) | **`0.967 s`** (`1.94x`) |
| **Perturbation** ($D=10^{-5}$) | 510 | `2.550e-06` | **`7.822e-07`** | **3.6x** | `1.11` | **`8.829 s`** | `13.33 s` | `11.59 s` |
| **Heat** (Dirichlet) | 510 | `8.649e-06` | **`1.073e-07`** | **90.1x** | `1.87` | `17.35 s` | `55.13 s` | **`14.93 s`** (`1.16x`) |
| **Heat_Neumann** (Mixed) | 510 | `5.713e-04` | **`4.672e-04`** | `0.8x` | `1.24` | `9.021 s` | `32.48 s` | **`8.864 s`** (`1.02x`) |
| **Advection_Diffusion** | 510 | `1.266e-05` | **`1.494e-07`** | **88.9x** | `1.97` | `47.48 s` | `113.34 s` | **`24.42 s`** (`1.94x`) |
| **Advection_Reaction_Diffusion** | 510 | `2.276e-05` | **`5.463e-10`** | **37.8kx** | `3.60` | `85.91 s` | `209.42 s` | **`38.59 s`** (`2.23x`) |
| **Wave** (Dirichlet) | 510 | **`1.461e-03`** | `3.969e+15`* | -* | -* | `57.46 s` | `39.40 s` (`1.46x`) | **`14.49 s`** (`3.97x`) |
| **Wave_Neumann** (Mixed) | 510 | **`1.479e-02`** | `2.621e-01`* | -* | -* | `24.95 s` | `17.06 s` (`1.46x`) | **`5.388 s`** (`4.63x`) |

\* *Note on undamped hyperbolic `Wave` and `Wave_Neumann` at* $`O(h^4)`$: *see Subsection 1.2 for the spectral explanation and verified production settings.*

<div align="center">
  <img src="results/figures/fig1_convergence_o2_vs_o4.png" alt="Spatial convergence across 20 lakes and 5 scales" width="940"><br/>
  <sub><em>Fig 1. Log-log spatial convergence across all 9 PDE families and Scales 1 to 5 (median and interquartile range over 20 lakes), comparing O(h<sup>2</sup>) and O(h<sup>4</sup>) mGFD stencils.</em></sub>
</div>

### 1.1 Accuracy of Row-Scaled Moore-Penrose SVD Stencils

`mGFD` operates directly with parameter-free, row-scaled Moore-Penrose SVD Taylor stencils, maintaining clean monotonic convergence across all five scales and all 20 lakes. At `spatial_order=2`, every single one of the **2,295** runs across all 9 PDE families and 5 scales converges with zero divergences.

At `spatial_order=4`, 14-monomial Taylor stencils drive `Poisson` median RMSE down to **`6.44e-11`** across all 20 lakes (a **1.50Mx** median reduction over `O(h^2)`, peaking at **8.00Mx** on `Ladoga`, with median log-log slope $p = 4.20$). On `Advection_Reaction_Diffusion`, fourth-order stencils reach **`5.46e-10`** (**37.8kx** median gain, up to **128.9kx** on `Malawi`, median slope $p = 3.69$). On transient `Heat` and `Advection_Diffusion`, fourth-order spatial accuracy reaches **`1.07e-07`** (**90.1x** median gain, up to **457x** on `Ness`) and **`1.49e-07`** (**88.9x** median gain, up to **170x** on `Ness`), with slopes near $p \approx 1.95$ set by the second-order Crank-Nicolson time integrator. On `Poisson_Neumann` ($`u = 2e^{2x+y} \in [2, 40]`$) and `Heat_Neumann`, all 20 lakes converge smoothly across all five scales to `2.02e-02` (relative $`L_2 \approx 0.23\%`$) and `4.67e-04`.

<div align="center">
  <img src="results/figures/fig2_accuracy_gain_heatmap.png" alt="Scale 5 20-lake x 9-PDE accuracy gain heatmap" width="920"><br/>
  <sub><em>Fig 2. Scale 5 accuracy improvement factor (RMSE of O(h<sup>2</sup>) divided by RMSE of O(h<sup>4</sup>)) across all 20 lakes and 9 PDE families.</em></sub>
</div>

### 1.2 Spectral Boundary of Unsymmetrized $`O(h^4)`$ on Long-Horizon Hyperbolic Waves

At `spatial_order=2`, Conservative Laplacian Symmetrization enforces $`K_{\Omega\Omega} = K_{\Omega\Omega}^T \le 0`$ while preserving full interior-to-boundary entries $`K_{\Omega\Gamma}`$, so every eigenvalue satisfies $`\operatorname{Im}(\lambda) \equiv 0`$. Across all **200** second-order `Wave` runs and **200** second-order `Wave_Neumann` runs (20 lakes $\times$ 5 scales, reaching over 5,000 time steps at Scale 5), zero geometries diverge; `Wave` `O(h^2)` drops monotonically to **`1.46e-03`** at Scale 5 with `CUDA NativeAMG` achieving **3.29x** speedup (`10.64 s` vs `35.00 s`).

At `spatial_order=4`, outer-ring stencil coefficients carry alternating signs and cannot be conservatively symmetrized without sacrificing $`O(h^4)`$ consistency. Direct eigenvalue checks on Scale 3 to Scale 5 clouds confirm that although $`\max \operatorname{Re}(\lambda) < 0`$ holds everywhere (guaranteeing unconditional stability for elliptic and parabolic PDEs), directed $k$-NN asymmetry leaves complex conjugate eigenvalues $`\lambda = -\mu \pm i \omega_{\text{im}}`$ whose square root $`\operatorname{Re}(\sqrt{c^2 \lambda}) > 0`$ grows exponentially over long undamped horizons. In `v0.13.1`, second-order mGFD with Conservative Laplacian Symmetrization (`spatial_order=2, symmetric=True`) is the verified production configuration for long-horizon undamped hyperbolic wave propagation on irregular clouds.

## 2. Focused Scientific Studies (1,180 Runs on 5 Representative Lakes)

### 2.1 Study 1: Fourth-Order Biharmonic Operators and Coupled BVP (100 Runs, Scales 1–5)

Using $u(x, y) = \sin(\pi x)\sin(\pi y)$, `run_studies.py` evaluates direct 14-term ($\nabla^4 u = 4\pi^4 u$) and 15-term ($\nabla^4 u + 3u$) operator assembly alongside the coupled simply-supported Biharmonic BVP ($\nabla^2 v = f$, $\nabla^2 u = v$) across all five scales on the five representative lakes ([study_biharmonic.csv](results/metrics/study_biharmonic.csv)).

| Mode | Spatial Order | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct $\nabla^4 u$ (14-term, rel. $L_2$) | `O(h^4)` | `3.893e-02` | `2.617e-02` | `1.484e-02` | `7.927e-03` | **`3.192e-03`** |
| Direct $\nabla^4 u + 3u$ (15-term, rel. $L_2$) | `O(h^4)` | `3.864e-02` | `2.597e-02` | `1.473e-02` | `7.867e-03` | **`3.168e-03`** |
| Coupled BVP (RMSE) | `O(h^2)` | `2.286e-04` | `1.662e-04` | `1.141e-04` | `7.903e-05` | `4.115e-05` |
| Coupled BVP (RMSE) | **`O(h^4)`** | `3.630e-07` | `7.117e-08` | `1.269e-08` | `1.401e-09` | **`8.156e-11`** |

Direct fourth-derivative evaluation converges steadily from `3.89%` (Scale 1) to `0.319%` (Scale 5) without auxiliary variables. For the coupled simply-supported BVP, `O(h^4)` reaches median RMSE **`8.16e-11`** (relative $L_2 = 1.59 \times 10^{-10}$) at Scale 5 in `1.45 s` with `NativeAMG`, **504,555x** more accurate than `O(h^2)` (`4.12e-05`) on the same clouds.

<div align="center">
  <img src="results/figures/fig3_biharmonic_convergence.png" alt="Biharmonic operator and BVP convergence across Scales 1 to 5" width="880"><br/>
  <sub><em>Fig 3. Direct 14-term and 15-term Biharmonic operator accuracy (left) and coupled simply-supported Biharmonic BVP convergence (right) across Scales 1 to 5 on the five representative lakes.</em></sub>
</div>

### 2.2 Study 2: Meshless $h$-Adaptivity on a Localized Peak (80 Runs)

A stationary Poisson problem with a sharp interior Gaussian peak $`u(x, y) = \exp\!\left(-80[(x - x_c)^2 + (y - y_c)^2]\right)`$ tests `Solver.solve_adaptive(dorfler_theta=0.45, indicator="combined")` starting from Scale 1 against uniform refinement across Scales 1 to 4 ([study_adaptivity.csv](results/metrics/study_adaptivity.csv)).

On `Patzcuaro`, fourth-order adaptive refinement (`N = 1,049` at Level 3, `N = 1,321` at Level 4) reaches `RMSE = 8.15e-05`–`9.48e-05`, surpassing uniform second-order Scale 4 (`RMSE = 2.98e-04`, `N = 8,993`) by over **3x** with **6.8x to 8.6x fewer nodes** and zero exterior leakage around the four internal islands. Across all five representative lakes, adaptive `O(h^2)` surpasses uniform `O(h^2)` Scale 2 (`2.13e-03` at `N = 1,285` vs `2.33e-03` at `N = 1,661`), and adaptive `O(h^4)` cuts median peak error (`max_abs_error`) from `1.54e-03` (`N = 818`) to `6.75e-04` (`N = 1,321`).

<div align="center">
  <img src="results/figures/fig4_h_adaptivity_efficiency.png" alt="Meshless h-adaptivity efficiency" width="940"><br/>
  <sub><em>Fig 4. Solution RMSE versus total node count N comparing Dörfler h-adaptivity against uniform refinement across all five representative lakes.</em></sub>
</div>

<div align="center">
  <img src="results/figures/preview_patzcuaro_h_adaptivity.png" alt="Patzcuaro adaptive node refinement" width="880"><br/>
  <sub><em>Fig 5. Local node clustering around the &alpha; = 80 Gaussian peak on Lake Patzcuaro (4 islands), preserving strict interior containment with zero exterior node leakage.</em></sub>
</div>

### 2.3 Study 3: Linear Solver and `NativeAMG` Scaling Across Scales 1–5 (1,000 Runs)

To profile solver crossover across all five representative geometries (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**), [study_amg_scaling.csv](results/metrics/study_amg_scaling.csv) compares CPU `spsolve`, CPU `Krylov + ILU`, CPU `NativeAMG`, and CUDA `NativeAMG` across Scales 1 through 5 on five PDEs at both `O(h^2)` and `O(h^4)` (`1,000 / 1,000 ok`). At Scale 5, transient horizons use $t \in [0, 0.1]$ identically across all four solvers; Figure 6 plots amortized time per step (`compute_time_s / t_steps`) so scaling slopes remain directly comparable across scales.

#### Scale 5 Median Runtime and Speedup vs CPU `spsolve` (`O(h^4)`, 5 Representative Lakes, $N_{\text{med}} = 36{,}702$)

| PDE Family | CPU `spsolve` | CPU `Krylov+ILU` | CPU `NativeAMG` | CUDA `NativeAMG` | Best Speedup vs `spsolve` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Poisson** (Dirichlet) | `1.436 s` | `2.178 s` (438 it) | `0.692 s` (19 it) | **`0.527 s`** (28 it) | **2.72x** (CUDA AMG) / **2.07x** (CPU AMG) |
| **Poisson_Neumann** (Mixed) | `1.427 s` | `2.912 s` (671 it) | `0.685 s` (23 it) | **`0.496 s`** (34 it) | **2.87x** (CUDA AMG) / **2.08x** (CPU AMG) |
| **Perturbation** ($D=10^{-5}$) | `3.399 s` | **`3.165 s`** (2 it) | `8.671 s` (378 it) | `5.149 s` (1,314 it) | **1.07x** (CPU BiCGSTAB+ILU) |
| **Heat** (Dirichlet, 36 steps) | `1.585 s` (`45.1 ms/st`) | `2.672 s` (`74.2 ms/st`) | `3.541 s` (`109.5 ms/st`) | **`1.410 s`** (`39.3 ms/st`) | **1.12x** (CUDA AMG) |
| **Wave** (Dirichlet, 125 steps) | `2.707 s` (`21.7 ms/st`) | `2.247 s` (`19.2 ms/st`) | `2.128 s` (`18.7 ms/st`) | **`1.109 s`** (`8.9 ms/st`) | **2.44x** (CUDA AMG) |

On full-horizon Scale 5 runs across all 20 lakes (Figure 7), `CUDA NativeAMG` outperforms `CPU spsolve` on **8 of the 9 PDE families** at `O(h^4)`: **4.63x** on `Wave_Neumann`, **3.97x** on `Wave`, **2.58x** on `Poisson`, **2.23x** on `Advection_Reaction_Diffusion`, **1.94x** on `Advection_Diffusion` and `Poisson_Neumann`, **1.16x** on `Heat`, and **1.02x** on `Heat_Neumann`. At `O(h^2)` Scale 5, `CUDA NativeAMG` reaches **3.29x** on `Wave`, **2.27x** on `Wave_Neumann`, **2.01x** on `Advection_Reaction_Diffusion`, **1.82x** on `Advection_Diffusion`, and **1.59x** on `Poisson`. On strongly non-symmetric upwind `Perturbation` ($D = 10^{-5}$), `CPU BiCGSTAB + ILU` solves Scale 5 in **2 iterations** (`3.17 s`), remaining the fastest iterative choice for advection-dominated stationary layers.

<div align="center">
  <img src="results/figures/fig5_amg_scaling_cpu_vs_gpu.png" alt="Linear solver and AMG scaling across Scales 1 to 5" width="940"><br/>
  <sub><em>Fig 6. Amortized time per step across Scales 1 to 5 (median over the five representative lakes) for O(h<sup>2</sup>) (top) and O(h<sup>4</sup>) (bottom).</em></sub>
</div>

<div align="center">
  <img src="results/figures/fig6_cpu_vs_cuda_speedup.png" alt="Scale 5 AMG speedup vs spsolve across 9 PDEs" width="940"><br/>
  <sub><em>Fig 7. Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 9 PDE families and 20 lakes.</em></sub>
</div>

## 3. Curated Visual Gallery (`results/showcase/` Archive)

Scale 2 reference media (196 files across **Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**) are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) and can be fetched via `python3 codes/download_data.py --with-showcase` or regenerated locally via `codes/run_benchmark.py`. Each lake directory contains 3D perspective and top-view PNGs plus ParaView `.vtp` surfaces for the three stationary PDEs, and MP4 animations plus final-state PNG snapshots for all six transient PDEs.

<div align="center">
  <img src="results/figures/preview_zirahuen_poisson_o4.png" alt="Zirahuen Poisson O(h^4)" width="440">
  <img src="results/figures/preview_huron_wave_o4.png" alt="Huron Wave O(h^4) final state" width="440"><br/>
  <sub><em>Fig 8. Curated Scale 2 O(h<sup>4</sup>) solutions from the visual archive: stationary Poisson on Zirahuen (left) and transient Wave final state on Huron with three interior islands (right).</em></sub>
</div>
