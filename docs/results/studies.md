# Focused Scientific Studies (`1,180` Runs)

Alongside the 20-lake primary benchmark, `codes/run_studies.py` runs three targeted experiments across five representative basins (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**): fourth-order Biharmonic operators (`100` runs), meshless $h$-adaptivity (`80` runs), and multi-solver `NativeAMG` scaling (`1,000` runs). All `1,180` runs finished with zero errors.

## Study 1: fourth-order Biharmonic operators (`100` runs)

Using $u(x, y) = \sin(\pi x)\sin(\pi y)$, `study_biharmonic.csv` tests direct 14-term ($\nabla^4 u = 4\pi^4 u$) and 15-term ($\nabla^4 u + 3u$) operator assembly alongside the coupled simply-supported Biharmonic BVP ($\nabla^2 v = f$, $\nabla^2 u = v$) across Scales 1 through 5:

| Mode | Spatial order | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct $\nabla^4 u$ (14-term, rel. $L_2$) | `O(h^4)` | `3.893e-02` | `2.617e-02` | `1.484e-02` | `7.927e-03` | `3.192e-03` |
| Direct $\nabla^4 u + 3u$ (15-term, rel. $L_2$) | `O(h^4)` | `3.864e-02` | `2.597e-02` | `1.473e-02` | `7.867e-03` | `3.168e-03` |
| Coupled BVP (RMSE) | `O(h^2)` | `7.258e-05` | `3.295e-05` | `1.377e-05` | `5.503e-06` | `1.329e-06` |
| Coupled BVP (RMSE) | `O(h^4)` | `3.630e-07` | `7.117e-08` | `1.269e-08` | `1.401e-09` | `8.158e-11` |

Direct fourth-derivative evaluation converges steadily from `3.89%` (Scale 1) to `0.319%` (Scale 5) with no auxiliary variables, assembling in `0.284 s` at Scale 5 (**3.12x** faster than `v0.13.2`). On the coupled BVP, `O(h^4)` reaches median RMSE `8.16e-11` at Scale 5 in `1.22 s` with `NativeAMG`, **16,291x** sharper than `O(h^2)` on the same clouds.

<figure class="mgfd-figure" markdown="block">
![Biharmonic operator and BVP convergence across Scales 1 to 5](../figures/fig3_biharmonic_convergence.png)
<figcaption markdown="span">Fig 4. Direct 14-term and 15-term Biharmonic accuracy (left) and coupled simply-supported BVP convergence (right) across Scales 1 to 5 on five representative lakes.</figcaption>
</figure>

## Study 2: meshless $h$-adaptivity on a sharp peak (`80` runs)

A stationary Poisson problem with a sharp interior Gaussian peak $u(x, y) = \exp(-80[(x - x_c)^2 + (y - y_c)^2])$ compares `Solver.solve_adaptive(dorfler_theta=0.45, indicator="combined")` starting from Scale 1 against uniform refinement across Scales 1 to 4 (`study_adaptivity.csv`).

On `Patzcuaro`, fourth-order adaptive refinement (`N = 1,051` at Level 3, `N = 1,322` at Level 4) achieves `RMSE = 9.19e-05` to `9.40e-05`, surpassing uniform second-order Scale 4 (`RMSE = 1.36e-04`, `N = 8,993`) using **6.8x to 8.6x fewer nodes** with zero points leaking outside shorelines or inside the four islands.

<figure class="mgfd-figure" markdown="block">
![Meshless h-adaptivity efficiency across five lakes](../figures/fig4_h_adaptivity_efficiency.png)
<figcaption markdown="span">Fig 5. Solution RMSE versus total node count N comparing Dörfler h-adaptivity against uniform refinement across all five representative lakes.</figcaption>
</figure>

<figure class="mgfd-figure" markdown="block">
![Adaptive node clustering on Lake Patzcuaro](../figures/preview_patzcuaro_h_adaptivity.png)
<figcaption markdown="span">Fig 6. Local node clustering around the &alpha; = 80 Gaussian peak on Lake Patzcuaro (4 islands), keeping strict interior containment with zero exterior leakage.</figcaption>
</figure>

## Study 3: `NativeAMG` CPU vs CUDA scaling (`1,000` runs)

`study_amg_scaling.csv` compares CPU `spsolve`, CPU `Krylov + ILU`, CPU `NativeAMG`, and CUDA `NativeAMG` across Scales 1 to 5 on five PDEs at both `O(h^2)` and `O(h^4)` (`1,000 / 1,000 ok`). Transient problems run over the identical horizon $t \in [0, 0.1]$ on every solver.

Median Scale 5 runtimes at `O(h^4)` over the five representative lakes ($N_{\text{med}} = 36{,}702$):

| PDE family | CPU `spsolve` | CPU `Krylov+ILU` | CPU `NativeAMG` | CUDA `NativeAMG` | Fastest vs `spsolve` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | `1.481 s` | `1.473 s` (436 it) | `0.530 s` (20 it) | `0.446 s` (29 it) | `3.32x` CUDA / `2.79x` CPU AMG |
| `Poisson_Neumann` (Mixed) | `1.352 s` | `2.182 s` (868 it) | `0.609 s` (25 it) | `0.499 s` (29 it) | `2.71x` CUDA / `2.22x` CPU AMG |
| `Perturbation` ($D=10^{-5}$) | `3.171 s` | `3.040 s` (2 it) | `5.099 s` (550 it) | `3.259 s` (1,530 it) | `1.04x` CPU BiCGSTAB+ILU |
| `Heat` (36 steps) | `2.444 s` (`67.9 ms/st`) | `3.052 s` (`84.8 ms/st`) | `2.515 s` (`69.9 ms/st`) | `1.069 s` (`29.7 ms/st`) | `2.28x` CUDA AMG |
| `Wave` (125 steps) | `5.625 s` (`45.0 ms/st`) | `4.261 s` (`34.1 ms/st`) | `2.762 s` (`22.1 ms/st`) | `1.167 s` (`9.3 ms/st`) | `4.82x` CUDA / `2.04x` CPU AMG |

Across full-horizon Scale 5 runs on all 20 lakes (Fig. 8), `CUDA NativeAMG` beats `CPU spsolve` on **all 9 PDE families** at both `O(h^4)` (peaking at `12.21x` on `Wave` and `9.90x` on `Wave_Neumann`) and `O(h^2)` (`8.84x` `Wave`, `7.12x` `Wave_Neumann`). On strongly non-symmetric upwind `Perturbation` ($D = 10^{-5}$), `CPU BiCGSTAB + ILU` solves Scale 5 in 2 iterations (`3.04 s`).

<figure class="mgfd-figure" markdown="block">
![Linear solver and AMG scaling across Scales 1 to 5](../figures/fig5_amg_scaling_cpu_vs_gpu.png)
<figcaption markdown="span">Fig 7. Amortized time per step across Scales 1 to 5 (median over the five representative lakes) for O(h<sup>2</sup>) (top) and O(h<sup>4</sup>) (bottom).</figcaption>
</figure>

<figure class="mgfd-figure" markdown="block">
![Scale 5 AMG speedup vs spsolve across 9 PDEs](../figures/fig6_cpu_vs_cuda_speedup.png)
<figcaption markdown="span">Fig 8. Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 20 lakes and 9 PDE families.</figcaption>
</figure>

## Scale 2 visual archive previews

The full Scale 2 visual collection (196 PNG, MP4, and ParaView `.vtp` files across five lakes) is archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) and downloadable via `python3 codes/download_data.py --with-showcase`.

<figure class="mgfd-figure" markdown="block">
<div class="mgfd-figure-grid-2" markdown="span">
![Zirahuen Poisson O4 solution](../figures/preview_zirahuen_poisson_o4.png)
![Huron Wave O4 final state](../figures/preview_huron_wave_o4.png)
</div>
<figcaption markdown="span">Fig 9. Curated Scale 2 O(h<sup>4</sup>) fields from the visual archive: stationary Poisson on Zirahuen (left) and transient Wave final state on Lake Huron with three interior islands (right).</figcaption>
</figure>
