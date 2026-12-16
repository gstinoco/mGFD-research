# 9-PDE Convergence Matrix (`v0.13.3`)

Every release of `mGFD` is tested across **20 real-world lakes** and **5 uniform refinement scales** (`418` to `46,229` nodes; Scale 5 median `36,501` nodes). On `v0.13.3`, all **4,590 primary runs** (`3,600 CPU + 990 CUDA` on an AMD Ryzen 7 5700 + NVIDIA GeForce RTX 4060) finished with zero execution errors and zero divergences at both `spatial_order=2` and `spatial_order=4`. Total primary compute time dropped from `80,577.1 s` in `v0.13.2` to `38,400.4 s` (**2.10x faster overall** and **3.12x faster on CUDA**) while matching `v0.13.2` accuracy (median RMSE ratio `1.000000`).

## Plain-language takeaways

Four mechanisms explain the accuracy and speed measured across all 20 geometries:

1. Ghost-node Neumann elimination lowers mixed Dirichlet-Neumann errors on curved shores and islands to `5.80e-07` on `Poisson_Neumann`, `1.18e-07` on `Heat_Neumann`, and `3.29e-07` on `Wave_Neumann` without enlarging the sparse system.
2. Automatic `BDF4` parabolic stepping matches fourth-order time integration to fourth-order spatial stencils, pushing `Heat` median RMSE down to `9.16e-11` and `Advection_Diffusion` to `1.75e-09`.
3. Third-order resolvent wave filtering (`F3`) keeps undamped hyperbolic waves convergent on all 20 irregular lakes at both `O(h^2)` (`1.19e-06`) and `O(h^4)` (`8.58e-08`, reaching `7.34e-09` on `Baikal`).
4. Pre-allocated Krylov workspaces, zero-OpenBLAS Numba AMG kernels, and CUDA Graph GPU V-cycles and wave filters (`v0.13.3`) let `CUDA NativeAMG` beat `CPU spsolve` on all 9 PDE families at both orders (up to `12.21x` on `Wave O4`).

## Scale 5 accuracy and runtime (20-lake medians)

Medians over all 20 lakes at Scale 5 (median $N = 36{,}501$ nodes), compiled from `results/metrics/benchmark_summary_by_problem.csv` and `convergence_orders.csv`:

| PDE family | Runs | `O(h^2)` RMSE | `O(h^4)` RMSE | `O4` gain vs `O2` | 5-scale $p$ (`O4`) | CPU `spsolve` (`O4`) | CPU `AMG` (`O4`) | CUDA `AMG` (`O4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | 510 | `1.312e-06` | `6.435e-11` | `17.7kx` | `3.96` | `2.485 s` | `1.372 s` (`1.81x`) | `0.951 s` (`2.61x`) |
| `Poisson_Neumann` (Mixed) | 510 | `9.338e-06` | `5.795e-07` | `8.3x` | `4.75` | `2.492 s` | `1.505 s` (`1.66x`) | `1.017 s` (`2.45x`) |
| `Perturbation` ($D=10^{-5}$) | 510 | `2.242e-06` | `7.822e-07` | `3.2x` | `1.11` | `11.74 s` | `14.66 s` | `5.00 s` (`2.35x`) |
| `Heat` (Dirichlet) | 510 | `2.048e-07` | `9.157e-11` | `2,227x` | `3.37` | `20.00 s` | `39.15 s` | `6.72 s` (`2.98x`) |
| `Heat_Neumann` (Mixed) | 510 | `2.456e-06` | `1.181e-07` | `5.8x` | `4.43` | `11.90 s` | `28.87 s` | `5.05 s` (`2.36x`) |
| `Advection_Diffusion` | 510 | `8.516e-07` | `1.746e-09` | `432x` | `3.66` | `47.17 s` | `82.32 s` | `11.38 s` (`4.14x`) |
| `Advection_Reaction_Diffusion` | 510 | `5.168e-07` | `4.295e-10` | `856x` | `3.69` | `90.04 s` | `137.75 s` | `17.64 s` (`5.10x`) |
| `Wave` (Dirichlet) | 510 | `1.190e-06` | `8.578e-08` | `16.7x` | `3.16` | `198.65 s` | `96.54 s` (`2.06x`) | `16.27 s` (`12.21x`) |
| `Wave_Neumann` (Mixed) | 510 | `4.941e-06` | `3.288e-07` | `6.5x` | `4.03` | `90.39 s` | `50.59 s` (`1.79x`) | `9.13 s` (`9.90x`) |

<figure class="mgfd-figure" markdown="block">
![Spatial convergence across 20 lakes and 5 scales](../figures/fig1_convergence_o2_vs_o4.png)
<figcaption markdown="span">Fig 1. Log-log spatial convergence across all 9 PDE families and Scales 1 to 5 (median and interquartile range over 20 lakes), comparing O(h<sup>2</sup>) and O(h<sup>4</sup>) mGFD stencils.</figcaption>
</figure>

## Per-lake accuracy gain (`O(h^4)` vs `O(h^2)`)

At Scale 5, `spatial_order=4` beats `spatial_order=2` on every Dirichlet elliptic, parabolic, and hyperbolic problem across all 20 lakes: up to `115kx` on `Ladoga` (`Poisson`), `3,474x` on `Malawi` (`Heat`), `2,945x` on `Cuitzeo` (`Advection_Reaction_Diffusion`), `1,064x` on `Baikal` (`Advection_Diffusion`), and `29x` on `Wave` and `Wave_Neumann`. On smooth crater basins (`Alchichica`, `Ladoga`, `Santa Maria del Oro`, `Zirahuen`), fourth-order ghost-node Neumann elimination also reaches `652x` to `1,329x` gains over second order.

<figure class="mgfd-figure" markdown="block">
![Scale 5 accuracy gain heatmap across 20 lakes and 9 PDEs](../figures/fig2_accuracy_gain_heatmap.png)
<figcaption markdown="span">Fig 2. Scale 5 accuracy improvement factor (RMSE of O(h<sup>2</sup>) divided by RMSE of O(h<sup>4</sup>)) across all 20 lakes and 9 PDE families.</figcaption>
</figure>

??? note "Technical analysis: spectral stability of the F3 resolvent wave filter and CUDA tolerance floor"
    On unstructured $k$-NN clouds, directional neighbor stars make the raw spatial Laplacian $K$ slightly non-symmetric ($K \ne K^T$). Even when every eigenvalue satisfies $\max \operatorname{Re}(\lambda) < 0$, high-frequency grid modes appear as complex conjugate pairs $\lambda = -\mu \pm i \omega$ whose exact semi-discrete wave growth rate is $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$.

    Starting in `v0.13.2`, implicit hyperbolic solves default to `symmetric=False`, trapezoidal Newmark-$\beta$ ($\beta = 0.25$), and the third-order real resolvent velocity filter $F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v}$ with $R = (I - \tau_f K)^{-1}$ and $\tau_f = h_{\text{avg}}^2 / c^2$. Because $F_3(\lambda) = 1 - O((k h_{\text{avg}})^6)$ per step, physical waves accumulate only $O(h^5)$ global filter error while grid modes decay at $O(c/h)$. Across all 1,020 primary `Wave` and `Wave_Neumann` runs, zero lakes diverge (`Wave O4` worst lake at Scale 5 is `5.58e-07` on `Alchichica`, best is `7.34e-09` on `Baikal`; `Wave_Neumann O4` reaches `1.14e-08` on `Malawi`).

    On `CUDA NativeAMG`, $I - \tau_f K$ keeps an $O(1)$ condition number and solves through a captured 4-iteration CUDA Graph Jacobi-BiCGSTAB kernel with no second AMG hierarchy. That gives **12.21x** speedup on `Wave O4` (`16.27 s` vs `198.65 s`) and **9.90x** on `Wave_Neumann O4` (`9.13 s` vs `90.39 s`). Under the default `tol=1e-9` across thousands of Scale 5 steps, accumulated Krylov residuals floor CUDA `O4` RMSE at `1.51e-06` (`Wave`) and `1.67e-06` (`Wave_Neumann`); tightening `tol` recovers the `1e-8` direct-solver floor when needed.

Next: inspect `v0.13.2` vs `v0.13.3` speedups and the `v0.13.1` vs `v0.13.2` accuracy leap in [Version History](version-history.md), or check the exact equations and experimental setup in [Benchmark Problems (9 PDEs)](../methodology/problems.md) and [Experimental Protocol & Metrics](../methodology/protocol.md).
