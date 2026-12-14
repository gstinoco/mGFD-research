# 9-PDE Convergence Matrix (`v0.13.2`)

Every release of `mGFD` is tested across **20 real-world lakes** and **5 uniform refinement scales** (`418` to `46,229` nodes; Scale 5 median `36,501` nodes). On `v0.13.2`, all **4,590 primary runs** (`3,600 CPU + 990 CUDA` on an AMD Ryzen 7 5700 + NVIDIA GeForce RTX 4060) finished with zero execution errors and zero divergences at both `spatial_order=2` and `spatial_order=4`.

## Plain-language takeaways

Three numerical upgrades in `v0.13.2` drove the main gains across all 20 geometries:

1. **Ghost-node Neumann elimination:** mixed Dirichlet-Neumann errors on curved shores and islands dropped to `5.80e-07` on `Poisson_Neumann`, `1.18e-07` on `Heat_Neumann`, and `3.29e-07` on `Wave_Neumann` without enlarging the sparse system.
2. **Automatic `BDF4` parabolic stepping:** matching fourth-order time integration to fourth-order spatial stencils pushed `Heat` median RMSE down to `9.16e-11` and `Advection_Diffusion` to `1.75e-09`.
3. **Third-order resolvent wave filter (`F3`):** undamped hyperbolic waves now converge cleanly on all 20 irregular lakes at both `O(h^2)` (`1.19e-06`) and `O(h^4)` (`8.58e-08`, reaching `7.34e-09` on `Baikal`).

## Scale 5 accuracy and runtime (20-lake medians)

Medians over all 20 lakes at Scale 5 (median $N = 36{,}501$ nodes), compiled from `results/metrics/benchmark_summary_by_problem.csv` and `convergence_orders.csv`:

| PDE family | Runs | `O(h^2)` RMSE | `O(h^4)` RMSE | `O4` gain vs `O2` | 5-scale $p$ (`O4`) | CPU `spsolve` (`O4`) | CPU `AMG` (`O4`) | CUDA `AMG` (`O4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | 510 | `1.312e-06` | `6.435e-11` | `17.7kx` | `3.96` | `2.844 s` | `1.480 s` (`1.92x`) | `1.103 s` (`2.58x`) |
| `Poisson_Neumann` (Mixed) | 510 | `9.338e-06` | `5.795e-07` | `8.3x` | `4.75` | `3.032 s` | `2.033 s` (`1.49x`) | `2.542 s` (`1.19x`) |
| `Perturbation` ($D=10^{-5}$) | 510 | `2.242e-06` | `7.822e-07` | `3.2x` | `1.11` | `11.79 s` | `17.29 s` | `13.16 s` |
| `Heat` (Dirichlet) | 510 | `2.048e-07` | `9.157e-11` | `2,227x` | `3.37` | `30.06 s` | `90.99 s` | `23.09 s` (`1.30x`) |
| `Heat_Neumann` (Mixed) | 510 | `2.456e-06` | `1.181e-07` | `5.8x` | `4.43` | `18.26 s` | `60.64 s` | `17.22 s` (`1.06x`) |
| `Advection_Diffusion` | 510 | `8.516e-07` | `1.746e-09` | `432x` | `3.66` | `78.75 s` | `172.15 s` | `37.32 s` (`2.11x`) |
| `Advection_Reaction_Diffusion` | 510 | `5.168e-07` | `4.295e-10` | `856x` | `3.69` | `132.53 s` | `315.64 s` | `49.07 s` (`2.70x`) |
| `Wave` (Dirichlet) | 510 | `1.190e-06` | `8.578e-08` | `16.7x` | `3.16` | `322.16 s` | `341.34 s` | `54.11 s` (`5.95x`) |
| `Wave_Neumann` (Mixed) | 510 | `4.941e-06` | `3.288e-07` | `6.5x` | `4.03` | `132.12 s` | `150.23 s` | `31.12 s` (`4.25x`) |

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

    In `v0.13.2`, implicit hyperbolic solves default to `symmetric=False`, trapezoidal Newmark-$\beta$ ($\beta = 0.25$), and the third-order real resolvent velocity filter $F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v}$ with $R = (I - \tau_f K)^{-1}$ and $\tau_f = h_{\text{avg}}^2 / c^2$. Because $F_3(\lambda) = 1 - O((k h_{\text{avg}})^6)$ per step, physical waves accumulate only $O(h^5)$ global filter error while grid modes decay at $O(c/h)$. Across all 1,020 primary `Wave` and `Wave_Neumann` runs, zero lakes diverge (`Wave O4` worst lake at Scale 5 is `5.58e-07` on `Alchichica`, best is `7.34e-09` on `Baikal`; `Wave_Neumann O4` reaches `1.14e-08` on `Malawi`).

    On `CUDA NativeAMG`, $I - \tau_f K$ keeps an $O(1)$ condition number and solves via Jacobi-BiCGSTAB with no second AMG hierarchy. That yields **5.95x** speedup on `Wave O4` (`54.11 s` vs `322.16 s`) and **4.25x** on `Wave_Neumann O4` (`31.12 s` vs `132.12 s`). Under the default `tol=1e-9` across thousands of Scale 5 steps, accumulated Krylov residuals floor CUDA `O4` RMSE at `1.51e-06` (`Wave`) and `1.66e-06` (`Wave_Neumann`); tightening `tol` recovers the `1e-8` direct-solver floor when needed.

Next: compare `v0.13.1` and `v0.13.2` side by side in [Version History](version-history.md), or inspect the exact equations and experimental setup in [Benchmark Problems (9 PDEs)](../methodology/problems.md) and [Experimental Protocol & Metrics](../methodology/protocol.md).
