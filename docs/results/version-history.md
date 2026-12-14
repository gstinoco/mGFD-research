# Version History (`v0.13.1` vs `v0.13.2`)

Starting with `v0.13.1`, every benchmark campaign archives its six complete CSV metric tables alongside a `metadata.json` provenance manifest (Git commits, hardware CPU/GPU specs, and Python/NumPy/SciPy/CuPy versions) inside `results/history/<tag>/`. This layout makes regressions impossible to hide and lets anyone compare two releases directly with `codes/compare_versions.py`.

## Scale 5 accuracy comparison (20-lake medians, CPU)

Running `python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot` compares all 9 PDE families side by side at both second and fourth spatial order:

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
<figcaption markdown="span">Fig 3. Scale 5 median RMSE improvement factor from mGFD v0.13.1 to v0.13.2 across all 20 lakes and 9 PDE families. Hatched bar indicates stabilization of the v0.13.1 fourth-order Wave blowup.</figcaption>
</figure>

## What changed between `v0.13.1` and `v0.13.2`

Every single accuracy jump in the table maps cleanly to one specific numerical improvement:

- Cubic error cancellation on non-symmetric `O(h^2)` interior stars lifted second-order Dirichlet convergence slopes from `~1.05` to `2.13`–`2.26`, cutting `Poisson O2` by `84.9x`, `Heat O2` by `42.2x`, and `Advection_Reaction_Diffusion O2` by `44.0x`.
- Parameter-free ghost-node Neumann elimination (`apply_ghost_neumann`) plus separated-boundary quadratic and corner-bisector normals cut `Poisson_Neumann` error by `2,408x` (`O2`) and `34,797x` (`O4`), and `Heat_Neumann` by `233x` (`O2`) and `3,955x` (`O4`).
- Automatic `BDF4` parabolic integration (`time_scheme="auto"`) removed the second-order Crank-Nicolson temporal floor on `O(h^4)` problems, improving `Heat O4` by `1,172x` and `Advection_Diffusion O4` by `85.6x`.
- The third-order real resolvent velocity filter $F_3$ (`wave_filter=True`, `symmetric=False`, $\beta = 0.25$) stabilized `Wave O4` from `3.97e+15` down to `8.58e-08` (order `3.16`), improved `Wave O2` by `1,227x` (removing the diffusive accuracy penalty of forced symmetrization), and cut `Wave_Neumann O4` by `796,971x` to `3.29e-07` (order `4.03`).

## Comparing future versions locally

Any archived snapshot under `results/history/<tag>/` (or the live `latest` directory under `results/metrics/`) can be compared from the terminal:

```bash
python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot
```

Next: examine the Biharmonic, $h$-adaptivity, and `NativeAMG` scaling studies in [Focused Scientific Studies](studies.md).
