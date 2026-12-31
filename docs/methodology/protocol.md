# Experimental Protocol & Metrics

Every figure, table, and version comparison in `mGFD-research` follows a fixed protocol encoded in `codes/config.json`, `codes/generate_datasets.py`, `codes/run_benchmark.py`, `codes/run_studies.py`, `codes/metrics.py`, and `codes/versioning.py`. This page documents the calibration rules, run counts, hardware controls, error metrics, and archives for all `5,770` runs.

## 1. Area-calibrated point cloud generation (`100` clouds)

Real lake coastlines vary widely in surface area and aspect ratio. Applying one raw spacing $h$ to every polygon would assign 5,000 nodes to a narrow rift lake and 40,000 nodes to a wide circular basin. To keep node counts comparable across all 20 geometries at each scale, `codes/generate_datasets.py` calibrates target spacing by net basin area.

For each shoreline file `data/<Lake>/*_contours.csv`, `compute_lake_area` computes the net polygon area $A_{\text{lake}}$ by subtracting every interior island polygon from the outer contour. Using reference area $A_{\text{ref}} = 0.30$ and clamp bounds $[0.55, 1.35]$ from `codes/config.json`, the per-lake area factor is:

$$f_A = \min\!\left(1.35,\; \max\!\left(0.55,\; \sqrt{\frac{A_{\text{lake}}}{0.30}}\right)\right).$$

Target node spacing at scale $s \in \{1, 2, 3, 4, 5\}$ then follows $h_{\text{target}}(s) = h_{\text{base}}(s) \cdot f_A$:

| Scale | Base spacing $h_{\text{base}}$ | Node count range across 20 lakes | Role in validation suite |
| :---: | :---: | :---: | :--- |
| `1` | `0.0240` | `418` to `845` | Coarse baseline and starting cloud for `h`-adaptivity |
| `2` | `0.0150` | `813` to `1,770` | Intermediate refinement and visual archive (`PNG`/`MP4`/`.vtp`) |
| `3` | `0.0094` | `1,801` to `4,223` | Mid-range convergence trajectory |
| `4` | `0.0058` | `4,340` to `10,958` | Fine uniform baseline and full 20-lake CUDA entry scale |
| `5` | `0.0028` | `17,287` to `46,229` (median `36,501`) | High-resolution asymptotic accuracy and GPU scaling |

Each cloud is built via `mGFD.cloud_generator.generate_cloud_natural` (Poisson-disk interior sampling followed by Lloyd relaxation, `inside_regions=False`). Heavy vector SVGs are skipped (`keep_svg=False`) so only compact `.csv` coordinate tables and `.png` previews stay on disk. Once built, `compute_node_spacing` records both `h_min` and `empirical_h` across all 100 clouds inside `data/manifest.json`.

## 2. Primary benchmark matrix (`4,590` runs)

`codes/run_benchmark.py` evaluates four solver configurations across all 20 lakes, 5 scales, and 9 PDE families (`codes/config.json`):

| Config ID | Spatial order | Neighbor count `nvec` | Linear solver | Devices |
| :--- | :---: | :---: | :--- | :--- |
| `o2_spsolve` | `2` | `16` | Direct sparse LU (`spsolve`) | `cpu` |
| `o2_amg` | `2` | `16` | Preconditioned Krylov + `NativeAMG` | `cpu`, `cuda` |
| `o4_spsolve` | `4` | `25` | Direct sparse LU (`spsolve`) | `cpu` |
| `o4_amg` | `4` | `25` | Preconditioned Krylov + `NativeAMG` | `cpu`, `cuda` |

Every primary solve uses `cfl = 0.5`, `tol = 1e-9`, `implicit = True`, and the default `mGFD v0.13.3` numerical settings: parameter-free SVD stencils, ghost-node Neumann elimination, `time_scheme="auto"` (Crank-Nicolson for `O2`, `BDF4` for `O4`), and `symmetric=False` with `wave_filter=True` ($F_3$ resolvent velocity filter) on hyperbolic waves.

### Exact run count accounting

The primary suite totals `4,590` distinct simulations (`510` runs per PDE family):

1. CPU lane (`3,600` runs): $20 \text{ lakes} \times 5 \text{ scales} \times 9 \text{ PDEs} \times 4 \text{ configs} = 3{,}600$.
2. CUDA lane (`990` runs): the five representative lakes (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) run CUDA on all 5 scales ($5 \times 5 = 25$ clouds), while the remaining 15 lakes run CUDA on Scales 4 and 5 ($15 \times 2 = 30$ clouds, where GPU acceleration pays off over launch latency). Across 9 PDEs and 2 AMG configurations (`o2_amg`, `o4_amg`), that yields $(25 + 30) \times 9 \times 2 = 990$ CUDA runs.

### Execution, thread pinning, and crash-safe checkpointing

To keep timings clean and avoid memory or thread contention, `run_benchmark.py` separates CPU and GPU workloads cleanly:

- CPU batches `(problem, lake, "cpu")` run in parallel via a `spawn` `ProcessPoolExecutor` (`--workers 6` on the 16-thread reference host). Environment variables `NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` keep active threads within physical core capacity.
- CUDA batches `(problem, lake, "cuda")` run sequentially in a dedicated lane inside the main process while draining completed CPU futures after every GPU batch. That prevents multi-process VRAM collisions on single-GPU workstations.
- After every individual simulation, the worker deletes `result`, `u_ex`, and `solver`, calls `cupy.get_default_memory_pool().free_all_blocks()` on CUDA, and invokes `gc.collect()`.
- After every completed batch, rows write to `benchmark_results.csv.tmp` and replace `benchmark_results.csv` atomically via `os.replace`. Passing `--resume` reloads finished rows and skips every `(problem, lake, scale, config_id, device)` key already marked `status == "ok"` in the CSV.
- On the five representative lakes at Scale 2 (`showcase_plot_scale = "2"`), `o4_amg` CPU solves also export stationary PNGs, transient MP4 animations, and ParaView `.vtp` datasets under `results/showcase/`.

## 3. Focused scientific studies (`1,180` runs)

`codes/run_studies.py` runs three targeted experiments across the five representative basins (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) for a total of `1,180` additional runs:

| Study | Output CSV | Exact run breakdown | Total runs | Key configuration |
| :--- | :--- | :--- | :---: | :--- |
| Biharmonic operators & BVP | `study_biharmonic.csv` | `5 lakes × 5 scales × 4 modes` | `100` | Direct `L14`, `L15` ($\sigma=3$), coupled BVP `O2` (`nvec=16`) and `O4` (`nvec=25`) with `amg` |
| Meshless `h`-adaptivity | `study_adaptivity.csv` | `5 lakes × 2 orders × (4 uniform + 4 adaptive)` | `80` | `alpha=80` Gaussian peak; `solve_adaptive(max_levels=0..3, tol=0.0, indicator="combined", dorfler_theta=0.45)` |
| `NativeAMG` scaling | `study_amg_scaling.csv` | `5 lakes × 5 scales × 5 PDEs × 2 orders × 4 lanes` | `1,000` | CPU `spsolve`, CPU `Krylov+ILU`, CPU `amg`, CUDA `amg`; `cfl=0.5`, `tol=1e-9` |

In the `NativeAMG` scaling study, `Krylov+ILU` pairs `bicgstab` with `ilu` on non-symmetric `Perturbation` and `cg` with `ilu` on `Poisson`, `Poisson_Neumann`, `Heat`, and `Wave`. At Scale 5, transient horizons for `Heat` and `Wave` are capped to $t \in [0, 0.1]$ across all four solver lanes so per-step timings remain strictly comparable without duplicating the full-horizon runs already measured in `benchmark_results.csv`.

Combining the primary matrix (`4,590`) and the three focused studies (`1,180`) yields the complete `5,770`-run validation suite.

## 4. Standardized error metrics and convergence order (`codes/metrics.py`)

All accuracy columns in `benchmark_results.csv`, `study_biharmonic.csv`, `study_adaptivity.csv`, and `study_amg_scaling.csv` come from one shared module (`codes/metrics.py`).

### Local polygon area factors

On irregular clouds, node spacing can vary slightly near shorelines or islands. Alongside direct nodal averages, `compute_local_areas(p, vec)` estimates a local geometric area $a_i$ around every node $p_i$ with at least three valid neighbors: it sorts the neighbor indices counterclockwise by $\operatorname{atan2}(y_j - y_i, x_j - x_i)$ and computes the resulting ring polygon area via the shoelace formula (`mGFD.utils.poly_area`).

### Stationary error formulas (`order = 0`)

Let $e_i = u_{\text{ap},i} - u_{\text{ex},i}$ across all $m$ nodes (interior and boundary):

$$\text{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^m e_i^2}, \qquad \text{Area-RMSE}_{\text{norm}} = \sqrt{\frac{\sum_{i=1}^m a_i e_i^2}{\sum_{i=1}^m a_i}},$$

$$\text{Area-RMSE}_{\text{historical}} = \sqrt{\frac{1}{m}\sum_{i=1}^m a_i e_i^2},$$

$$L_\infty = \max_{1 \le i \le m} |e_i|, \qquad \text{Rel. } L_2 = \frac{\|\mathbf{u}_{\text{ap}} - \mathbf{u}_{\text{ex}}\|_2}{\|\mathbf{u}_{\text{ex}}\|_2}.$$

Unweighted nodal `rmse` is the primary reported metric across Table 5 and the RMSE plots (direct Biharmonic operator plots report relative $L_2$ error). Current `codes/metrics.py` computes `Area-RMSE_norm` using heuristic overlapping neighbor-ring weights $a_i$ (normalized by $\sum_i a_i$ for constant-error consistency, without claiming constant overlap near boundaries). The archived CSV columns `area_rmse`, `median_area_rmse`, `finest_area_rmse`, and `order_area_rmse` are historical records computed with `Area-RMSE_historical` (`1 / m`), which differs by $\sqrt{(\sum_i a_i)/m}$ and adds roughly $+1$ to `order_area_rmse` on quasi-uniform planar clouds.

For stationary runs, `final_rmse` equals `rmse`.

### Transient error formulas (`order = 1, 2`)

Let $E_{i,n} = U_{\text{ap}}(p_i, t_n) - U_{\text{ex}}(p_i, t_n)$ over $m$ nodes and $N_t$ uniform time snapshots $t_n \in [t_0, T]$:

- `rmse`: temporal arithmetic mean of the per-step spatial RMSE across all $N_t$ slices:

$$\text{RMSE} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{1}{m}\sum_{i=1}^m E_{i,n}^2}.$$

- `area_rmse`: temporal arithmetic mean of the per-step area-weighted spatial RMSE (normalized by $\sum_i a_i$ in current `codes/metrics.py`; historical archived CSV columns retain the earlier $1 / m$ factor):

$$\text{Area-RMSE}_{\text{norm}} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{\sum_{i=1}^m a_i E_{i,n}^2}{\sum_{i=1}^m a_i}}, \qquad \text{Area-RMSE}_{\text{historical}} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{1}{m}\sum_{i=1}^m a_i E_{i,n}^2}.$$

- `final_rmse`: spatial RMSE evaluated strictly at the last time step $t = T$.
- `max_abs_error`: global space-time infinity norm $\max_{i, n} |E_{i,n}|$.
- `rel_l2_error`: space-time Frobenius norm ratio $\|E\|_F / \|U_{\text{ex}}\|_F$.

### Observed spatial convergence order $p$

For every `(problem, lake, config_id, device)` trajectory containing at least two scales, `compute_convergence_order` filters positive finite pairs $(h_s, e_s)$ (using measured `empirical_h` from `data/manifest.json`) and fits an ordinary least-squares line in log-log space:

$$\log(e_s) = p \log(h_s) + c.$$

The slope $p$ is computed independently for `rmse`, `area_rmse`, and `max_abs_error` and written to `results/metrics/convergence_orders.csv`.

### Cross-lake aggregation

`_compile_summaries` groups completed primary runs (`status == "ok"`) by `(problem, config_id, spatial_order, linear_solver, device, scale)` and reports 20-lake **medians** (`median_nodes`, `median_rmse`, `median_area_rmse`, `median_max_abs`, `median_time_s`) along with mean Krylov iteration counts (`mean_iters`). Figures display medians and interquartile ranges (`IQR`, 25th to 75th percentiles) so one unusually concave basin cannot skew fleet-wide trends.

## 5. Versioned provenance archiving (`results/history/`)

Passing `--archive` to `run_benchmark.py` or `run_studies.py` (or running `python3 codes/versioning.py`) copies all six metric CSVs into an immutable folder `results/history/<tag>/` together with a machine-readable `metadata.json`.

Every `metadata.json` records:

- Exact `mGFD` version string (`mgfd_version`), short git commit SHAs for both `mGFD` (`mgfd_commit`) and `mGFD-research` (`research_commit`), UTC timestamp (`recorded_at`), and release `notes`.
- Host hardware profile detected automatically via `/proc/cpuinfo` and `nvidia-smi` (`platform`, `cpu_model`, `cpu_count`, `gpu_model`).
- Exact versions of `python`, `mGFD`, `numpy`, `scipy`, `numba`, `pandas`, `matplotlib`, and `cupy`.

`codes/compare_versions.py` reads any two archived tags from `results/history/`, matches runs by `(problem, lake, scale, config_id, device)`, flags divergent runs (`rmse >= 1.0` or non-finite), computes median RMSE improvement factors and runtime ratios, and generates both Markdown reports and accuracy or speedup bar charts (`fig_compare_<old>_vs_<new>.png`).

Next: run these scripts on your own machine with [Reproducible Workflow](../reproducibility.md) or browse the [9-PDE Convergence Matrix](../results/index.md).
