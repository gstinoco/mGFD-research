# mGFD Research Laboratory

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/logo/logo-light.svg">
  <img src="docs/logo/logo.png" alt="mGFD logo" width="640" style="margin: 20px 0;">
</picture>

**Experimental benchmarks, focused numerical studies, publication figures, and 20 real-world lake datasets (100 clouds) for mGFD v0.13.3.**

[![mGFD Library](https://img.shields.io/badge/mGFD-Core%20Library-0284C7)](https://github.com/gstinoco/mGFD) [![Portal EN](https://img.shields.io/badge/Portal-English-0284C7)](https://gstinoco.github.io/mGFD-research/) [![Portal ES](https://img.shields.io/badge/Portal-Espa%C3%B1ol-0369A1)](https://gstinoco.github.io/mGFD-research/es/) [![PyPI](https://img.shields.io/pypi/v/mGFD?color=blue)](https://pypi.org/project/mGFD/) [![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.15658571-007ec6)](https://doi.org/10.5281/zenodo.15658571) [![Dataset DOI](https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.24913186-2E8B57)](https://doi.org/10.5281/zenodo.24913186) [![Methodology](https://img.shields.io/badge/Methodology-purple)](METHODOLOGY.md) [![Datasets](https://img.shields.io/badge/Datasets-blue)](DATASETS.md) [![Results](https://img.shields.io/badge/Results-purple)](RESULTS.md)

</div>

## Table of Contents
- [Scientific Documentation](#scientific-documentation)
- [Reproducible Workflow (`codes/`)](#reproducible-workflow-codes)
- [Benchmark Summary (5,770 Runs)](#benchmark-summary-5770-runs)
- [Research Team](#research-team)
- [Industry Partners and Sponsorships](#industry-partners-and-sponsorships)
- [Scientific References](#scientific-references)

This repository is the reproducible research and benchmark companion for [mGFD](https://github.com/gstinoco/mGFD), also browsable as an interactive bilingual web portal in [English](https://gstinoco.github.io/mGFD-research/) and [Español](https://gstinoco.github.io/mGFD-research/es/). It installs `mGFD v0.13.3` to generate **100 area-calibrated lake point clouds** (20 lakes $\times$ 5 uniform refinement scales), evaluate 9 PDE families across CPU and CUDA GPU hardware using parameter-free Moore-Penrose SVD stencils, run three focused numerical studies, archive versioned metric snapshots, and produce publication figures and visual media.

## Scientific Documentation

The laboratory documentation is organized into three technical documents. [Mathematical Methodology (`METHODOLOGY.md`)](METHODOLOGY.md) covers single-index mGFD stencil derivations, fourth-order $O(h^4)$ reconstruction with the Lebesgue stability cascade, ghost-node Neumann elimination, operator-split upwinding, automatic `BDF4`, third-order resolvent wave filtering, optional conservative symmetrization, $h$-adaptivity, and `NativeAMG`. [Benchmark Datasets (`DATASETS.md`)](DATASETS.md) catalogs all 100 regenerated natural point clouds across 20 real-world lakes from Scale 1 through Scale 5 (418 to 46,229 nodes). [Experimental Results (`RESULTS.md`)](RESULTS.md) reports accuracy tables, 5-scale convergence rates, Biharmonic validation, $h$-adaptivity efficiency, and CPU/CUDA `NativeAMG` scaling.

## Reproducible Workflow (`codes/`)

The repository ships the 20 raw geographic lake boundary contours (`data/*/*_contours.csv`, 0.29 MB), the dataset catalog ([data/manifest.json](data/manifest.json)), the active metric tables (`results/metrics/`), versioned historical CSV snapshots with provenance metadata (`results/history/v0.13.1/`, `results/history/v0.13.2/`, `results/history/v0.13.3/`), and analytical publication figures (`results/figures/`). The 100 pre-generated clouds and 196 Scale 2 visual assets stay out of Git on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)). Any user can also regenerate them locally from the bundled contours.

The pipeline is driven by [config.json](codes/config.json), eight runnable scripts, and two shared helper modules ([problems.py](codes/problems.py) and [metrics.py](codes/metrics.py)):

```bash
# 0. Install mGFD v0.13.3 and benchmark dependencies
pip install -r requirements.txt

# 1a. Download the 100 pre-generated lake clouds from Zenodo (verifies checksums automatically)
python3 codes/download_data.py
# Add --with-showcase to also fetch the 196 Scale 2 PNG/MP4/VTP files:
# python3 codes/download_data.py --with-showcase

# 1b. Or regenerate all 100 natural point clouds locally from the 20 bundled lake contours
python3 codes/generate_datasets.py --workers 6

# 2. Run the 3 focused scientific studies (1,180 runs: Biharmonic S1-5, adaptivity, AMG S1-5)
python3 codes/run_studies.py

# 3. Run the 20-lake x 5-scale x 9-PDE benchmark (4,590 runs, parallel CPU + CUDA lane, resumable)
NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 codes/run_benchmark.py --workers 6 --archive

# 4. Generate publication figures and compare archived release snapshots
python3 codes/plot_results.py
python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot
```

Directory layout:
* `data/`: 20 raw geographic contour CSVs (`*_contours.csv`) and [manifest.json](data/manifest.json) tracked in Git; Scales 1 to 5 cloud CSVs and PNGs populated locally via `generate_datasets.py` or `download_data.py`.
* `results/metrics/`: Active structured CSV tables (`benchmark_results.csv`, `benchmark_summary_by_problem.csv`, `convergence_orders.csv`, and `study_*.csv`).
* `results/history/<tag>/`: Versioned metric CSV snapshots (`v0.13.1/`, `v0.13.2/`, `v0.13.3/`, ...) paired with `metadata.json` (version, commit SHA, date, CPU/GPU, and dependency versions) for cross-version comparison via [compare_versions.py](codes/compare_versions.py).
* `results/figures/`: High-DPI analytical figures (`fig1_convergence_o2_vs_o4.png` through `fig6_cpu_vs_cuda_speedup.png`, plus `fig_compare_v0.13.1_vs_v0.13.2.png` and `fig_compare_v0.13.2_vs_v0.13.3.png`).
* `results/showcase/` (archived on Zenodo / regenerated by `run_benchmark.py` and `run_studies.py`): 196 representative Scale 2 PNG, MP4, and ParaView VTP files for five lakes (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) covering all 9 PDEs plus the `Patzcuaro` adaptive refinement map.

## Benchmark Summary (5,770 Runs)

All **4,590** primary benchmark runs and **1,180** focused study runs completed with zero execution errors on `mGFD v0.13.3` (16-core CPU + NVIDIA GeForce RTX 4060), cutting total primary compute time by **2.10x** over `v0.13.2` (**3.12x** on CUDA) with matched numerical accuracy.

<div align="center">
  <img src="results/figures/fig6_cpu_vs_cuda_speedup.png" alt="Scale 5 NativeAMG speedup vs spsolve across 9 PDEs" width="880"><br/>
  <sub>Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 20 lakes and 9 PDE families</sub>
</div>

### Historical Scale 5 Summary Across 20 Lakes (Archived `v0.13.3` Snapshot, $N_{\text{med}} = 36{,}501$)

> **Note:** The table below preserves the archived `v0.13.3` snapshot (prior to the `-2D` `Perturbation` operator reconciliation, CSR zero-elimination, and GPU Jacobi damping cap). For the current reconciled dataset in `results/metrics/benchmark_results.csv` ($N_{\text{med}} = 36{,}493$), `Perturbation` (`-2D` convention) converges `100/100` with `spsolve` (`O2` median RMSE `3.12e-06`, `O4` `1.26e-06`, slopes `1.80` / `0.89`), while `NativeAMG` misses tolerance in `13/155` `O4` attempts (`2` CPU, `11` CUDA); on matched converged Scale 5 lakes, CPU AMG reaches `18/20` (`8.85 s` LU vs `10.72 s` AMG, `0.83x`) and CUDA AMG reaches `13/20` (`8.59 s` LU vs `6.34 s` AMG, `1.35x` ratio of medians). See [dataset_checksums_and_settings.json](results/metrics/dataset_checksums_and_settings.json) and [RESULTS.md](RESULTS.md) for current metrics.

| PDE Family | Type | O2 RMSE | O4 RMSE | O4 Gain vs O2 | CPU `spsolve` (O4) | CPU `AMG` (O4) | CUDA `AMG` (O4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** | Stationary Elliptic (Dirichlet) | `1.312e-06` | **`6.435e-11`** | **17.7kx** | `2.485 s` | `1.372 s` (`1.81x`) | **`0.951 s`** (`2.61x`) |
| **Poisson_Neumann** | Stationary Elliptic (Mixed BCs) | `9.338e-06` | **`5.795e-07`** | **8.3x** | `2.492 s` | `1.505 s` (`1.66x`) | **`1.017 s`** (`2.45x`) |
| **Perturbation** *(historical, pre-`-2D`)* | Singular Perturbation ($D=10^{-5}$) | `2.242e-06` | `7.822e-07` | `3.2x` | `11.74 s` | `14.66 s` | `5.00 s` (`2.35x`) |
| **Heat** | Parabolic Transient (Dirichlet) | `2.048e-07` | **`9.157e-11`** | **2,227x** | `20.00 s` | `39.15 s` | **`6.72 s`** (`2.98x`) |
| **Heat_Neumann** | Parabolic Transient (Mixed BCs) | `2.456e-06` | **`1.181e-07`** | **5.8x** | `11.90 s` | `28.87 s` | **`5.05 s`** (`2.36x`) |
| **Advection_Diffusion** | Parabolic Advective Pulse | `8.516e-07` | **`1.746e-09`** | **432x** | `47.17 s` | `82.32 s` | **`11.38 s`** (`4.14x`) |
| **Advection_Reaction_Diffusion** | Transient ADR with Forcing | `5.168e-07` | **`4.295e-10`** | **856x** | `90.04 s` | `137.75 s` | **`17.64 s`** (`5.10x`) |
| **Wave** | Hyperbolic Wave (Dirichlet) | `1.190e-06` | **`8.578e-08`** | **16.7x** | `198.65 s` | `96.54 s` (`2.06x`) | **`16.27 s`** (`12.21x`) |
| **Wave_Neumann** | Hyperbolic Wave (Mixed BCs) | `4.941e-06` | **`3.288e-07`** | **6.5x** | `90.39 s` | `50.59 s` (`1.79x`) | **`9.13 s`** (`9.90x`) |

All `4,080` non-`Perturbation` primary runs and all `255` reconciled `Perturbation O2` runs converge across all 20 lakes and 5 scales; among the `255` reconciled `Perturbation O4` records, `spsolve` converges `100/100` while `NativeAMG` misses tolerance in `13/155` attempts (`2` CPU, `11` CUDA, captured before the GPU damping cap). See [RESULTS.md](RESULTS.md) for the historical `v0.13.2` vs `v0.13.3` speedup archive, the `v0.13.1` vs `v0.13.2` accuracy comparison, and focused study metrics.

## Research Team

<div align="center">

### Meet the Team
*Researchers, collaborators, students, and alumni advancing meshless computational methods*

</div>

### Core Researchers

<table align="center" width="100%" cellspacing="14">
  <tr>
    <td width="33%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/gtinoco.webp" width="100" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Dr. Gerardo Tinoco-Guerrero</b><br/>
        <sub>Numerical Methods &amp; Computational Mathematics</sub><br/><br/>
        <a href="https://siiia.com.mx/"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
        <a href="mailto:gerardo.tinoco@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
        <a href="https://orcid.org/0000-0003-3119-770X"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0000--0003--3119--770X-2E8B57?style=flat-square"></a>
        <a href="https://www.researchgate.net/profile/Gerardo-Tinoco-Guerrero"><img alt="ResearchGate" src="https://img.shields.io/badge/ResearchGate-Profile-008080?style=flat-square"></a>
      </div>
    </td>
    <td width="33%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/dmota.webp" width="100" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Dr. Francisco Javier Domínguez-Mota</b><br/>
        <sub>Applied Mathematics &amp; Finite Difference Methods</sub><br/><br/>
        <a href="https://siiia.com.mx/"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
        <a href="mailto:francisco.mota@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
        <a href="https://orcid.org/0000-0001-6837-172X"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0000--0001--6837--172X-2E8B57?style=flat-square"></a>
        <a href="https://www.researchgate.net/profile/Francisco-Dominguez-Mota"><img alt="ResearchGate" src="https://img.shields.io/badge/ResearchGate-Profile-008080?style=flat-square"></a>
      </div>
    </td>
    <td width="33%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/jagt.webp" width="100" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Dr. José Alberto Guzmán-Torres</b><br/>
        <sub>Engineering Applications &amp; Artificial Intelligence</sub><br/><br/>
        <a href="https://siiia.com.mx/"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
        <a href="mailto:jose.alberto.guzman@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
        <a href="https://orcid.org/0000-0002-9309-9390"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0000--0002--9309--9390-2E8B57?style=flat-square"></a>
        <a href="https://www.researchgate.net/profile/Jose-Guzman-Torres"><img alt="ResearchGate" src="https://img.shields.io/badge/ResearchGate-Profile-008080?style=flat-square"></a>
      </div>
    </td>
  </tr>
</table>

### Collaborating Researchers

<table align="center" width="100%" cellspacing="14">
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/harias.webp" width="90" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Dr. Heriberto Arias-Rojas</b><br/>
        <sub>Engineering Applications</sub><br/><br/>
        <a href="https://siiia.com.mx/"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
        <a href="mailto:heriberto.arias@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
        <a href="https://orcid.org/0000-0002-7641-8310"><img alt="ORCID" src="https://img.shields.io/badge/ORCID-0000--0002--7641--8310-2E8B57?style=flat-square"></a>
        <a href="https://www.researchgate.net/profile/Heriberto-Arias-Rojas"><img alt="ResearchGate" src="https://img.shields.io/badge/ResearchGate-Profile-008080?style=flat-square"></a>
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/gpj.webp" width="90" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Dr. Gabriela Pedraza-Jiménez</b><br/>
        <sub>Point Cloud Generation &amp; Numerical Methods</sub><br/><br/>
        <img alt="Ph.D. Collaborator" src="https://img.shields.io/badge/Role-Collaborating%20Researcher-475569?style=flat-square">
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
        <a href="mailto:2220157h@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
  </tr>
</table>

### Research Students

<table align="center" width="100%" cellspacing="14">
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/eci.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Eli Chagolla-Inzunza</b><br/>
        <img alt="Ph.D. Student" src="https://img.shields.io/badge/Ph.D.-Research%20Student-2E8B57?style=flat-square"><br/><br/>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1137626b@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/mgfl.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Maria Goretti Fraga-Lopez</b><br/>
        <img alt="Undergraduate Student" src="https://img.shields.io/badge/Undergrad-Research%20Student-2E8B57?style=flat-square"><br/><br/>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1702174b@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
  </tr>
</table>

### Alumni and Past Contributors

<table align="center" width="100%" cellspacing="14">
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/jlgf.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>M.Sc. Jorge L. González-Figueroa</b><br/>
        <img alt="M.Sc. Alumni" src="https://img.shields.io/badge/Alumni-M.Sc.%20Graduate-64748B?style=flat-square"><br/><br/>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1718717h@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/cnmb.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>M.Sc. Christopher N. Magaña-Barocio</b><br/>
        <img alt="M.Sc. Alumni" src="https://img.shields.io/badge/Alumni-M.Sc.%20Graduate-64748B?style=flat-square"><br/><br/>
        <a href="https://malla.umich.mx/"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1339846k@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
  </tr>
</table>

## Industry Partners and Sponsorships

<div align="center">

*Collaboration between academia, government, and industry*

<table align="center" width="100%" cellspacing="14">
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <a href="https://secihti.mx/"><img src="docs/partners/secihti.webp" alt="SECIHTI Logo" height="96" style="margin-bottom: 15px;"></a><br/>
        <b>SECIHTI</b><br/>
        <sub>Science, Humanities, Technology & Innovation</sub><br/><br/>
        <a href="https://secihti.mx/"><img alt="Website" src="https://img.shields.io/badge/Website-0B1B3A?style=flat-square"></a>
        <img alt="Type: Government" src="https://img.shields.io/badge/Type-Government-1A3A6B?style=flat-square">
        <br/><br/>
        <b>Role:</b> Financial support and research grants<br/>(Project 1022677)
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <a href="https://siiia.com.mx/"><img src="docs/partners/siiia.webp" alt="SIIIA MATH Logo" height="96" style="margin-bottom: 15px;"></a><br/>
        <b>SIIIA MATH</b><br/>
        <sub>Soluciones en Ingeniería, México</sub><br/><br/>
        <a href="https://siiia.com.mx/"><img alt="Website" src="https://img.shields.io/badge/Website-blue?style=flat-square"></a>
        <img alt="Type: R&D Company" src="https://img.shields.io/badge/Type-R%26D%20Company-orange?style=flat-square">
        <br/><br/>
        <b>Role:</b> Technology transfer, applied R&D, and computational infrastructure
      </div>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <a href="https://malla.umich.mx/"><img src="docs/partners/umsnh.webp" alt="UMSNH Logo" height="96" style="margin-bottom: 15px;"></a><br/>
        <b>UMSNH</b><br/>
        <sub>Universidad Michoacana de S.N.H.</sub><br/><br/>
        <a href="https://malla.umich.mx/"><img alt="Website" src="https://img.shields.io/badge/Website-darkred?style=flat-square"></a>
        <img alt="Type: University" src="https://img.shields.io/badge/Type-University-1A3A6B?style=flat-square">
        <br/><br/>
        <b>Role:</b> Academic collaboration, research infrastructure, and graduate formation
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <a href="https://aulas.cimne.com/"><img src="docs/partners/cimne.webp" alt="CIMNE Logo" height="96" style="margin-bottom: 15px;"></a><br/>
        <b>Aula CIMNE-Morelia</b><br/>
        <sub>Research collaboration space</sub><br/><br/>
        <a href="https://aulas.cimne.com/"><img alt="Website" src="https://img.shields.io/badge/Website-orange?style=flat-square"></a>
        <img alt="Type: Research Center" src="https://img.shields.io/badge/Type-Research%20Center-EE9B00?style=flat-square">
        <br/><br/>
        <b>Role:</b> Numerical methods environment and academic-industry collaboration
      </div>
    </td>
  </tr>
</table>

</div>

## Scientific References

If you use this laboratory or the **mGFD method** in your research, please cite the primary mathematical formulation:

1. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Guzmán-Torres, J. A., Pedraza-Jiménez, G., & Tinoco-Ruiz, J. G. (2025). *"mGFD: A meshless generalized finite difference method"*. **Computers and Mathematics with Applications**, 195, 396-418. [DOI: 10.1016/j.camwa.2025.07.034](https://doi.org/10.1016/j.camwa.2025.07.034)

### Related Publications

2. **Pedraza-Jiménez, G.**, Tinoco-Guerrero, G., Domínguez-Mota, F. J., Guzmán-Torres, J. A., & Tinoco-Ruiz, J. G. (2025). *"mGFD: CloudGenerator"*. **Software Impacts**, 23, 100721. [DOI: 10.1016/j.simpa.2024.100721](https://doi.org/10.1016/j.simpa.2024.100721)
3. **Tinoco-Guerrero, G.**, Arias-Rojas, H., Guzmán-Torres, J. A., Román-Gutiérrez, R., & Tinoco-Ruiz, J. G. (2023). *"A meshless finite difference scheme applied to the numerical solution of wave equation in highly irregular space regions"*. **Computers & Mathematics with Applications**, 136, 25-33. [DOI: 10.1016/j.camwa.2023.01.035](https://doi.org/10.1016/j.camwa.2023.01.035)
4. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Guzmán-Torres, J. A., Román-Gutiérrez, R., & Tinoco-Ruiz, J. G. (2023). *"Study of the stability of a meshless generalized finite difference scheme applied to the wave equation"*. **Frontiers in Applied Mathematics and Statistics**, 9, 1214022. [DOI: 10.3389/fams.2023.1214022](https://doi.org/10.3389/fams.2023.1214022)
5. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Guzmán-Torres, J. A., & Tinoco-Ruiz, J. G. (2022). *"Numerical solution of diffusion equation using a method of lines and generalized finite differences"*. **Revista Internacional de Métodos Numéricos para Cálculo y Diseño en Ingeniería**, 38(2), 24. [DOI: 10.23967/j.rimni.2022.06.003](https://doi.org/10.23967/j.rimni.2022.06.003)

### BibTeX Citation

```bibtex
@article{tinoco2025mgfd,
  title={mGFD: A meshless generalized finite difference method},
  author={Tinoco-Guerrero, Gerardo and Domínguez-Mota, Francisco Javier and Guzmán-Torres, José Alberto and Pedraza-Jiménez, Gabriela and Tinoco-Ruiz, José Gerardo},
  journal={Computers and Mathematics with Applications},
  volume={195},
  pages={396--418},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.camwa.2025.07.034}
}
```

<div align="center">
<i>Developed for meshless numerical methods and scientific computing.</i><br/>
<a href="https://github.com/gstinoco/mGFD/issues">Report a Bug</a> | <a href="mailto:gerardo.tinoco@umich.mx">Contact Author</a>
</div>
