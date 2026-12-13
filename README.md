# mGFD Research Laboratory

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/logo/logo-light.svg">
  <img src="docs/logo/logo.png" alt="mGFD logo" width="640" style="margin: 20px 0;">
</picture>

**Experimental benchmarks, focused numerical studies, publication figures, and 20 real-world lake datasets (100 clouds) for mGFD v0.13.1.**

[![mGFD Library](https://img.shields.io/badge/mGFD-Core%20Library-0284C7)](https://github.com/gstinoco/mGFD) [![PyPI](https://img.shields.io/pypi/v/mGFD?color=blue)](https://pypi.org/project/mGFD/) [![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.15658571-007ec6)](https://doi.org/10.5281/zenodo.15658571) [![Dataset DOI](https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.24913186-2E8B57)](https://doi.org/10.5281/zenodo.24913186) [![Methodology](https://img.shields.io/badge/Methodology-purple)](METHODOLOGY.md) [![Datasets](https://img.shields.io/badge/Datasets-blue)](DATASETS.md) [![Results](https://img.shields.io/badge/Results-purple)](RESULTS.md) [![Team](https://img.shields.io/badge/Research%20Team-blue)](#research-team) [![Partners](https://img.shields.io/badge/Industry%20Partners-0B1B3A)](#industry-partners-and-sponsorships)

</div>

## Table of Contents
- [Scientific Documentation](#scientific-documentation)
- [Reproducible Workflow (`codes/`)](#reproducible-workflow-codes)
- [Benchmark Summary (5,770 Runs)](#benchmark-summary-5770-runs)
- [Research Team](#research-team)
- [Industry Partners and Sponsorships](#industry-partners-and-sponsorships)
- [Scientific References](#scientific-references)

This repository is the reproducible research and benchmark companion for [mGFD](https://github.com/gstinoco/mGFD). It installs `mGFD v0.13.1` to generate **100 area-calibrated lake point clouds** (20 lakes $\times$ 5 uniform refinement scales), evaluate 9 canonical PDE families across CPU and CUDA GPU hardware using parameter-free Moore-Penrose SVD stencils, run three focused numerical studies, and produce publication figures and curated visual media.

## Scientific Documentation

The laboratory documentation is organized into three technical documents. [Mathematical Methodology (`METHODOLOGY.md`)](METHODOLOGY.md) covers single-index mGFD stencil derivations, fourth-order $O(h^4)$ reconstruction with the Lebesgue stability cascade, operator-split upwinding, conservative wave symmetrization, $h$-adaptivity, and `NativeAMG`. [Benchmark Datasets (`DATASETS.md`)](DATASETS.md) catalogs all 100 regenerated natural point clouds across 20 real-world lakes from Scale 1 through Scale 5 (418 to 46,229 nodes). [Experimental Results (`RESULTS.md`)](RESULTS.md) reports accuracy tables, 5-scale convergence rates, Biharmonic validation, $h$-adaptivity efficiency, and CPU/CUDA `NativeAMG` scaling.

## Reproducible Workflow (`codes/`)

The repository ships the 20 raw geographic lake boundary contours (`data/*/*_contours.csv`, 0.29 MB), the dataset catalog ([data/manifest.json](data/manifest.json)), all 6 structured metric tables (`results/metrics/`), and all 6 analytical publication figures (`results/figures/`). Heavy generated artifacts (the 100 pre-generated point clouds and the 196 Scale 2 visual media and VTP assets) are excluded from Git history and archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)), or regenerated deterministically from the bundled contours.

The pipeline is driven by [config.json](codes/config.json), five runnable scripts, and two shared helper modules ([problems.py](codes/problems.py) and [metrics.py](codes/metrics.py)):

```bash
# 0. Install mGFD v0.13.1 and benchmark dependencies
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
NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 codes/run_benchmark.py --resume --workers 4

# 4. Generate all 6 publication figures in results/figures/
python3 codes/plot_results.py
```

Directory layout:
* `data/`: 20 raw geographic contour CSVs (`*_contours.csv`) and [manifest.json](data/manifest.json) tracked in Git; Scales 1 to 5 cloud CSVs and PNGs populated locally via `generate_datasets.py` or `download_data.py`.
* `results/metrics/`: Structured CSV tables (`benchmark_results.csv`, `benchmark_summary_by_problem.csv`, `convergence_orders.csv`, and `study_*.csv`).
* `results/figures/`: Six high-DPI analytical figures (`fig1_convergence_o2_vs_o4.png` through `fig6_cpu_vs_cuda_speedup.png`).
* `results/showcase/` (archived on Zenodo / regenerated by `run_benchmark.py` and `run_studies.py`): 196 representative Scale 2 PNG, MP4, and ParaView VTP files for five lakes (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) covering all 9 PDEs plus the `Patzcuaro` adaptive refinement map.

## Benchmark Summary (5,770 Runs)

All **4,590** primary benchmark runs and **1,180** focused study runs completed with zero execution errors on `mGFD v0.13.1` (16-core CPU + NVIDIA GeForce RTX 4060).

<div align="center">
  <img src="results/figures/fig6_cpu_vs_cuda_speedup.png" alt="Scale 5 NativeAMG speedup vs spsolve across 9 PDEs" width="880"><br/>
  <sub>Scale 5 (median N = 36,501) speedup of CPU NativeAMG and CUDA NativeAMG relative to CPU spsolve across all 20 lakes and 9 PDE families</sub>
</div>

### Scale 5 Median Accuracy & Runtime Across 20 Lakes ($N_{\text{med}} = 36{,}501$)

| PDE Family | Type | O2 RMSE | O4 RMSE | O4 Gain vs O2 | CPU `spsolve` (O4) | CPU `AMG` (O4) | CUDA `AMG` (O4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Poisson** | Stationary Elliptic (Dirichlet) | `1.114e-04` | **`6.435e-11`** | **1.50Mx** | `2.037 s` | `0.971 s` | **`0.789 s`** (`2.58x`) |
| **Poisson_Neumann** | Stationary Elliptic (Mixed BCs) | `2.249e-02` | **`2.017e-02`** | `1.0x` | `1.872 s` | `1.059 s` | **`0.967 s`** (`1.94x`) |
| **Perturbation** | Singular Perturbation ($D=10^{-5}$) | `2.550e-06` | **`7.822e-07`** | **3.6x** | **`8.829 s`** | `13.33 s` | `11.59 s` |
| **Heat** | Parabolic Transient (Dirichlet) | `8.649e-06` | **`1.073e-07`** | **90.1x** | `17.35 s` | `55.13 s` | **`14.93 s`** (`1.16x`) |
| **Heat_Neumann** | Parabolic Transient (Mixed BCs) | `5.713e-04` | **`4.672e-04`** | `0.8x` | `9.021 s` | `32.48 s` | **`8.864 s`** (`1.02x`) |
| **Advection_Diffusion** | Parabolic Advective Pulse | `1.266e-05` | **`1.494e-07`** | **88.9x** | `47.48 s` | `113.34 s` | **`24.42 s`** (`1.94x`) |
| **Advection_Reaction_Diffusion** | Transient ADR with Forcing | `2.276e-05` | **`5.463e-10`** | **37.8kx** | `85.91 s` | `209.42 s` | **`38.59 s`** (`2.23x`) |
| **Wave** | Hyperbolic Wave (Dirichlet) | **`1.461e-03`** | `3.969e+15`* | -* | `57.46 s` | `39.40 s` | **`14.49 s`** (`3.97x`) |
| **Wave_Neumann** | Hyperbolic Wave (Mixed BCs) | **`1.479e-02`** | `2.621e-01`* | -* | `24.95 s` | `17.06 s` | **`5.388 s`** (`4.63x`) |

\* *Long-horizon undamped `Wave` and `Wave_Neumann` use* $`O(h^2)`$ *stencils with Conservative Laplacian Symmetrization (`symmetric=True`) for unconditional stability across all 20 lakes and 5 scales (`2,295 / 2,295` runs, zero divergences); see [RESULTS.md](RESULTS.md) for the spectral analysis and full 5-scale study metrics.*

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
        <a href="http://www.siiia.com.mx"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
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
        <a href="http://www.siiia.com.mx"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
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
        <a href="http://www.siiia.com.mx"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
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
        <a href="http://www.siiia.com.mx"><img alt="Company: SIIIA MATH" src="https://img.shields.io/badge/Company-SIIIA%20MATH-0B1B3A?style=flat-square"></a>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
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
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a><br/><br/>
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
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1137626b@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/mgfl.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>Maria Goretti Fraga-Lopez</b><br/>
        <img alt="Undergraduate Student" src="https://img.shields.io/badge/Undergrad-Research%20Student-2E8B57?style=flat-square"><br/><br/>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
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
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
        <a href="mailto:1718717h@umich.mx"><img alt="Contact" src="https://img.shields.io/badge/Email-Contact-0284C7?style=flat-square"></a>
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/team/cnmb.webp" width="80" style="border-radius: 50%; margin-bottom: 15px;"><br/>
        <b>M.Sc. Christopher N. Magaña-Barocio</b><br/>
        <img alt="M.Sc. Alumni" src="https://img.shields.io/badge/Alumni-M.Sc.%20Graduate-64748B?style=flat-square"><br/><br/>
        <a href="http://www.umich.mx"><img alt="University: UMSNH" src="https://img.shields.io/badge/University-UMSNH-1A3A6B?style=flat-square"></a>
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
        <img src="docs/partners/secihti.webp" alt="SECIHTI Logo" height="70" style="margin-bottom: 15px;"><br/>
        <b>SECIHTI</b><br/>
        <sub>Science, Humanities, Technology & Innovation</sub><br/><br/>
        <a href="https://conahcyt.mx/"><img alt="Website" src="https://img.shields.io/badge/Website-0B1B3A?style=flat-square"></a>
        <img alt="Type: Government" src="https://img.shields.io/badge/Type-Government-1A3A6B?style=flat-square">
        <br/><br/>
        <b>Role:</b> Financial support and research grants<br/>(Project 1022677)
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/partners/siiia.webp" alt="SIIIA MATH Logo" height="70" style="margin-bottom: 15px;"><br/>
        <b>SIIIA MATH</b><br/>
        <sub>Soluciones de Ingeniería, México</sub><br/><br/>
        <a href="http://www.siiia.com.mx"><img alt="Website" src="https://img.shields.io/badge/Website-blue?style=flat-square"></a>
        <img alt="Type: R&D Company" src="https://img.shields.io/badge/Type-R%26D%20Company-orange?style=flat-square">
        <br/><br/>
        <b>Role:</b> Technology transfer, applied R&D, and computational infrastructure
      </div>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/partners/umsnh.webp" alt="UMSNH Logo" height="70" style="margin-bottom: 15px;"><br/>
        <b>UMSNH</b><br/>
        <sub>Universidad Michoacana de S.N.H.</sub><br/><br/>
        <a href="http://www.umich.mx"><img alt="Website" src="https://img.shields.io/badge/Website-darkred?style=flat-square"></a>
        <img alt="Type: University" src="https://img.shields.io/badge/Type-University-1A3A6B?style=flat-square">
        <br/><br/>
        <b>Role:</b> Academic collaboration, research infrastructure, and graduate formation
      </div>
    </td>
    <td width="50%" valign="top" align="center">
      <div style="border: 1px solid #d0d7de; border-radius: 12px; padding: 20px; height: 100%;">
        <img src="docs/partners/cimne.webp" alt="CIMNE Logo" height="70" style="margin-bottom: 15px;"><br/>
        <b>Aula CIMNE-Morelia</b><br/>
        <sub>Research collaboration space</sub><br/><br/>
        <a href="https://aulas.cimne.com/aula/aula-morelia/"><img alt="Website" src="https://img.shields.io/badge/Website-orange?style=flat-square"></a>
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

1. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Pedraza-Jiménez, G., Guzmán-Torres, J. A., & Tinoco-Ruiz, J. G. (2025). *"mGFD: A meshless generalized finite difference method"*. **Computers and Mathematics with Applications**, 195, 396-418. [DOI: 10.1016/j.camwa.2025.07.034](https://doi.org/10.1016/j.camwa.2025.07.034)

### Related Publications

2. **Pedraza-Jiménez, G.**, Tinoco-Guerrero, G., Domínguez-Mota, F. J., Guzmán-Torres, J. A., & Tinoco-Ruiz, J. G. (2025). *"mGFD: CloudGenerator"*. **Software Impacts**, 23, 100721. [DOI: 10.1016/j.simpa.2024.100721](https://doi.org/10.1016/j.simpa.2024.100721)
3. **Tinoco-Guerrero, G.**, Arias-Rojas, H., Guzmán-Torres, J. A., Román-Gutiérrez, R., & Tinoco-Ruiz, J. G. (2023). *"A meshless finite difference scheme applied to the numerical solution of wave equation in highly irregular space regions"*. **Computers & Mathematics with Applications**, 136, 25-33. [DOI: 10.1016/j.camwa.2023.01.035](https://doi.org/10.1016/j.camwa.2023.01.035)
4. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Guzmán-Torres, J. A., Román-Gutiérrez, R., & Tinoco-Ruiz, J. G. (2023). *"Study of the stability of a meshless generalized finite difference scheme applied to the wave equation"*. **Frontiers in Applied Mathematics and Statistics**, 9, 1214022. [DOI: 10.3389/fams.2023.1214022](https://doi.org/10.3389/fams.2023.1214022)
5. **Tinoco-Guerrero, G.**, Domínguez-Mota, F. J., Guzmán-Torres, J. A., & Tinoco-Ruiz, J. G. (2022). *"Numerical solution of diffusion equation using a method of lines and generalized finite differences"*. **Revista Internacional de Métodos Numéricos para Cálculo y Diseño en Ingeniería**, 38(2), 24. [DOI: 10.23967/j.rimni.2022.06.003](https://doi.org/10.23967/j.rimni.2022.06.003)

### BibTeX Citation

```bibtex
@article{tinoco2025mgfd,
  title={mGFD: A meshless generalized finite difference method},
  author={Tinoco-Guerrero, Gerardo and Domínguez-Mota, Francisco Javier and Pedraza-Jiménez, Gabriela and Guzmán-Torres, José Alberto and Tinoco-Ruiz, José Gerardo},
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
