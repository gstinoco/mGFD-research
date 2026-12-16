---
title: Home
hide:
  - navigation
  - toc
---

<div class="mgfd-hero" markdown="block">

<span class="mgfd-hero-kicker">mGFD Research Laboratory · v0.13.3</span>

![mGFD logo](logo/logo-light.svg){ .mgfd-wordmark .logo-light-only }
![mGFD logo](logo/logo-dark.svg){ .mgfd-wordmark .logo-dark-only }

<p class="mgfd-hero-lead">
Reproducible numerical benchmarks, 100 area-calibrated point clouds across 20 real-world lakes, versioned accuracy tracking, and extended mathematical derivations for the <a href="https://gstinoco.github.io/mGFD/">mGFD</a> Python library.
</p>

<div class="mgfd-badges">
  <a href="https://gstinoco.github.io/mGFD/"><img src="https://img.shields.io/badge/Core%20Library-mGFD%20Docs-0284C7?style=flat-square" alt="mGFD Core Library"></a>
  <a href="https://pypi.org/project/mGFD/"><img src="https://img.shields.io/pypi/v/mGFD?color=0F172A&style=flat-square" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.24913186"><img src="https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.24913186-2E8B57?style=flat-square" alt="Dataset DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.15658571"><img src="https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.15658571-007ec6?style=flat-square" alt="Software DOI"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License"></a>
</div>

<div class="mgfd-hero-actions" markdown="block">
[Explore v0.13.3 Results](results/index.md){ .md-button .md-button--primary }
[Version History](results/version-history.md){ .md-button }
[20 Real Lakes](datasets.md){ .md-button }
[Full Methodology](methodology.md){ .md-button }
</div>

</div>

<div class="mgfd-stats">
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">5,770</span>
    <span class="mgfd-stat-label">Validated runs across 20 real lakes (v0.13.3)</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">0</span>
    <span class="mgfd-stat-label">Divergences across all 9 PDE families (O2 and O4)</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">6.44e-11</span>
    <span class="mgfd-stat-label">Median 4th-order Poisson RMSE at Scale 5</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">12.2x</span>
    <span class="mgfd-stat-label">CUDA NativeAMG speedup over CPU spsolve (RTX 4060)</span>
  </div>
</div>

## What this laboratory publishes

The core Python package lives separately in [gstinoco/mGFD](https://github.com/gstinoco/mGFD). This repository holds every experiment, geographic cloud, archived CSV snapshot, and mathematical derivation used to validate each release.

<div class="mgfd-cards" markdown="block">

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">01 · Validation</span>

### 9-PDE convergence matrix

Median accuracy, convergence orders, and CPU vs CUDA runtimes across 20 lakes and 5 refinement scales (`4,590` primary runs) with zero divergences at second and fourth order.

[Inspect 9-PDE results &rarr;](results/index.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">02 · Version tracking</span>

### Release comparison (`v0.13.1` to `v0.13.3`)

Every release archives its complete CSV metrics and hardware metadata under `results/history/`, allowing transparent side-by-side accuracy and timing comparisons (`2.10x` faster overall and `3.12x` on CUDA in `v0.13.3`).

[View version history &rarr;](results/version-history.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">03 · Datasets</span>

### 20 real geographic basins

100 area-calibrated point clouds (`418` to `46,229` nodes) spanning smooth crater lakes, narrow tectonic trenches, and multi-island domains, archived permanently on Zenodo.

[Browse all 20 lakes &rarr;](datasets.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">04 · Complete reference</span>

### Full theory, 9 PDEs, and protocol

Complete mathematical derivations, every analytical PDE specification, exact metric formulas, and step-by-step commands to rerun every table and figure locally.

[Read full methodology &rarr;](methodology.md){ .mgfd-card-link }
</div>

</div>

## Automated validation pipeline

Every published number comes from a deterministic, resumable pipeline running directly on top of the released `mGFD` package.

```mermaid
flowchart LR
    A["20 Raw Contours<br/>data/*/*_contours.csv"] --> B["100 Point Clouds<br/>Scales 1 to 5 (Zenodo)"]
    B --> C["5,770 Simulations<br/>4,590 primary + 1,180 studies"]
    C --> D["Versioned Archive<br/>results/history/vX.Y.Z/"]
    D --> E["Figures &amp; Comparator<br/>plot_results.py &amp; compare_versions.py"]
```

## Institutional support

This research laboratory is maintained at the Universidad Michoacana de San Nicolás de Hidalgo (UMSNH) with academic, government, and industry partners in Mexico.

<div class="mgfd-partners" markdown="block">

<div class="mgfd-partner-card" markdown="block">
[![UMSNH](partners/umsnh.webp)](https://malla.umich.mx/)

[Universidad Michoacana de San Nicolás de Hidalgo](https://malla.umich.mx/)
</div>

<div class="mgfd-partner-card" markdown="block">
[![SECIHTI](partners/secihti.webp)](https://secihti.mx/)

[SECIHTI](https://secihti.mx/)
</div>

<div class="mgfd-partner-card" markdown="block">
[![Aula CIMNE-Morelia](partners/cimne.webp)](https://aulas.cimne.com/)

[Aula CIMNE-Morelia](https://aulas.cimne.com/)
</div>

<div class="mgfd-partner-card" markdown="block">
[![SIIIA MATH](partners/siiia.webp)](https://siiia.com.mx/)

[SIIIA MATH](https://siiia.com.mx/)
</div>

</div>
