---
title: Inicio
hide:
  - navigation
  - toc
---

<div class="mgfd-hero" markdown="block">

<span class="mgfd-hero-kicker">Laboratorio de Investigación mGFD · v0.13.3</span>

![Logotipo de mGFD](logo/logo-light.svg){ .mgfd-wordmark .logo-light-only }
![Logotipo de mGFD](logo/logo-dark.svg){ .mgfd-wordmark .logo-dark-only }

<p class="mgfd-hero-lead">
Benchmarks numéricos reproducibles, 100 nubes de puntos calibradas en área sobre 20 lagos reales, seguimiento histórico de precisión por versión y metodología matemática extendida para la librería <a href="https://gstinoco.github.io/mGFD/es/">mGFD</a>.
</p>

<div class="mgfd-badges">
  <a href="https://gstinoco.github.io/mGFD/es/"><img src="https://img.shields.io/badge/Librer%C3%ADa-mGFD%20Docs-0284C7?style=flat-square" alt="Documentación de mGFD"></a>
  <a href="https://pypi.org/project/mGFD/"><img src="https://img.shields.io/pypi/v/mGFD?color=0F172A&style=flat-square" alt="PyPI"></a>
  <a href="https://doi.org/10.5281/zenodo.24913186"><img src="https://img.shields.io/badge/Dataset%20DOI-10.5281%2Fzenodo.24913186-2E8B57?style=flat-square" alt="DOI del conjunto de datos"></a>
  <a href="https://doi.org/10.5281/zenodo.15658571"><img src="https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.15658571-007ec6?style=flat-square" alt="DOI del software"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="Licencia MIT"></a>
</div>

<div class="mgfd-hero-actions" markdown="block">
[Ver resultados v0.13.3](results/index.md){ .md-button .md-button--primary }
[Historial de versiones](results/version-history.md){ .md-button }
[20 lagos reales](datasets.md){ .md-button }
[Metodología completa](methodology.md){ .md-button }
</div>

</div>

<div class="mgfd-stats">
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">5,770</span>
    <span class="mgfd-stat-label">Corridas validadas en 20 lagos reales (v0.13.3)</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">0</span>
    <span class="mgfd-stat-label">Divergencias en las 9 familias de EDP (O2 y O4)</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">6.44e-11</span>
    <span class="mgfd-stat-label">RMSE mediano de Poisson a 4.º orden (Escala 5)</span>
  </div>
  <div class="mgfd-stat">
    <span class="mgfd-stat-value">12.2x</span>
    <span class="mgfd-stat-label">Aceleración CUDA NativeAMG frente a CPU spsolve (RTX 4060)</span>
  </div>
</div>

## Qué publica este laboratorio

El paquete instalable de Python vive aparte en [gstinoco/mGFD](https://github.com/gstinoco/mGFD). Aquí reunimos los experimentos, las nubes geográficas, los archivos CSV históricos y las derivaciones matemáticas que respaldan cada versión.

<div class="mgfd-cards" markdown="block">

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">01 · Validación</span>

### Matriz de convergencia (9 EDP)

Precisión mediana, órdenes observados y tiempos en CPU frente a CUDA sobre 20 lagos y 5 escalas (`4,590` corridas principales) con cero divergencias en segundo y cuarto orden.

[Consultar resultados de las 9 EDP &rarr;](results/index.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">02 · Historial</span>

### Comparativa (`v0.13.1` a `v0.13.3`)

Cada versión archiva sus tablas CSV y metadatos de hardware dentro de `results/history/` para contrastar precisión y tiempos (`2.10x` más rápido en total y `3.12x` en CUDA en `v0.13.3`).

[Ver historial de versiones &rarr;](results/version-history.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">03 · Conjuntos de datos</span>

### 20 cuencas geográficas reales

100 nubes de puntos calibradas en área (`418` a `46,229` nodos) que cubren lagos cráter suaves, fosas tectónicas angostas y cuencas con islas, archivadas en Zenodo.

[Explorar los 20 lagos &rarr;](datasets.md){ .mgfd-card-link }
</div>

<div class="mgfd-card" markdown="block">
<span class="mgfd-card-tag">04 · Referencia completa</span>

### Teoría, 9 EDP y protocolo

Derivaciones matemáticas completas, catálogo exacto de las 9 EDP analíticas, fórmulas de error y comandos para repetir cada tabla y figura en tu equipo.

[Leer metodología completa &rarr;](methodology.md){ .mgfd-card-link }
</div>

</div>

## Flujo automatizado de validación

Todas las cifras publicadas salen de scripts deterministas y reanudables que ejecutan directamente la versión publicada de `mGFD`.

```mermaid
flowchart LR
    A["20 contornos base<br/>data/*/*_contours.csv"] --> B["100 nubes de puntos<br/>Escalas 1 a 5 (Zenodo)"]
    B --> C["5,770 simulaciones<br/>4,590 base + 1,180 estudios"]
    C --> D["Archivo histórico<br/>results/history/vX.Y.Z/"]
    D --> E["Figuras y comparador<br/>plot_results.py y compare_versions.py"]
```

## Respaldo institucional

Este laboratorio se mantiene en la Universidad Michoacana de San Nicolás de Hidalgo (UMSNH) con apoyo académico, público y tecnológico en México.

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
