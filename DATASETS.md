<div align="center">

# Benchmark Datasets

*Real-world irregular geographic point clouds generated with mGFD v0.13.0*

</div>

The `mGFD` research laboratory provides a uniform suite of unstructured point clouds derived from 20 real-world lakes. These domains cover smooth crater lakes, elongated tectonic trenches, multi-island basins, and deeply fragmented shorelines. Every cloud is normalized to a unit maximum span inside $[0, 1]^2$ and generated from its exact shoreline contour (`*_contours.csv`) using the `generate_cloud_natural` Poisson-disk and Lloyd-relaxation engine in `mGFD v0.13.0`. The 20 raw shoreline contours are tracked in `data/`, while all 100 pre-generated clouds and Scale 2 visual assets are archived on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) and restored via `python3 codes/download_data.py`.

## 1. Geographic Regions

All 20 lakes carry the exact same five discretization levels (Scales 1 through 5, totaling **100 point clouds**) and participate in the primary numerical benchmark. Five representative lakes are designated for curated Scale 2 visual assets (`results/showcase/`) and the four focused methodological studies (radial weight kernels, Biharmonic operators, $h$-adaptivity, and multi-solver AMG scaling): **Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**.

| Region Name | Abbreviation | Location | Geometric Features | Role |
| :--- | :---: | :--- | :--- | :--- |
| **Alchichica** | `ALC` | Mexico | Compact circular crater lake without islands. | Benchmark |
| **Baikal** | `BAI` | Russia | Elongated tectonic basin with one interior island (`aspect = 3.75`). | Benchmark |
| **Balkhash** | `BAL` | Kazakhstan | Crescent-shaped basin with four islands and narrow straits. | Benchmark |
| **Caspio** | `CAS` | Eurasia | Large enclosed inland sea combining smooth arcs and indented gulfs. | Benchmark |
| **Catemaco** | `CAT` | Mexico | Compact volcanic lake containing two interior islands. | Benchmark |
| **Chapala** | `CHA` | Mexico | Elongated Mexican basin with smooth outer coastline (`aspect = 3.03`). | Benchmark |
| **Cuitzeo** | `CUI` | Mexico | Fragmented basin with narrow peninsulas and one internal island. | Benchmark |
| **Erie** | `ERI` | North America | Elongated Great Lake with asymmetric shoreline curvature and one island. | Benchmark |
| **Huron** | `HUR` | North America | Large multi-bay basin containing three major islands. | Representative |
| **Ladoga** | `LAD` | Russia | Wide northern basin with jagged fjords and three interior islands. | Benchmark |
| **Malawi** | `MAL` | Africa | Long, straight rift valley trench (`aspect = 4.94`). | Benchmark |
| **Metztitlán** | `MET` | Mexico | Irregular winding basin with moderate concavity. | Benchmark |
| **Ness** | `NES` | Scotland | Narrow glacial channel with the highest aspect ratio (`6.33`). | Representative |
| **Patzcuaro** | `PAT` | Mexico | C-shaped volcanic basin enclosing four central islands. | Representative |
| **Poopo** | `POO` | Bolivia | Shallow saline basin with one central island and protruding lobes. | Benchmark |
| **Santa Maria del Oro** | `SMO` | Mexico | Near-circular volcanic crater lake without interior holes. | Benchmark |
| **Titicaca** | `TIT` | South America | Two sub-basins joined by a tight strait, with four interior islands. | Representative |
| **Yuriria** | `YUR` | Mexico | Compact artificial reservoir with one island and indented inlets. | Benchmark |
| **Zempoala** | `ZEM` | Mexico | Interconnected mountain lobes with one interior island. | Benchmark |
| **Zirahuen** | `ZIR` | Mexico | Compact, smooth-perimeter mountain lake without holes. | Representative |

## 2. Area-Calibrated Discretization Scales

Although every shoreline contour fits inside $[0, 1]^2$, the net interior area $|\Omega|$ varies by more than a factor of 16, from $0.0419$ (`Ness`) to $0.6992$ (`Alchichica`). Using a single fixed spacing $h$ across all 20 lakes would produce wildly unequal node counts, making cross-geometry runtime comparisons inconsistent.

To keep the number of degrees of freedom comparable across regions at each refinement level $s \in \{1, 2, 3, 4, 5\}$, the dataset generator scales a base spacing $h_{\text{base}}(s)$ by the square root of the normalized domain area:

$$h_{\text{target}}(\Omega, s) = h_{\text{base}}(s) \cdot \operatorname{clip}\!\left(\sqrt{\frac{|\Omega|}{0.30}}, \, 0.55, \, 1.35\right),$$

where $h_{\text{base}} = \{0.024, 0.015, 0.0094, 0.0058, 0.0028\}$ for Scales 1 through 5. Across all 20 lakes, this calibration yields median total node counts of 735 (Scale 1), 1,530 (Scale 2), 3,554 (Scale 3), 8,788 (Scale 4), and 36,501 (Scale 5).

### Complete Discretization Census (100 Point Clouds)

Exact counts recorded in [manifest.json](data/manifest.json) for all 100 generated point clouds (20 geographic regions $\times$ 5 scales):

| Geographic Region | Area | Holes | Aspect Ratio | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 | 5 / 1 Ratio | Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Alchichica** | 0.6992 | 0 | 1.09 | 832 | 1,770 | 4,223 | 10,958 | 46,229 | 55.6x | Benchmark |
| **Baikal** | 0.0858 | 1 | 3.75 | 712 | 1,505 | 3,433 | 8,427 | 34,797 | 48.9x | Benchmark |
| **Balkhash** | 0.1067 | 4 | 1.98 | 844 | 1,748 | 3,776 | 9,122 | 36,995 | 43.8x | Benchmark |
| **Caspio** | 0.2880 | 0 | 1.80 | 679 | 1,505 | 3,511 | 8,762 | 36,477 | 53.7x | Benchmark |
| **Catemaco** | 0.5456 | 2 | 1.19 | 790 | 1,555 | 3,641 | 8,755 | 36,382 | 46.1x | Benchmark |
| **Chapala** | 0.1824 | 0 | 3.03 | 690 | 1,453 | 3,475 | 8,748 | 36,451 | 52.8x | Benchmark |
| **Cuitzeo** | 0.2089 | 1 | 3.00 | 716 | 1,489 | 3,501 | 8,781 | 36,485 | 51.0x | Benchmark |
| **Erie** | 0.1648 | 1 | 3.71 | 730 | 1,529 | 3,512 | 8,773 | 36,484 | 50.0x | Benchmark |
| **Huron** | 0.3922 | 3 | 1.10 | 835 | 1,661 | 3,684 | 8,951 | 36,859 | 44.1x | Representative |
| **Ladoga** | 0.4065 | 3 | 1.25 | 818 | 1,568 | 3,665 | 8,779 | 36,422 | 44.5x | Benchmark |
| **Malawi** | 0.0949 | 0 | 4.94 | 682 | 1,507 | 3,549 | 8,832 | 36,585 | 53.6x | Benchmark |
| **Metztitlán** | 0.2587 | 0 | 1.56 | 659 | 1,564 | 3,464 | 8,829 | 36,551 | 55.5x | Benchmark |
| **Ness** | 0.0419 | 0 | 6.33 | 418 | 813 | 1,801 | 4,340 | 17,287 | 41.4x | Representative |
| **Patzcuaro** | 0.2841 | 4 | 1.09 | 841 | 1,694 | 3,701 | 8,993 | 36,702 | 43.6x | Representative |
| **Poopo** | 0.2860 | 1 | 1.84 | 760 | 1,505 | 3,551 | 8,803 | 36,513 | 48.0x | Benchmark |
| **Santa Maria del Oro** | 0.6912 | 0 | 1.10 | 845 | 1,760 | 4,187 | 10,837 | 45,818 | 54.2x | Benchmark |
| **Titicaca** | 0.2665 | 4 | 2.19 | 818 | 1,727 | 3,764 | 9,115 | 36,871 | 45.1x | Representative |
| **Yuriria** | 0.2738 | 1 | 1.99 | 735 | 1,479 | 3,554 | 8,788 | 36,459 | 49.6x | Benchmark |
| **Zempoala** | 0.2098 | 1 | 2.45 | 724 | 1,530 | 3,591 | 8,784 | 36,501 | 50.4x | Benchmark |
| **Zirahuen** | 0.4951 | 0 | 1.11 | 693 | 1,422 | 3,479 | 8,626 | 36,287 | 52.4x | Representative |

## 3. Directory Layout and Cloud Format

Each geographic folder under `research/data/<Region>/` contains the source contour file (`<Slug>_contours.csv`), a silhouette reference image, and numbered scale directories `1/` through `5/`. Inside each scale directory, only two files are stored: the numeric point cloud (`<Slug>_cloud.csv`) and its high-resolution preview (`<Slug>_cloud.png`). Heavy `.svg` vector exports are omitted, keeping the full 100-cloud repository footprint at 121 MB.

Every `<Slug>_cloud.csv` file stores an $m \times 3$ matrix with columns `[x, y, flag]`, where `flag = 0` marks interior nodes, `flag = 1` marks outer perimeter boundary nodes, and `flag = 2` marks internal island boundaries. No connectivity table or triangle mesh is stored on disk. Neighbor stars are constructed dynamically in memory via Numba-accelerated KD-trees (`compute_neighbors` and `compute_upwind_neighbors`), taking less than $0.05\,\text{s}$ even at Scale 5.

The master metadata file [manifest.json](data/manifest.json) records for every cloud its target spacing `target_h`, minimum pairwise distance `h_min`, empirical mean nearest-neighbor spacing `empirical_h`, interior and boundary node counts, and generation wall time.

## 4. Regeneration and Python Usage

All 100 clouds and `manifest.json` can be reproduced deterministically from the base contour CSVs in under nine minutes on a multi-core workstation (or updated incrementally with `--no-clean`):

```bash
python3 research/codes/generate_datasets.py --workers 6
```

Loading any cloud into the `mGFD v0.13.0` solver interface requires only a few lines. `Cloud.from_file` reads CSV, TXT, NPY, NPZ, VTP, VTU, JSON, and GeoJSON files directly, and `SolverResult.save` exports solutions in any of those formats as well as Pandas DataFrames or xarray Datasets:

```python
import numpy as np
from mGFD import Cloud, Dirichlet, PDE, Solver

# 1. Load an unstructured lake cloud (Scales 1 through 5 available for all 20 lakes)
cloud = Cloud.from_file("research/data/Patzcuaro/5/Patzcuaro_cloud.csv")
print(f"Nodes: {cloud.num_nodes} (interior={np.sum(cloud.interior_mask)}, boundary={np.sum(cloud.boundary_mask)})")

# 2. Define exact boundary data and Poisson PDE: u_xx + u_yy = 10 * exp(2x + y)
phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)
src = lambda x, y: 10.0 * np.exp(2.0 * x + y)
domain = cloud.set_boundary(Dirichlet(phi))
pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src, order=0)

# 3. Solve with 4th-order Wendland C4 stencils and NativeAMG (switch device="cuda" for GPU)
solver = Solver(
    domain=domain,
    pde=pde,
    spatial_order=4,
    weight_kernel="wendland_c4",
    linear_solver="amg",
    device="cpu",
)
result = solver.solve()

# 4. Evaluate error and export for ParaView
u_exact = phi(cloud.x, cloud.y)
rmse = float(np.sqrt(np.mean((result.solution - u_exact) ** 2)))
print(f"Time: {result.compute_time:.4f}s | RMSE: {rmse:.3e} | AMG iterations: {result.iterations}")
result.save("Patzcuaro_Poisson_S5_O4.vtp")
```
