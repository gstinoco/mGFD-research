# 20 Real Lakes (100 Point Clouds)

Testing a meshless solver only on squares and circles hides the hard geometric edge cases: narrow peninsulas, jagged bays, elongated channels, and closely spaced islands. This dataset provides **100 area-calibrated point clouds** built from **20 real-world lakes** across 5 uniform refinement levels.

Every shoreline contour (`*_contours.csv`) is tracked directly inside `data/`, while all 100 pre-generated clouds and Scale 2 visual assets are archived permanently on Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) and fetched locally with `python3 codes/download_data.py`.

## Geographic catalog

All 20 lakes span Scales 1 through 5 in the primary benchmark. Five representative geometries (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca**, and **Ness**) also host the three focused scientific studies and the Scale 2 visual archive:

| Lake | Code | Region | Geometric profile | Role |
| :--- | :---: | :--- | :--- | :--- |
| Alchichica | `ALC` | Mexico | Compact circular crater lake without islands | Benchmark |
| Baikal | `BAI` | Russia | Elongated tectonic basin with 1 island (`aspect = 3.75`) | Benchmark |
| Balkhash | `BAL` | Kazakhstan | Crescent basin with 4 islands and tight straits | Benchmark |
| Caspio | `CAS` | Eurasia | Large inland sea mixing smooth arcs and indented gulfs | Benchmark |
| Catemaco | `CAT` | Mexico | Compact volcanic basin with 2 interior islands | Benchmark |
| Chapala | `CHA` | Mexico | Elongated Mexican lake with smooth outer shore (`aspect = 3.03`) | Benchmark |
| Cuitzeo | `CUI` | Mexico | Fragmented basin with narrow peninsulas and 1 island | Benchmark |
| Erie | `ERI` | North America | Asymmetric Great Lake shoreline with 1 island | Benchmark |
| Huron | `HUR` | North America | Multi-bay basin enclosing 3 major islands | Representative |
| Ladoga | `LAD` | Russia | Wide northern basin with jagged fjords and 3 islands | Benchmark |
| Malawi | `MAL` | Africa | Long rift-valley trench (`aspect = 4.94`) | Benchmark |
| Metztitlán | `MET` | Mexico | Winding concave basin without islands | Benchmark |
| Ness | `NES` | Scotland | Narrow glacial channel with extreme aspect ratio (`6.33`) | Representative |
| Patzcuaro | `PAT` | Mexico | C-shaped volcanic basin enclosing 4 central islands | Representative |
| Poopo | `POO` | Bolivia | Shallow basin with 1 central island and protruding lobes | Benchmark |
| Santa Maria del Oro | `SMO` | Mexico | Near-circular crater lake without holes | Benchmark |
| Titicaca | `TIT` | South America | Twin sub-basins joined by a narrow strait, with 4 islands | Representative |
| Yuriria | `YUR` | Mexico | Compact reservoir with 1 island and indented inlets | Benchmark |
| Zempoala | `ZEM` | Mexico | Interconnected mountain lobes with 1 island | Benchmark |
| Zirahuen | `ZIR` | Mexico | Smooth-perimeter volcanic lake without holes | Representative |

## Area-calibrated discretization scales

Although every contour fits inside $[0, 1]^2$, the net water area $|\Omega|$ varies by more than `16x`, from `0.0419` (`Ness`) to `0.6992` (`Alchichica`). Using one fixed spacing $h$ across all 20 lakes would produce wildly unequal node counts.

To keep degrees of freedom comparable across basins at each refinement level $s \in \{1, 2, 3, 4, 5\}$, `codes/generate_datasets.py` scales a base spacing $h_{\text{base}}(s)$ by $\sqrt{|\Omega| / 0.30}$:

$$h_{\text{target}}(\Omega, s) = h_{\text{base}}(s) \cdot \operatorname{clip}\!\left(\sqrt{\frac{|\Omega|}{0.30}}, \, 0.55, \, 1.35\right),$$

with $h_{\text{base}} = \{0.024, 0.015, 0.0094, 0.0058, 0.0028\}$. Across the 20 lakes, median node counts are `735` (Scale 1), `1,530` (Scale 2), `3,554` (Scale 3), `8,788` (Scale 4), and `36,501` (Scale 5).

### Complete 100-cloud node census

Exact counts recorded in `data/manifest.json`:

| Lake | Area | Islands | Aspect | Scale 1 | Scale 2 | Scale 3 | Scale 4 | Scale 5 | 5 / 1 ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Alchichica | 0.6992 | 0 | 1.09 | 832 | 1,770 | 4,223 | 10,958 | 46,229 | 55.6x |
| Baikal | 0.0858 | 1 | 3.75 | 712 | 1,505 | 3,433 | 8,427 | 34,797 | 48.9x |
| Balkhash | 0.1067 | 4 | 1.98 | 844 | 1,748 | 3,776 | 9,122 | 36,995 | 43.8x |
| Caspio | 0.2880 | 0 | 1.80 | 679 | 1,505 | 3,511 | 8,762 | 36,477 | 53.7x |
| Catemaco | 0.5456 | 2 | 1.19 | 790 | 1,555 | 3,641 | 8,755 | 36,382 | 46.1x |
| Chapala | 0.1824 | 0 | 3.03 | 690 | 1,453 | 3,475 | 8,748 | 36,451 | 52.8x |
| Cuitzeo | 0.2089 | 1 | 3.00 | 716 | 1,489 | 3,501 | 8,781 | 36,485 | 51.0x |
| Erie | 0.1648 | 1 | 3.71 | 730 | 1,529 | 3,512 | 8,773 | 36,484 | 50.0x |
| Huron | 0.3922 | 3 | 1.10 | 835 | 1,661 | 3,684 | 8,951 | 36,859 | 44.1x |
| Ladoga | 0.4065 | 3 | 1.25 | 818 | 1,568 | 3,665 | 8,779 | 36,422 | 44.5x |
| Malawi | 0.0949 | 0 | 4.94 | 682 | 1,507 | 3,549 | 8,832 | 36,585 | 53.6x |
| Metztitlán | 0.2587 | 0 | 1.56 | 659 | 1,564 | 3,464 | 8,829 | 36,551 | 55.5x |
| Ness | 0.0419 | 0 | 6.33 | 418 | 813 | 1,801 | 4,340 | 17,287 | 41.4x |
| Patzcuaro | 0.2841 | 4 | 1.09 | 841 | 1,694 | 3,701 | 8,993 | 36,702 | 43.6x |
| Poopo | 0.2860 | 1 | 1.84 | 760 | 1,505 | 3,551 | 8,803 | 36,513 | 48.0x |
| Santa Maria del Oro | 0.6912 | 0 | 1.10 | 845 | 1,760 | 4,187 | 10,837 | 45,818 | 54.2x |
| Titicaca | 0.2665 | 4 | 2.19 | 818 | 1,727 | 3,764 | 9,115 | 36,871 | 45.1x |
| Yuriria | 0.2738 | 1 | 1.99 | 735 | 1,479 | 3,554 | 8,788 | 36,459 | 49.6x |
| Zempoala | 0.2098 | 1 | 2.45 | 724 | 1,530 | 3,591 | 8,784 | 36,501 | 50.4x |
| Zirahuen | 0.4951 | 0 | 1.11 | 693 | 1,422 | 3,479 | 8,626 | 36,287 | 52.4x |

## Loading a lake cloud in `mGFD v0.13.2`

Every `<Slug>_cloud.csv` stores an $m \times 3$ table `[x, y, flag]` (`0` interior, `1` outer shoreline, `2` island boundary) with no mesh file required:

```python
import numpy as np
from mGFD import Cloud, Dirichlet, Domain, PDE, Solver

cloud = Cloud.from_file("data/Patzcuaro/5/Patzcuaro_cloud.csv")
phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)
src = lambda x, y: 10.0 * np.exp(2.0 * x + y)

domain = Domain(cloud, Dirichlet(phi))
pde = PDE.poisson(source=src)
result = Solver(domain, pde, spatial_order=4, linear_solver="amg", device="cpu").solve()

print(result.error(phi), "| iterations:", result.iterations, "| time:", f"{result.compute_time:.3f}s")
result.save("Patzcuaro_Poisson_S5_O4.vtp")
```

Next: see how to download, regenerate, and re-run the entire benchmark suite in [Reproducible Workflow](reproducibility.md).
