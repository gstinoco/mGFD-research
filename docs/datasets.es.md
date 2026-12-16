# 20 lagos reales (100 nubes de puntos)

Probar un método sin malla únicamente en cuadrados y círculos oculta los casos geométricos difíciles: penínsulas estrechas, bahías dentadas, canales largos e islas muy próximas. Este conjunto reúne **100 nubes calibradas en área** generadas a partir de **20 lagos reales** en 5 niveles uniformes de refinamiento.

Cada contorno de orilla (`*_contours.csv`) vive dentro de `data/`, mientras que las 100 nubes pregeneradas y los archivos visuales de Escala 2 están archivados en Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) y se descargan con `python3 codes/download_data.py`.

## Catálogo geográfico

Los 20 lagos cubren las Escalas 1 a 5 en el benchmark principal. Cinco cuencas representativas (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca** y **Ness**) alojan además los tres estudios focalizados y la galería visual de Escala 2:

| Lago | Código | Región | Rasgos geométricos | Rol |
| :--- | :---: | :--- | :--- | :--- |
| Alchichica | `ALC` | México | Lago cráter circular compacto sin islas | Benchmark |
| Baikal | `BAI` | Rusia | Fosa tectónica alargada con 1 isla (`aspect = 3.75`) | Benchmark |
| Balkhash | `BAL` | Kazajistán | Cuenca en media luna con 4 islas y estrechos angostos | Benchmark |
| Caspio | `CAS` | Eurasia | Mar interior extenso con arcos suaves y golfos marcados | Benchmark |
| Catemaco | `CAT` | México | Lago volcánico compacto con 2 islas interiores | Benchmark |
| Chapala | `CHA` | México | Cuenca mexicana alargada de perímetro suave (`aspect = 3.03`) | Benchmark |
| Cuitzeo | `CUI` | México | Cuenca fragmentada con penínsulas angostas y 1 isla | Benchmark |
| Erie | `ERI` | Norteamérica | Gran Lago asimétrico con 1 isla | Benchmark |
| Huron | `HUR` | Norteamérica | Cuenca con múltiples bahías y 3 islas principales | Representativo |
| Ladoga | `LAD` | Rusia | Cuenca nórdica con fiordos dentados y 3 islas | Benchmark |
| Malawi | `MAL` | África | Fosa tectónica larga y angosta (`aspect = 4.94`) | Benchmark |
| Metztitlán | `MET` | México | Cuenca sinuosa con concavidad moderada sin islas | Benchmark |
| Ness | `NES` | Escocia | Canal glaciar estrecho con relación de aspecto extrema (`6.33`) | Representativo |
| Patzcuaro | `PAT` | México | Cuenca volcánica en forma de C con 4 islas centrales | Representativo |
| Poopo | `POO` | Bolivia | Cuenca somera con 1 isla central y lóbulos salientes | Benchmark |
| Santa Maria del Oro | `SMO` | México | Lago cráter casi circular sin huecos | Benchmark |
| Titicaca | `TIT` | Sudamérica | Dos subcuencas unidas por un estrecho, con 4 islas | Representativo |
| Yuriria | `YUR` | México | Embalse compacto con 1 isla y entradas marcadas | Benchmark |
| Zempoala | `ZEM` | México | Lóbulos de montaña interconectados con 1 isla | Benchmark |
| Zirahuen | `ZIR` | México | Lago volcánico de orilla suave sin islas | Representativo |

## Escalas de discretización calibradas por área

Aunque todos los contornos caben dentro de $[0, 1]^2$, el área neta de agua $|\Omega|$ cambia más de `16x`, de `0.0419` (`Ness`) a `0.6992` (`Alchichica`). Usar un solo espaciamiento fijo $h$ en los 20 lagos arrojaría tamaños de nube muy desiguales.

Para que los grados de libertad resulten comparables entre cuencas en cada nivel $s \in \{1, 2, 3, 4, 5\}$, `codes/generate_datasets.py` ajusta el espaciamiento base $h_{\text{base}}(s)$ por $\sqrt{|\Omega| / 0.30}$:

$$h_{\text{target}}(\Omega, s) = h_{\text{base}}(s) \cdot \operatorname{clip}\!\left(\sqrt{\frac{|\Omega|}{0.30}}, \, 0.55, \, 1.35\right),$$

con $h_{\text{base}} = \{0.024, 0.015, 0.0094, 0.0058, 0.0028\}$. Así las medianas sobre los 20 lagos son `735` (Escala 1), `1,530` (Escala 2), `3,554` (Escala 3), `8,788` (Escala 4) y `36,501` nodos (Escala 5).

### Censo completo de las 100 nubes

Conteos exactos registrados en `data/manifest.json`:

| Lago | Área | Islas | Aspecto | Escala 1 | Escala 2 | Escala 3 | Escala 4 | Escala 5 | Razón 5 / 1 |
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

## Cargar una nube de lago en `mGFD v0.13.3`

Cada archivo `<Slug>_cloud.csv` guarda una matriz $m \times 3$ con columnas `[x, y, flag]` (`0` interior, `1` borde exterior, `2` frontera de isla) sin necesidad de archivos de malla:

```python
import numpy as np
from mGFD import Cloud, Dirichlet, Domain, PDE, Solver

cloud = Cloud.from_file("data/Patzcuaro/5/Patzcuaro_cloud.csv")
phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)
src = lambda x, y: 10.0 * np.exp(2.0 * x + y)

domain = Domain(cloud, Dirichlet(phi))
pde = PDE.poisson(source=src)
result = Solver(domain, pde, spatial_order=4, linear_solver="amg", device="cpu").solve()

print(result.error(phi), "| iteraciones:", result.iterations, "| tiempo:", f"{result.compute_time:.3f}s")
result.save("Patzcuaro_Poisson_S5_O4.vtp")
```

Siguiente: revisa cómo descargar, regenerar y volver a correr toda la suite en [Flujo reproducible](reproducibility.md).
