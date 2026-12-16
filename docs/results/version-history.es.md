# Historial de versiones (`v0.13.1` a `v0.13.3`)

A partir de `v0.13.1`, cada campaña archiva sus seis tablas CSV completas junto con un manifiesto `metadata.json` (commits de Git, CPU/GPU y versiones de Python, NumPy, SciPy y CuPy) dentro de `results/history/<tag>/`. Así cualquier regresión queda visible de inmediato y dos versiones pueden contrastarse en segundos con `codes/compare_versions.py`.

## `v0.13.2` frente a `v0.13.3`: aceleración con la misma precisión

Al ejecutar `python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot` se comparan las 9 familias de EDP a cuarto orden sobre los 20 lagos. En las **4,590 corridas principales**, el tiempo acumulado baja de `80,577.1 s` a `38,400.4 s` (**2.10x más rápido en total**, **1.98x en CPU** y **3.12x en CUDA**) y la precisión numérica queda intacta (razón mediana de RMSE igual a `1.000000`, $|\Delta p|$ mediano igual a `0.000000` en las 4,572 corridas convergidas en ambas versiones).

| Familia de EDP | CPU `spsolve` (`v0.13.2` -> `v0.13.3`) | CPU `AMG` (`v0.13.2` -> `v0.13.3`) | CUDA `AMG` (`v0.13.2` -> `v0.13.3`) | Paridad RMSE `O4` |
| :--- | :---: | :---: | :---: | :---: |
| `Poisson` | `2.84 s` -> `2.48 s` (`1.14x`) | `1.48 s` -> `1.37 s` (`1.08x`) | `1.10 s` -> `0.95 s` (`1.16x`) | `1.00x` |
| `Poisson_Neumann` | `3.03 s` -> `2.49 s` (`1.22x`) | `2.03 s` -> `1.51 s` (`1.35x`) | `2.54 s` -> `1.02 s` (`2.50x`) | `1.00x` |
| `Perturbation` | `11.79 s` -> `11.74 s` (`1.00x`) | `17.29 s` -> `14.66 s` (`1.18x`) | `13.16 s` -> `5.00 s` (`2.63x`) | `1.00x` |
| `Heat` | `30.06 s` -> `20.00 s` (`1.50x`) | `90.99 s` -> `39.15 s` (`2.32x`) | `23.09 s` -> `6.72 s` (`3.44x`) | `1.00x` |
| `Heat_Neumann` | `18.26 s` -> `11.90 s` (`1.53x`) | `60.64 s` -> `28.87 s` (`2.10x`) | `17.22 s` -> `5.05 s` (`3.41x`) | `1.00x` |
| `Advection_Diffusion` | `78.75 s` -> `47.17 s` (`1.67x`) | `172.15 s` -> `82.32 s` (`2.09x`) | `37.32 s` -> `11.38 s` (`3.28x`) | `1.00x` |
| `Advection_Reaction_Diffusion` | `132.53 s` -> `90.04 s` (`1.47x`) | `315.64 s` -> `137.75 s` (`2.29x`) | `49.06 s` -> `17.64 s` (`2.78x`) | `1.00x` |
| `Wave` | `322.16 s` -> `198.65 s` (`1.62x`) | `341.34 s` -> `96.54 s` (`3.54x`) | `54.11 s` -> `16.27 s` (`3.33x`) | `1.00x` |
| `Wave_Neumann` | `132.12 s` -> `90.39 s` (`1.46x`) | `150.23 s` -> `50.59 s` (`2.97x`) | `31.12 s` -> `9.13 s` (`3.41x`) | `1.00x` |

<figure class="mgfd-figure" markdown="block">
![Comparativa de aceleración v0.13.2 frente a v0.13.3 en Escala 5](../figures/fig_compare_v0.13.2_vs_v0.13.3.png)
<figcaption markdown="span">Fig 3a. Aceleración mediana de tiempo de cómputo en Escala 5 entre mGFD v0.13.2 y v0.13.3 en los 20 lagos y las 9 familias de EDP a cuarto orden con la misma precisión numérica.</figcaption>
</figure>

### Qué cambió entre `v0.13.2` y `v0.13.3`

Todas las mejoras siguen en Python puro con Numba y CuPy (`py3-none-any.whl`) sin modificar la API pública:

- Los kernels nativos CUDA C (`RawModule`) capturados en CUDA Graphs quitan la sobrecarga de lanzamiento de CuPy dentro del ciclo V de `NativeAMG` (`0.827 ms` -> `0.197 ms`, `4.20x` más rápido) y del filtro de velocidad BiCGSTAB + Jacobi de 4 iteraciones (`4.87x`), lo que acelera los problemas transitorios en CUDA de `2.63x` a `3.44x`.
- Los espacios de trabajo Krylov preasignados en CPU y CUDA (`_krylov.py`), la factorización LU densa en Numba para el nivel grueso de AMG (`n_c <= 400`) y el suavizador determinista Gauss-Seidel simétrico paralelo por bloques (activo desde `450,000` entradas no nulas con localidad `>= 0.80`) suprimen la contención OpenMP/OpenBLAS y aceleran `CPU NativeAMG` de `2.09x` a `3.54x` en problemas transitorios de Escala 5.
- Las consultas KD-tree por lotes con PCA 2x2 en Numba para normales (`24x` más rápido) y el empalme directo de filas CSR en el nodo fantasma de Neumann (`7.8x`) reducen el costo de ensamblaje en dominios irregulares finos.
- En `CloudGenerator`, el muestreador Bridson 2D de disco de Poisson compilado en Numba, las distancias exactas a segmentos de polilínea, la escritura CSV por bloques y la rasterización de gráficas con más de `10,000` nodos bajan un benchmark controlado de 12 casos (5 lagos) de `152.85 s` a `5.58 s` (`27.4x` en conjunto; `22x` a `183x` en nubes naturales y diferencia `0.0e+00` en los 153,933 nodos regulares).

## `v0.13.1` frente a `v0.13.2`: salto de precisión y estabilidad

Al ejecutar `python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot` se comparan las 9 familias de EDP lado a lado en segundo y cuarto orden (medianas de 20 lagos en CPU):

| Familia de EDP | `O2` `v0.13.1` | `O2` `v0.13.2` | Mejora `O2` | `O4` `v0.13.1` | `O4` `v0.13.2` | Mejora `O4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` | `1.11e-04` | `1.31e-06` | `84.9x` | `6.44e-11` | `6.44e-11` | `1.00x` |
| `Poisson_Neumann` | `2.25e-02` | `9.34e-06` | `2,408x` | `2.02e-02` | `5.80e-07` | `34,797x` |
| `Perturbation` | `2.55e-06` | `2.24e-06` | `1.14x` | `7.82e-07` | `7.82e-07` | `1.00x` |
| `Heat` | `8.65e-06` | `2.05e-07` | `42.2x` | `1.07e-07` | `9.16e-11` | `1,172x` |
| `Heat_Neumann` | `5.71e-04` | `2.46e-06` | `233x` | `4.67e-04` | `1.18e-07` | `3,955x` |
| `Advection_Diffusion` | `1.27e-05` | `8.52e-07` | `14.9x` | `1.49e-07` | `1.75e-09` | `85.6x` |
| `Advection_Reaction_Diffusion` | `2.28e-05` | `5.17e-07` | `44.0x` | `5.46e-10` | `4.30e-10` | `1.27x` |
| `Wave` | `1.46e-03` | `1.19e-06` | `1,227x` | `3.97e+15` | `8.58e-08` | `4.6e+22x` (estabilizada) |
| `Wave_Neumann` | `1.48e-02` | `4.94e-06` | `2,993x` | `2.62e-01` | `3.29e-07` | `796,971x` |

<figure class="mgfd-figure" markdown="block">
![Comparativa de precisión v0.13.1 frente a v0.13.2 en Escala 5](../figures/fig_compare_v0.13.1_vs_v0.13.2.png)
<figcaption markdown="span">Fig 3b. Factor de mejora en el RMSE mediano de Escala 5 entre mGFD v0.13.1 y v0.13.2 en los 20 lagos y las 9 familias de EDP. La barra rayada indica la estabilización de Wave en cuarto orden.</figcaption>
</figure>

### Qué cambió entre `v0.13.1` y `v0.13.2`

Cada ganancia de la tabla corresponde a un cambio puntual en el núcleo numérico:

- La cancelación de error cúbico en estrellas interiores no simétricas de `O(h^2)` elevó las pendientes de convergencia Dirichlet de `~1.05` a `2.13`–`2.26`; el error bajó `84.9x` en `Poisson O2`, `42.2x` en `Heat O2` y `44.0x` en `Advection_Reaction_Diffusion O2`.
- La eliminación de nodo fantasma para Neumann (`apply_ghost_neumann`), junto con las normales cuadráticas y bisectrices en esquinas, bajó el error en `Poisson_Neumann` en `2,408x` (`O2`) y `34,797x` (`O4`), y en `Heat_Neumann` en `233x` (`O2`) y `3,955x` (`O4`).
- `BDF4` automático (`time_scheme="auto"`) quitó el límite temporal de segundo orden de Crank-Nicolson en `O(h^4)`, lo que mejoró `Heat O4` por `1,172x` y `Advection_Diffusion O4` por `85.6x`.
- El filtro resolvente real de tercer orden $F_3$ (`wave_filter=True`, `symmetric=False`, $\beta = 0.25$) estabilizó `Wave O4` desde `3.97e+15` hasta `8.58e-08` (orden `3.16`), mejoró `Wave O2` en `1,227x` al prescindir del recorte difusivo de la simetrización y redujo `Wave_Neumann O4` en `796,971x` hasta `3.29e-07` (orden `4.03`).

## Comparar versiones en tu equipo

Desde la terminal se compara cualquier instantánea en `results/history/<tag>/` o `latest`. La opción `--metric auto` grafica aceleración cuando la precisión coincide y factor de mejora en RMSE en caso contrario:

```bash
python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot
python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot
```

Siguiente: consulta los estudios biarmónico, adaptativo y de escalamiento en [Estudios focalizados](studies.md).
