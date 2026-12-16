# Estudios científicos focalizados (`1,180` corridas)

Además de la batería sobre los 20 lagos, `codes/run_studies.py` ejecuta tres experimentos puntuales en cinco cuencas representativas (**Zirahuen**, **Patzcuaro**, **Huron**, **Titicaca** y **Ness**): operadores biarmónicos de cuarto orden (`100` corridas), refinamiento adaptativo sin malla (`80` corridas) y escalamiento de `NativeAMG` en CPU y CUDA (`1,000` corridas). Las `1,180` simulaciones terminaron sin errores.

## Estudio 1: operadores biarmónicos de cuarto orden (`100` corridas)

Con $u(x, y) = \sin(\pi x)\sin(\pi y)$, `study_biharmonic.csv` mide el ensamblaje directo de 14 términos ($\nabla^4 u = 4\pi^4 u$) y 15 términos ($\nabla^4 u + 3u$), junto con el problema acoplado simplemente apoyado ($\nabla^2 v = f$, $\nabla^2 u = v$) en las Escalas 1 a 5:

| Modo | Orden espacial | Escala 1 | Escala 2 | Escala 3 | Escala 4 | Escala 5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Directo $\nabla^4 u$ (14 términos, $L_2$ rel.) | `O(h^4)` | `3.893e-02` | `2.617e-02` | `1.484e-02` | `7.927e-03` | `3.192e-03` |
| Directo $\nabla^4 u + 3u$ (15 términos, $L_2$ rel.) | `O(h^4)` | `3.864e-02` | `2.597e-02` | `1.473e-02` | `7.867e-03` | `3.168e-03` |
| BVP acoplado (RMSE) | `O(h^2)` | `7.258e-05` | `3.295e-05` | `1.377e-05` | `5.503e-06` | `1.329e-06` |
| BVP acoplado (RMSE) | `O(h^4)` | `3.630e-07` | `7.117e-08` | `1.269e-08` | `1.401e-09` | `8.158e-11` |

La evaluación directa de cuartas derivadas baja de `3.89%` (Escala 1) a `0.319%` (Escala 5) sin introducir variables auxiliares, con ensamblaje en `0.284 s` en Escala 5 (**3.12x** más rápido que en `v0.13.2`). En el BVP acoplado, `O(h^4)` alcanza un RMSE mediano de `8.16e-11` en Escala 5 en `1.22 s` con `NativeAMG`, **16,291x** menor que `O(h^2)` sobre las mismas nubes.

<figure class="mgfd-figure" markdown="block">
![Convergencia del operador biarmónico y BVP acoplado](../figures/fig3_biharmonic_convergence.png)
<figcaption markdown="span">Fig 4. Precisión del operador biarmónico directo de 14 y 15 términos (izquierda) y convergencia del BVP acoplado (derecha) en las Escalas 1 a 5 sobre cinco lagos.</figcaption>
</figure>

## Estudio 2: refinamiento adaptativo sin malla (`80` corridas)

Una ecuación de Poisson con un pico gaussiano estrecho $u(x, y) = \exp(-80[(x - x_c)^2 + (y - y_c)^2])$ compara `Solver.solve_adaptive(dorfler_theta=0.45, indicator="combined")` desde Escala 1 contra el refinamiento uniforme de las Escalas 1 a 4 (`study_adaptivity.csv`).

En `Patzcuaro`, el refinamiento adaptativo de cuarto orden (`N = 1,051` en Nivel 3 y `N = 1,322` en Nivel 4) obtiene `RMSE = 9.19e-05` a `9.40e-05`, por debajo de Escala 4 uniforme en segundo orden (`RMSE = 1.36e-04`, `N = 8,993`), con **6.8x a 8.6x menos nodos** y cero fugas fuera de la costa o hacia el interior de las cuatro islas.

<figure class="mgfd-figure" markdown="block">
![Eficiencia del refinamiento adaptativo en cinco lagos](../figures/fig4_h_adaptivity_efficiency.png)
<figcaption markdown="span">Fig 5. RMSE frente al número total de nodos N para el refinamiento adaptativo de Dörfler y el refinamiento uniforme en los cinco lagos representativos.</figcaption>
</figure>

<figure class="mgfd-figure" markdown="block">
![Agrupación local de nodos en el Lago de Pátzcuaro](../figures/preview_patzcuaro_h_adaptivity.png)
<figcaption markdown="span">Fig 6. Agrupación local de nodos alrededor del pico gaussiano (&alpha; = 80) en el Lago de Pátzcuaro (4 islas), sin invasión de islas ni fugas exteriores.</figcaption>
</figure>

## Estudio 3: escalamiento de `NativeAMG` en CPU y CUDA (`1,000` corridas)

`study_amg_scaling.csv` compara `CPU spsolve`, `CPU Krylov + ILU`, `CPU NativeAMG` y `CUDA NativeAMG` en las Escalas 1 a 5 sobre cinco EDP en `O(h^2)` y `O(h^4)` (`1,000 / 1,000 ok`). Los problemas transitorios usan exactamente el mismo horizonte $t \in [0, 0.1]$ en los cuatro solvers.

Tiempos medianos en Escala 5 con `O(h^4)` sobre los cinco lagos representativos ($N_{\text{med}} = 36{,}702$):

| Familia de EDP | CPU `spsolve` | CPU `Krylov+ILU` | CPU `NativeAMG` | CUDA `NativeAMG` | Más rápido frente a `spsolve` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | `1.481 s` | `1.473 s` (436 it) | `0.530 s` (20 it) | `0.446 s` (29 it) | `3.32x` CUDA / `2.79x` CPU AMG |
| `Poisson_Neumann` (Mixta) | `1.352 s` | `2.182 s` (868 it) | `0.609 s` (25 it) | `0.499 s` (29 it) | `2.71x` CUDA / `2.22x` CPU AMG |
| `Perturbation` ($D=10^{-5}$) | `3.171 s` | `3.040 s` (2 it) | `5.099 s` (550 it) | `3.259 s` (1,530 it) | `1.04x` CPU BiCGSTAB+ILU |
| `Heat` (36 pasos) | `2.444 s` (`67.9 ms/p`) | `3.052 s` (`84.8 ms/p`) | `2.515 s` (`69.9 ms/p`) | `1.069 s` (`29.7 ms/p`) | `2.28x` CUDA AMG |
| `Wave` (125 pasos) | `5.625 s` (`45.0 ms/p`) | `4.261 s` (`34.1 ms/p`) | `2.762 s` (`22.1 ms/p`) | `1.167 s` (`9.3 ms/p`) | `4.82x` CUDA / `2.04x` CPU AMG |

En las corridas completas de Escala 5 sobre los 20 lagos (Fig. 8), `CUDA NativeAMG` supera a `CPU spsolve` en **las 9 familias de EDP** tanto a cuarto orden (hasta `12.21x` en `Wave` y `9.90x` en `Wave_Neumann`) como a segundo orden (`8.84x` en `Wave` y `7.12x` en `Wave_Neumann`). En `Perturbation` ($D = 10^{-5}$) con advección muy asimétrica, `CPU BiCGSTAB + ILU` resuelve Escala 5 en 2 iteraciones (`3.04 s`).

<figure class="mgfd-figure" markdown="block">
![Escalamiento de solvers lineales y NativeAMG en Escalas 1 a 5](../figures/fig5_amg_scaling_cpu_vs_gpu.png)
<figcaption markdown="span">Fig 7. Tiempo amortizado por paso en las Escalas 1 a 5 (mediana de cinco lagos representativos) para O(h<sup>2</sup>) arriba y O(h<sup>4</sup>) abajo.</figcaption>
</figure>

<figure class="mgfd-figure" markdown="block">
![Aceleración de NativeAMG frente a spsolve en Escala 5](../figures/fig6_cpu_vs_cuda_speedup.png)
<figcaption markdown="span">Fig 8. Aceleración mediana en Escala 5 (N = 36,501) de CPU NativeAMG y CUDA NativeAMG respecto a CPU spsolve en los 20 lagos y 9 familias de EDP.</figcaption>
</figure>

## Galería visual de Escala 2

La colección visual completa de Escala 2 (196 archivos PNG, MP4 y `.vtp` para ParaView en cinco lagos) está archivada en Zenodo ([DOI: 10.5281/zenodo.24913186](https://doi.org/10.5281/zenodo.24913186)) y se descarga con `python3 codes/download_data.py --with-showcase`.

<figure class="mgfd-figure" markdown="block">
<div class="mgfd-figure-grid-2" markdown="span">
![Solución de Poisson O4 en Zirahuén](../figures/preview_zirahuen_poisson_o4.png)
![Estado final de Wave O4 en Hurón](../figures/preview_huron_wave_o4.png)
</div>
<figcaption markdown="span">Fig 9. Campos O(h<sup>4</sup>) de Escala 2 tomados del archivo visual: Poisson estacionario en Zirahuén (izquierda) y estado final de la ecuación de onda en el Lago Hurón con tres islas interiores (derecha).</figcaption>
</figure>
