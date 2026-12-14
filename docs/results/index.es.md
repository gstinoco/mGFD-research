# Matriz de convergencia de 9 EDP (`v0.13.2`)

Cada versión de `mGFD` se evalúa sobre **20 lagos reales** en **5 escalas uniformes de refinamiento** (`418` a `46,229` nodos; mediana de Escala 5 igual a `36,501` nodos). En `v0.13.2`, las **4,590 corridas principales** (`3,600 CPU + 990 CUDA` en un AMD Ryzen 7 5700 con NVIDIA GeForce RTX 4060) terminaron sin errores de ejecución y con cero divergencias tanto en `spatial_order=2` como en `spatial_order=4`.

## Ideas principales en lenguaje claro

Tres cambios numéricos de `v0.13.2` explican el salto de precisión en las 20 geometrías:

1. Eliminación de nodo fantasma en fronteras de Neumann: los errores mixtos en costas curvas e islas bajaron a `5.80e-07` en `Poisson_Neumann`, `1.18e-07` en `Heat_Neumann` y `3.29e-07` en `Wave_Neumann` sin agrandar la matriz dispersa.
2. Integración parabólica `BDF4` automática: igualar el orden temporal con el espacial de cuarto orden llevó el RMSE mediano de `Heat` a `9.16e-11` y el de `Advection_Diffusion` a `1.75e-09`.
3. Filtro resolvente real de tercer orden (`F3`) para ondas: las ecuaciones hiperbólicas sin amortiguamiento convergen ahora en los 20 lagos irregulares en `O(h^2)` (`1.19e-06`) y `O(h^4)` (`8.58e-08`, hasta `7.34e-09` en `Baikal`).

## Precisión y tiempos en Escala 5 (medianas de 20 lagos)

Medianas sobre los 20 lagos en Escala 5 ($N_{\text{med}} = 36{,}501$ nodos), compiladas desde `results/metrics/benchmark_summary_by_problem.csv` y `convergence_orders.csv`:

| Familia de EDP | Corridas | RMSE `O(h^2)` | RMSE `O(h^4)` | Mejora `O4` vs `O2` | Orden $p$ (`O4`) | CPU `spsolve` (`O4`) | CPU `AMG` (`O4`) | CUDA `AMG` (`O4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | 510 | `1.312e-06` | `6.435e-11` | `17.7kx` | `3.96` | `2.844 s` | `1.480 s` (`1.92x`) | `1.103 s` (`2.58x`) |
| `Poisson_Neumann` (Mixta) | 510 | `9.338e-06` | `5.795e-07` | `8.3x` | `4.75` | `3.032 s` | `2.033 s` (`1.49x`) | `2.542 s` (`1.19x`) |
| `Perturbation` ($D=10^{-5}$) | 510 | `2.242e-06` | `7.822e-07` | `3.2x` | `1.11` | `11.79 s` | `17.29 s` | `13.16 s` |
| `Heat` (Dirichlet) | 510 | `2.048e-07` | `9.157e-11` | `2,227x` | `3.37` | `30.06 s` | `90.99 s` | `23.09 s` (`1.30x`) |
| `Heat_Neumann` (Mixta) | 510 | `2.456e-06` | `1.181e-07` | `5.8x` | `4.43` | `18.26 s` | `60.64 s` | `17.22 s` (`1.06x`) |
| `Advection_Diffusion` | 510 | `8.516e-07` | `1.746e-09` | `432x` | `3.66` | `78.75 s` | `172.15 s` | `37.32 s` (`2.11x`) |
| `Advection_Reaction_Diffusion` | 510 | `5.168e-07` | `4.295e-10` | `856x` | `3.69` | `132.53 s` | `315.64 s` | `49.07 s` (`2.70x`) |
| `Wave` (Dirichlet) | 510 | `1.190e-06` | `8.578e-08` | `16.7x` | `3.16` | `322.16 s` | `341.34 s` | `54.11 s` (`5.95x`) |
| `Wave_Neumann` (Mixta) | 510 | `4.941e-06` | `3.288e-07` | `6.5x` | `4.03` | `132.12 s` | `150.23 s` | `31.12 s` (`4.25x`) |

<figure class="mgfd-figure" markdown="block">
![Convergencia espacial en 20 lagos y 5 escalas](../figures/fig1_convergence_o2_vs_o4.png)
<figcaption markdown="span">Fig 1. Convergencia espacial en escala log-log para las 9 familias de EDP y las Escalas 1 a 5 (mediana y rango intercuartil de 20 lagos) en O(h<sup>2</sup>) y O(h<sup>4</sup>).</figcaption>
</figure>

## Ganancia de precisión por lago (`O(h^4)` frente a `O(h^2)`)

En Escala 5, `spatial_order=4` supera a `spatial_order=2` en todos los problemas elípticos, parabólicos e hiperbólicos con frontera Dirichlet en los 20 lagos: hasta `115kx` en `Ladoga` (`Poisson`), `3,474x` en `Malawi` (`Heat`), `2,945x` en `Cuitzeo` (`Advection_Reaction_Diffusion`), `1,064x` en `Baikal` (`Advection_Diffusion`) y `29x` en `Wave` y `Wave_Neumann`. En cuencas suaves (`Alchichica`, `Ladoga`, `Santa Maria del Oro` y `Zirahuen`), el nodo fantasma de cuarto orden también logra ganancias de `652x` a `1,329x` sobre segundo orden.

<figure class="mgfd-figure" markdown="block">
![Mapa de calor de mejora O4 frente a O2 en Escala 5](../figures/fig2_accuracy_gain_heatmap.png)
<figcaption markdown="span">Fig 2. Factor de mejora en Escala 5 (RMSE de O(h<sup>2</sup>) dividido entre RMSE de O(h<sup>4</sup>)) en los 20 lagos y las 9 familias de EDP.</figcaption>
</figure>

??? note "Detalle técnico: estabilidad espectral del filtro F3 y piso iterativo en CUDA"
    En nubes $k$-NN desestructuradas, las estrellas direccionales producen una matriz laplaciana ligeramente asimétrica ($K \ne K^T$). Aunque todos los valores propios cumplan $\max \operatorname{Re}(\lambda) < 0$, los modos de alta frecuencia aparecen en pares complejos $\lambda = -\mu \pm i \omega$ cuya tasa semidiscreta de crecimiento en la ecuación de onda es $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$.

    En `v0.13.2`, las ondas implícitas usan por defecto `symmetric=False`, Newmark trapezoidal ($\beta = 0.25$) y el filtro resolvente real de tercer orden $F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v}$ con $R = (I - \tau_f K)^{-1}$ y $\tau_f = h_{\text{avg}}^2 / c^2$. Su respuesta modal es $F_3(\lambda) = 1 - O((k h_{\text{avg}})^6)$ por paso, así que el error global acumulado en ondas físicas se queda en $O(h^5)$ y los modos de malla decaen a ritmo $O(c/h)$. Ninguno de los 1,020 ensayos principales de `Wave` y `Wave_Neumann` diverge: el peor lago en `Wave O4` Escala 5 marca `5.58e-07` (`Alchichica`), el mejor baja a `7.34e-09` (`Baikal`) y `Wave_Neumann O4` alcanza `1.14e-08` en `Malawi`.

    En `CUDA NativeAMG`, $I - \tau_f K$ tiene número de condición constante $O(1)$ y se resuelve con BiCGSTAB + Jacobi sin armar una segunda jerarquía AMG. Eso entrega aceleraciones de **5.95x** en `Wave O4` (`54.11 s` contra `322.16 s`) y **4.25x** en `Wave_Neumann O4` (`31.12 s` contra `132.12 s`). Con la tolerancia `tol=1e-9` del benchmark tras miles de pasos en Escala 5, el residuo iterativo fija el piso de CUDA `O4` en `1.51e-06` (`Wave`) y `1.66e-06` (`Wave_Neumann`), que vuelve a `1e-8` al afinar `tol`.

Siguiente: revisa la evolución entre versiones en [Historial (`v0.13.1` vs `v0.13.2`)](version-history.md), o consulta las ecuaciones exactas y el diseño experimental en [Problemas de prueba (9 EDP)](../methodology/problems.md) y [Protocolo experimental y métricas](../methodology/protocol.md).
