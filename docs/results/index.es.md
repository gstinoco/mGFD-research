# Matriz de convergencia de 9 EDP (`v0.13.3`)

Cada versión de `mGFD` se evalúa sobre **20 lagos reales** en **5 escalas uniformes de refinamiento** (`418` a `46,229` nodos; mediana de Escala 5 igual a `36,501` nodos). En `v0.13.3`, las **4,590 corridas principales** (`3,600 CPU + 990 CUDA` en un AMD Ryzen 7 5700 con NVIDIA GeForce RTX 4060) terminaron sin errores de ejecución y con cero divergencias tanto en `spatial_order=2` como en `spatial_order=4`. El tiempo acumulado de cómputo bajó de `80,577.1 s` en `v0.13.2` a `38,400.4 s` (**2.10x más rápido en total** y **3.12x en CUDA**) con la misma precisión numérica (razón mediana de RMSE igual a `1.000000`).

## Ideas principales en lenguaje claro

Cuatro mecanismos explican la precisión y velocidad medidas en las 20 geometrías:

1. Eliminación de nodo fantasma en fronteras de Neumann: los errores mixtos en costas curvas e islas bajan a `5.80e-07` en `Poisson_Neumann`, `1.18e-07` en `Heat_Neumann` y `3.29e-07` en `Wave_Neumann` sin agrandar la matriz dispersa.
2. Integración parabólica `BDF4` automática: igualar el orden temporal con el espacial de cuarto orden lleva el RMSE mediano de `Heat` a `9.16e-11` y el de `Advection_Diffusion` a `1.75e-09`.
3. Filtro resolvente real de tercer orden (`F3`) para ondas: las ecuaciones hiperbólicas sin amortiguamiento convergen en los 20 lagos irregulares en `O(h^2)` (`1.19e-06`) y `O(h^4)` (`8.58e-08`, hasta `7.34e-09` en `Baikal`).
4. Espacios de trabajo Krylov preasignados, kernels AMG en Numba sin contención de OpenBLAS y gráficas CUDA nativas para ciclos V y filtro de onda (`v0.13.3`): `CUDA NativeAMG` supera a `CPU spsolve` en las 9 familias de EDP en ambos órdenes (hasta `12.21x` en `Wave O4`).

## Precisión y tiempos en Escala 5 (medianas de 20 lagos)

Medianas sobre los 20 lagos en Escala 5 ($N_{\text{med}} = 36{,}501$ nodos), compiladas desde `results/metrics/benchmark_summary_by_problem.csv` y `convergence_orders.csv`:

| Familia de EDP | Corridas | RMSE `O(h^2)` | RMSE `O(h^4)` | Mejora `O4` vs `O2` | Orden $p$ (`O4`) | CPU `spsolve` (`O4`) | CPU `AMG` (`O4`) | CUDA `AMG` (`O4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Poisson` (Dirichlet) | 510 | `1.312e-06` | `6.435e-11` | `17.7kx` | `3.96` | `2.485 s` | `1.372 s` (`1.81x`) | `0.951 s` (`2.61x`) |
| `Poisson_Neumann` (Mixta) | 510 | `9.338e-06` | `5.795e-07` | `8.3x` | `4.75` | `2.492 s` | `1.505 s` (`1.66x`) | `1.017 s` (`2.45x`) |
| `Perturbation` ($D=10^{-5}$) | 510 | `2.242e-06` | `7.822e-07` | `3.2x` | `1.11` | `11.74 s` | `14.66 s` | `5.00 s` (`2.35x`) |
| `Heat` (Dirichlet) | 510 | `2.048e-07` | `9.157e-11` | `2,227x` | `3.37` | `20.00 s` | `39.15 s` | `6.72 s` (`2.98x`) |
| `Heat_Neumann` (Mixta) | 510 | `2.456e-06` | `1.181e-07` | `5.8x` | `4.43` | `11.90 s` | `28.87 s` | `5.05 s` (`2.36x`) |
| `Advection_Diffusion` | 510 | `8.516e-07` | `1.746e-09` | `432x` | `3.66` | `47.17 s` | `82.32 s` | `11.38 s` (`4.14x`) |
| `Advection_Reaction_Diffusion` | 510 | `5.168e-07` | `4.295e-10` | `856x` | `3.69` | `90.04 s` | `137.75 s` | `17.64 s` (`5.10x`) |
| `Wave` (Dirichlet) | 510 | `1.190e-06` | `8.578e-08` | `16.7x` | `3.16` | `198.65 s` | `96.54 s` (`2.06x`) | `16.27 s` (`12.21x`) |
| `Wave_Neumann` (Mixta) | 510 | `4.941e-06` | `3.288e-07` | `6.5x` | `4.03` | `90.39 s` | `50.59 s` (`1.79x`) | `9.13 s` (`9.90x`) |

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
    En nubes $k$-NN desestructuradas, las estrellas direccionales producen una matriz laplaciana ligeramente asimétrica ($K \ne K^T$). Aunque todos los valores propios cumplen $\max \operatorname{Re}(\lambda) < 0$, los modos de alta frecuencia aparecen en pares complejos $\lambda = -\mu \pm i \omega$. Su tasa semidiscreta de crecimiento es $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$.

    Desde `v0.13.2`, las ondas implícitas usan por defecto `symmetric=False`, Newmark trapezoidal ($\beta = 0.25$) y el filtro resolvente real de tercer orden $F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v}$ con $R = (I - \tau_f K)^{-1}$ y $\tau_f = h_{\text{avg}}^2 / c^2$. Su respuesta modal es $F_3(\lambda) = 1 - O((k h_{\text{avg}})^6)$ por paso, así que el error global acumulado en ondas físicas se queda en $O(h^5)$ y los modos de malla decaen a ritmo $O(c/h)$. Ninguno de los 1,020 ensayos principales de `Wave` y `Wave_Neumann` diverge. En Escala 5, `Wave O4` va de `7.34e-09` (`Baikal`) a `5.58e-07` (`Alchichica`), y `Wave_Neumann O4` baja hasta `1.14e-08` en `Malawi`.

    En `CUDA NativeAMG`, $I - \tau_f K$ tiene número de condición $O(1)$ y se resuelve mediante un kernel capturado en CUDA Graph de 4 iteraciones de BiCGSTAB + Jacobi sin armar una segunda jerarquía AMG. Eso entrega aceleraciones de **12.21x** en `Wave O4` (`16.27 s` contra `198.65 s`) y **9.90x** en `Wave_Neumann O4` (`9.13 s` contra `90.39 s`). Con la tolerancia `tol=1e-9` del benchmark tras miles de pasos en Escala 5, el residuo iterativo fija el piso de CUDA `O4` en `1.51e-06` (`Wave`) y `1.67e-06` (`Wave_Neumann`), que vuelve a `1e-8` al afinar `tol`.

Siguiente: revisa las aceleraciones de `v0.13.2` frente a `v0.13.3` y el salto de precisión desde `v0.13.1` en [Historial (`v0.13.1` a `v0.13.3`)](version-history.md), o consulta las ecuaciones exactas y el diseño experimental en [Problemas de prueba (9 EDP)](../methodology/problems.md) y [Protocolo experimental y métricas](../methodology/protocol.md).
