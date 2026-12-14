# Historial de versiones (`v0.13.1` vs `v0.13.2`)

A partir de `v0.13.1`, cada campaña archiva sus seis tablas CSV completas junto con un manifiesto `metadata.json` (commits de Git, CPU/GPU y versiones de Python, NumPy, SciPy y CuPy) dentro de `results/history/<tag>/`. Así cualquier regresión queda visible de inmediato y dos versiones pueden contrastarse en segundos con `codes/compare_versions.py`.

## Comparativa de precisión en Escala 5 (medianas de 20 lagos, CPU)

Al ejecutar `python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot` se comparan las 9 familias de EDP lado a lado en segundo y cuarto orden:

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
<figcaption markdown="span">Fig 3. Factor de mejora en el RMSE mediano de Escala 5 entre mGFD v0.13.1 y v0.13.2 en los 20 lagos y las 9 familias de EDP. La barra rayada indica la estabilización de Wave en cuarto orden.</figcaption>
</figure>

## Qué cambió entre `v0.13.1` y `v0.13.2`

Cada ganancia de la tabla corresponde a un cambio puntual en el núcleo numérico:

- La cancelación de error cúbico en estrellas interiores no simétricas de `O(h^2)` elevó las pendientes de convergencia Dirichlet de `~1.05` a `2.13`–`2.26`; el error bajó `84.9x` en `Poisson O2`, `42.2x` en `Heat O2` y `44.0x` en `Advection_Reaction_Diffusion O2`.
- La eliminación de nodo fantasma para Neumann (`apply_ghost_neumann`), junto con las normales cuadráticas y bisectrices en esquinas, bajó el error en `Poisson_Neumann` en `2,408x` (`O2`) y `34,797x` (`O4`), y en `Heat_Neumann` en `233x` (`O2`) y `3,955x` (`O4`).
- `BDF4` automático (`time_scheme="auto"`) quitó el límite temporal de segundo orden de Crank-Nicolson en `O(h^4)`, lo que mejoró `Heat O4` por `1,172x` y `Advection_Diffusion O4` por `85.6x`.
- El filtro resolvente real de tercer orden $F_3$ (`wave_filter=True`, `symmetric=False`, $\beta = 0.25$) estabilizó `Wave O4` desde `3.97e+15` hasta `8.58e-08` (orden `3.16`), mejoró `Wave O2` en `1,227x` al prescindir del recorte difusivo de la simetrización y redujo `Wave_Neumann O4` en `796,971x` hasta `3.29e-07` (orden `4.03`).

## Comparar versiones futuras en tu equipo

Cualquier instantánea guardada en `results/history/<tag>/` (o el directorio activo `latest` en `results/metrics/`) se compara desde la terminal con un comando:

```bash
python3 codes/compare_versions.py v0.13.1 v0.13.2 --scale 5 --plot
```

Siguiente: consulta los estudios biarmónico, adaptativo y de escalamiento en [Estudios focalizados](studies.md).
