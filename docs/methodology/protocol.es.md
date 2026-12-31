# Protocolo experimental y métricas

Cada figura, tabla y comparativa histórica de `mGFD-research` obedece un protocolo fijo codificado en `codes/config.json`, `codes/generate_datasets.py`, `codes/run_benchmark.py`, `codes/run_studies.py`, `codes/metrics.py` y `codes/versioning.py`. Esta página detalla la calibración de nubes, el conteo exacto de corridas, el control de hilos en CPU y GPU, las fórmulas de error y el archivado de metadatos detrás de las `5,770` simulaciones.

## 1. Generación de nubes calibradas por área (`100` nubes)

Los 20 lagos reales varían mucho en área y relación de aspecto. Aplicar un único espaciamiento fijo $h$ a todos los polígonos dejaría 5,000 nodos en una fosa tectónica angosta y 40,000 nodos en una cuenca circular amplia. Para mantener conteos de nodos comparables en cada escala, `codes/generate_datasets.py` calibra el espaciamiento objetivo con el área neta de cada cuenca.

Para cada contorno `data/<Lago>/*_contours.csv`, `compute_lake_area` resta todos los polígonos de islas al perímetro exterior para obtener el área neta $A_{\text{lake}}$. Con $A_{\text{ref}} = 0.30$ y cotas $[0.55, 1.35]$ en `codes/config.json`, el factor por lago es:

$$f_A = \min\!\left(1.35,\; \max\!\left(0.55,\; \sqrt{\frac{A_{\text{lake}}}{0.30}}\right)\right).$$

El espaciamiento objetivo en cada escala $s \in \{1, 2, 3, 4, 5\}$ queda en $h_{\text{target}}(s) = h_{\text{base}}(s) \cdot f_A$:

| Escala | Espaciamiento base $h_{\text{base}}$ | Rango de nodos en 20 lagos | Papel en la validación |
| :---: | :---: | :---: | :--- |
| `1` | `0.0240` | `418` a `845` | Malla gruesa inicial y punto de arranque de `h`-adaptatividad |
| `2` | `0.0150` | `813` a `1,770` | Nivel intermedio y colección visual (`PNG`/`MP4`/`.vtp`) |
| `3` | `0.0094` | `1,801` a `4,223` | Tramo central de las curvas de convergencia |
| `4` | `0.0058` | `4,340` a `10,958` | Referencia uniforme fina y entrada CUDA para los 20 lagos |
| `5` | `0.0028` | `17,287` a `46,229` (mediana `36,501`) | Precisión asintótica fina y escalamiento en GPU |

Cada nube se construye con `mGFD.cloud_generator.generate_cloud_natural` (muestreo Poisson-disk interior seguido de relajación de Lloyd, `inside_regions=False`). Los archivos SVG se omiten (`keep_svg=False`) para dejar solo `.csv` y `.png`. Al terminar cada nube, `compute_node_spacing` mide `h_min` y `empirical_h` y registra las 100 entradas en `data/manifest.json`.

## 2. Matriz principal del benchmark (`4,590` corridas)

`codes/run_benchmark.py` ejecuta cuatro configuraciones de resolvedor sobre los 20 lagos, 5 escalas y 9 familias de EDP (`codes/config.json`):

| ID de configuración | Orden espacial | Vecinos `nvec` | Resolvedor lineal | Dispositivos |
| :--- | :---: | :---: | :--- | :--- |
| `o2_spsolve` | `2` | `16` | LU disperso directo (`spsolve`) | `cpu` |
| `o2_amg` | `2` | `16` | Krylov precondicionado + `NativeAMG` | `cpu`, `cuda` |
| `o4_spsolve` | `4` | `25` | LU disperso directo (`spsolve`) | `cpu` |
| `o4_amg` | `4` | `25` | Krylov precondicionado + `NativeAMG` | `cpu`, `cuda` |

Todas las corridas principales comparten `cfl = 0.5`, `tol = 1e-9`, `implicit = True` y la configuración por defecto de `mGFD v0.13.3`: operadores SVD sin parámetros, eliminación de nodo fantasma en Neumann, `time_scheme="auto"` (Crank-Nicolson en `O2`, `BDF4` en `O4`) y `symmetric=False` con `wave_filter=True` (filtro resolvente $F_3$) en ondas hiperbólicas.

### Desglose exacto de corridas

La matriz principal suma `4,590` simulaciones (`510` corridas por cada familia de EDP):

1. Carril CPU (`3,600` corridas): $20 \text{ lagos} \times 5 \text{ escalas} \times 9 \text{ EDP} \times 4 \text{ configuraciones} = 3{,}600$.
2. Carril CUDA (`990` corridas): los cinco lagos representativos (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) ejecutan CUDA en las 5 escalas ($5 \times 5 = 25$ nubes), mientras que los otros 15 lagos corren CUDA en las Escalas 4 y 5 ($15 \times 2 = 30$ nubes, donde la aceleración de GPU supera la latencia de lanzamiento). Con 9 EDP y 2 configuraciones AMG (`o2_amg`, `o4_amg`), resultan $(25 + 30) \times 9 \times 2 = 990$ corridas en GPU.

### Ejecución paralela, control de hilos y puntos de control

Para medir tiempos limpios y evitar contención de memoria o hilos, `run_benchmark.py` separa las cargas de CPU y GPU:

- Los lotes de CPU `(problem, lake, "cpu")` se despachan en paralelo con un `ProcessPoolExecutor` en modo `spawn` (`--workers 6` en la máquina de referencia de 16 hilos). Las variables `NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` impiden la sobresuscripción de núcleos.
- Los lotes de CUDA `(problem, lake, "cuda")` se ejecutan en serie dentro del proceso principal mientras se recolectan los futuros terminados de CPU tras cada lote de GPU. Así se evitan colisiones de VRAM entre procesos en estaciones con una sola tarjeta.
- Al concluir cada corrida individual, el trabajador elimina `result`, `u_ex` y `solver`, libera el pool de CuPy (`free_all_blocks()`) en CUDA y ejecuta `gc.collect()`.
- Tras cada lote completo, las filas se escriben en `benchmark_results.csv.tmp` y sustituyen `benchmark_results.csv` de forma atómica con `os.replace`. Al relanzar con `--resume`, el script carga los registros previos y salta cualquier tupla `(problem, lake, scale, config_id, device)` que ya tenga `status == "ok"` en disco.
- En los cinco lagos representativos en Escala 2 (`showcase_plot_scale = "2"`), las corridas `o4_amg` en CPU guardan además imágenes PNG, videos MP4 y archivos ParaView `.vtp` en `results/showcase/`.

## 3. Estudios científicos focalizados (`1,180` corridas)

`codes/run_studies.py` ejecuta tres experimentos dirigidos sobre los cinco lagos representativos (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`) con un total de `1,180` corridas adicionales:

| Estudio | Archivo CSV | Desglose exacto | Total | Configuración principal |
| :--- | :--- | :--- | :---: | :--- |
| Biarmónica y BVP acoplado | `study_biharmonic.csv` | `5 lagos × 5 escalas × 4 modos` | `100` | Operadores directos `L14`, `L15` ($\sigma=3$), BVP acoplado `O2` (`nvec=16`) y `O4` (`nvec=25`) con `amg` |
| Adaptatividad sin malla | `study_adaptivity.csv` | `5 lagos × 2 órdenes × (4 uniformes + 4 adaptativos)` | `80` | Pico gaussiano `alpha=80`; `solve_adaptive(max_levels=0..3, tol=0.0, indicator="combined", dorfler_theta=0.45)` |
| Escalamiento `NativeAMG` | `study_amg_scaling.csv` | `5 lagos × 5 escalas × 5 EDP × 2 órdenes × 4 carriles` | `1,000` | CPU `spsolve`, CPU `Krylov+ILU`, CPU `amg`, CUDA `amg`; `cfl=0.5`, `tol=1e-9` |

En el estudio de escalamiento, `Krylov+ILU` usa `bicgstab` con `ilu` en `Perturbation` (no simétrico) y `cg` con `ilu` en `Poisson`, `Poisson_Neumann`, `Heat` y `Wave`. En Escala 5, el horizonte transitorio de `Heat` y `Wave` se acota a $t \in [0, 0.1]$ en los cuatro carriles para medir con exactitud el tiempo amortizado por paso sin repetir las integraciones largas de `benchmark_results.csv`.

Al sumar la matriz principal (`4,590`) y los tres estudios focalizados (`1,180`), el banco completo suma `5,770` corridas validadas.

## 4. Métricas de error y orden de convergencia (`codes/metrics.py`)

Todas las columnas numéricas de error en `benchmark_results.csv`, `study_biharmonic.csv`, `study_adaptivity.csv` y `study_amg_scaling.csv` provienen de un solo módulo (`codes/metrics.py`).

### Áreas poligonales locales

En nubes irregulares, la densidad nodal puede variar ligeramente junto a bahías o islas. Además de los promedios nodales directos, `compute_local_areas(p, vec)` calcula un área geométrica local $a_i$ alrededor de cada nodo $p_i$ con al menos tres vecinos válidos: ordena los vecinos en sentido antihorario mediante $\operatorname{atan2}(y_j - y_i, x_j - x_i)$ y calcula el área del polígono resultante con la fórmula del cordón (`mGFD.utils.poly_area`).

### Fórmulas para problemas estacionarios (`order = 0`)

Sea $e_i = u_{\text{ap},i} - u_{\text{ex},i}$ sobre los $m$ nodos (interiores y frontera):

$$\text{RMSE} = \sqrt{\frac{1}{m}\sum_{i=1}^m e_i^2}, \qquad \text{Area-RMSE}_{\text{norm}} = \sqrt{\frac{\sum_{i=1}^m a_i e_i^2}{\sum_{i=1}^m a_i}},$$

$$\text{Area-RMSE}_{\text{historical}} = \sqrt{\frac{1}{m}\sum_{i=1}^m a_i e_i^2},$$

$$L_\infty = \max_{1 \le i \le m} |e_i|, \qquad \text{Rel. } L_2 = \frac{\|\mathbf{u}_{\text{ap}} - \mathbf{u}_{\text{ex}}\|_2}{\|\mathbf{u}_{\text{ex}}\|_2}.$$

El RMSE nodal sin ponderar (`rmse`) es la métrica principal reportada en la Tabla 5 y en las gráficas de RMSE (las gráficas del operador biarmónico directo reportan error $L_2$ relativo). La versión actual de `codes/metrics.py` calcula `Area-RMSE_norm` con pesos heurísticos de anillos vecinos solapados $a_i$ (normalizados por $\sum_i a_i$ para conservar exactitud en errores constantes, sin suponer solape uniforme cerca de fronteras). Las columnas archivadas `area_rmse`, `median_area_rmse`, `finest_area_rmse` y `order_area_rmse` son registros históricos calculados con `Area-RMSE_historical` (`1 / m`), que introduce un factor $\sqrt{(\sum_i a_i)/m}$ y suma aproximadamente $+1$ a `order_area_rmse` en nubes planas cuasiuniformes.

En corridas estacionarias, `final_rmse` coincide con `rmse`.

### Fórmulas para problemas transitorios (`order = 1, 2`)

Sea $E_{i,n} = U_{\text{ap}}(p_i, t_n) - U_{\text{ex}}(p_i, t_n)$ sobre $m$ nodos y $N_t$ instantes uniformes $t_n \in [t_0, T]$:

- `rmse`: promedio temporal del RMSE espacial a lo largo de los $N_t$ cortes de tiempo:

$$\text{RMSE} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{1}{m}\sum_{i=1}^m E_{i,n}^2}.$$

- `area_rmse`: promedio temporal del RMSE espacial ponderado por área local (normalizado por $\sum_i a_i$ en el código actual `codes/metrics.py`; las columnas históricas de los CSV archivados conservan el factor $1 / m$):

$$\text{Area-RMSE}_{\text{norm}} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{\sum_{i=1}^m a_i E_{i,n}^2}{\sum_{i=1}^m a_i}}, \qquad \text{Area-RMSE}_{\text{historical}} = \frac{1}{N_t}\sum_{n=1}^{N_t} \sqrt{\frac{1}{m}\sum_{i=1}^m a_i E_{i,n}^2}.$$

- `final_rmse`: RMSE espacial evaluado exclusivamente en el instante final $t = T$.
- `max_abs_error`: norma infinito espacio-temporal global $\max_{i, n} |E_{i,n}|$.
- `rel_l2_error`: cociente de normas de Frobenius espacio-temporales $\|E\|_F / \|U_{\text{ex}}\|_F$.

### Orden de convergencia espacial observado $p$

Para cada trayectoria `(problem, lake, config_id, device)` con al menos dos escalas, `compute_convergence_order` filtra los pares positivos y finitos $(h_s, e_s)$ (con `empirical_h` desde `data/manifest.json`) y ajusta una recta por mínimos cuadrados en escala log-log:

$$\log(e_s) = p \log(h_s) + c.$$

La pendiente $p$ se calcula por separado para `rmse`, `area_rmse` y `max_abs_error`; los valores se escriben en `results/metrics/convergence_orders.csv`.

### Agregación entre los 20 lagos

`_compile_summaries` agrupa las corridas terminadas (`status == "ok"`) por `(problem, config_id, spatial_order, linear_solver, device, scale)` y calcula **medianas** de 20 lagos (`median_nodes`, `median_rmse`, `median_area_rmse`, `median_max_abs`, `median_time_s`) junto con el promedio de iteraciones de Krylov (`mean_iters`). Las figuras muestran medianas y rangos intercuartiles (`IQR`, percentiles 25 a 75) para que una sola cuenca extrema no distorsione el comportamiento global.

## 5. Archivo histórico y trazabilidad (`results/history/`)

Al pasar `--archive` a `run_benchmark.py` o `run_studies.py` (o al ejecutar `python3 codes/versioning.py`), los seis archivos CSV de métricas se copian en una carpeta inmutable `results/history/<tag>/` junto con un archivo `metadata.json`.

Cada `metadata.json` registra:

- La versión exacta de `mGFD` (`mgfd_version`), los hashes cortos de git de `mGFD` (`mgfd_commit`) y `mGFD-research` (`research_commit`), la marca temporal UTC (`recorded_at`) y las notas del lanzamiento (`notes`).
- El perfil de hardware detectado de forma automática mediante `/proc/cpuinfo` y `nvidia-smi` (`platform`, `cpu_model`, `cpu_count`, `gpu_model`).
- Las versiones instaladas de `python`, `mGFD`, `numpy`, `scipy`, `numba`, `pandas`, `matplotlib` y `cupy`.

`codes/compare_versions.py` lee dos etiquetas archivadas desde `results/history/`, empareja corridas por `(problem, lake, scale, config_id, device)`, marca divergencias (`rmse >= 1.0` o valores no finitos), calcula razones de RMSE mediano y aceleración, y genera tablas Markdown junto con gráficas de precisión o aceleración (`fig_compare_<ant>_vs_<nuevo>.png`).

Siguiente: ejecuta estos scripts en tu equipo desde [Flujo reproducible](../reproducibility.md) o explora la [Matriz de 9 EDP](../results/index.md).
