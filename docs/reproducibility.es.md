# Flujo reproducible

Cada tabla CSV, orden de convergencia y figura publicada en `mGFD-research` sale de scripts deterministas en Python ubicados en `codes/`. Puedes descargar las 100 nubes ya generadas desde Zenodo o reconstruirlas desde cero a partir de los 20 contornos de orilla incluidos en el repositorio.

## Ejecución paso a paso

```bash
# 0. Clonar e instalar mGFD v0.13.3 y las dependencias del benchmark
git clone https://github.com/gstinoco/mGFD-research.git
cd mGFD-research
pip install -r requirements.txt

# 1a. Descargar las 100 nubes pregeneradas desde Zenodo (verifica checksums)
python3 codes/download_data.py
# Agrega --with-showcase si también quieres los 196 archivos PNG/MP4/VTP de Escala 2:
# python3 codes/download_data.py --with-showcase

# 1b. O regenerar las 100 nubes localmente desde los 20 contornos CSV
python3 codes/generate_datasets.py --workers 6

# 2. Correr los 3 estudios focalizados (1,180 corridas: biarmónica, adaptatividad, AMG)
python3 codes/run_studies.py

# 3. Correr el benchmark de 20 lagos x 5 escalas x 9 EDP (4,590 corridas, reanudable)
NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 codes/run_benchmark.py --workers 6 --archive

# 4. Regenerar las figuras analíticas y comparar instantáneas archivadas
python3 codes/plot_results.py
python3 codes/compare_versions.py v0.13.2 v0.13.3 --scale 5 --plot
```

## Mapa de scripts y carpetas

| Ruta | Función |
| :--- | :--- |
| `codes/config.json` | Lista de lagos, escalas, configuraciones de solver y ajuste de hilos |
| `codes/download_data.py` | Descarga y verifica por checksum las nubes y archivos visuales desde Zenodo |
| `codes/generate_datasets.py` | Construye las 100 nubes naturales calibradas en área y `data/manifest.json` |
| `codes/problems.py` y `codes/metrics.py` | Soluciones analíticas, fuentes, condiciones de borde y cálculo de RMSE |
| `codes/run_benchmark.py` | Ejecutor paralelo CPU + CUDA de 4,590 corridas con reanudación y `--archive` |
| `codes/run_studies.py` | Ejecuta los estudios biarmónico, adaptativo de Dörfler y de escalamiento `NativeAMG` |
| `codes/versioning.py` | Archiva las tablas CSV junto con `metadata.json` en `results/history/<tag>/` |
| `codes/compare_versions.py` | Genera tablas comparativas en Markdown y gráficas de precisión o aceleración entre dos versiones |
| `codes/plot_results.py` | Genera las Figuras 1 a 6 dentro de `results/figures/` |
| `codes/package_zenodo.py` | Empaqueta las 100 nubes y la galería de Escala 2 en archivos `.tar.gz` con sumas SHA-256 para Zenodo |

## Estación de trabajo de referencia (`v0.13.3`)

Todos los tiempos y métricas de `v0.13.3` guardados en `results/history/v0.13.3/metadata.json` se corrieron en un AMD Ryzen 7 5700 (16 hilos lógicos, 30 GB de RAM) con una NVIDIA GeForce RTX 4060 (8 GB de VRAM), bajo Python `3.13.7`, `mGFD 0.13.3`, NumPy `2.3.3`, SciPy `1.16.1`, Numba `0.66.0` y CuPy `14.2.0` (tiempo total de pared de las 5,770 corridas: `2h 50m`).

!!! tip "Comparar una rama propia de desarrollo"
    Instala tu copia modificada de `mGFD` en modo editable (`pip install -e ../mGFD`), ejecuta `codes/run_benchmark.py --archive --archive-tag dev-test` y compárala contra cualquier versión oficial con `python3 codes/compare_versions.py v0.13.3 dev-test --scale 5 --plot`.
