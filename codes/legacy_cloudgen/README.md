# Legacy CloudGenerator baseline

This directory archives the previous `mGFD` point-cloud generator used as the
timing baseline in the 12-case `CloudGenerator` speedup comparison. It already
combines `scipy.stats.qmc.PoissonDisk` bounding-box candidate sampling with
Voronoi-based Lloyd relaxation and Numba ray-casting routines; the active
generator replaces bounding-box QMC rejection with domain-scoped Bridson
Poisson-disk sampling and compiled classification helpers.

All intra-package imports use relative paths so `legacy_cloudgen` loads in
isolation alongside the active `mGFD.cloud_generator` package during paired
benchmarking in `codes/bench_cloudgen.py`.
