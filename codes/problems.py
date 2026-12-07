"""
problems - Declarative Catalog of Canonical PDE Benchmark Problems for mGFD Research

Overview:
    Centralizes all 9 official 2D PDE benchmark problems (elliptic, singular perturbation,
    parabolic, advection-diffusion-reaction, hyperbolic, with Dirichlet and mixed
    Dirichlet-Neumann boundary conditions) into a clean declarative factory consumed by
    run_benchmark.py, run_studies.py, and plot_results.py.

Public API:
    ProblemInstance     Dataclass holding configured Domain, PDE, exact evaluator, and metadata.
    PROBLEM_NAMES       Canonical ordered tuple of benchmark problem names.
    build_problem       Construct a ready-to-solve ProblemInstance for any point cloud.

Credits:
    All the codes presented below were developed by:
        Dr. Gerardo Tinoco-Guerrero
        Dr. Francisco Javier Domínguez-Mota
        Dr. José Alberto Guzmán-Torres
        Universidad Michoacana de San Nicolás de Hidalgo
        gerardo.tinoco@umich.mx

    With the funding of:
        Secretary of Science, Humanities, Technology and Innovation, SECIHTI. México.
        Coordination of Scientific Research, CIC-UMSNH. México.
        Aula CIMNE-Morelia. México.
        SIIIA-MATH: Soluciones de Ingeniería. México.

    Based on the theoretical concepts presented in:
        "mGFD: A meshless generalized finite difference method",
        Gerardo Tinoco-Guerrero, Francisco Javier Domínguez-Mota, José Alberto Guzmán-Torres,
        Gabriela Pedraza-Jiménez, José Gerardo Tinoco-Ruiz,
        Computers & Mathematics with Applications, Volume 195 (2025) 396-418.
        https://doi.org/10.1016/j.camwa.2025.07.034

Date:
    December, 2026.
Last Modification:
    December, 2026.
"""

## Library importation.
from dataclasses import dataclass                                                                                                       # Problem container dataclass.
from typing import Any, Callable, List, Optional, Tuple                                                                                 # Type hinting.
import numpy as np                                                                                                                      # Analytical field evaluation.

from mGFD import Cloud, Dirichlet, Domain, Neumann, PDE                                                                                 # Core mGFD OOP abstractions.

PROBLEM_NAMES: Tuple[str, ...] = (                                                                                                      # Official 9 PDE families.
    "Poisson",                                                                                                                          # Stationary Dirichlet elliptic.
    "Poisson_Neumann",                                                                                                                  # Stationary mixed Neumann.
    "Perturbation",                                                                                                                     # Singular perturbation (D=1e-5).
    "Heat",                                                                                                                             # Transient parabolic Dirichlet.
    "Heat_Neumann",                                                                                                                     # Transient parabolic mixed.
    "Advection_Diffusion",                                                                                                              # Transient Gaussian advection.
    "Advection_Reaction_Diffusion",                                                                                                     # Transient ADR with source.
    "Wave",                                                                                                                             # Transient hyperbolic Dirichlet.
    "Wave_Neumann",                                                                                                                     # Transient hyperbolic mixed.
)                                                                                                                                       # End problem tuple.

@dataclass                                                                                                                              # Problem instance container.
class ProblemInstance:                                                                                                                  # Ready-to-solve benchmark case.
    """Encapsulates a configured Domain, PDE, exact solution evaluator, and solver hints."""
    name: str                                                                                                                           # Canonical PDE identifier.
    order: int                                                                                                                          # Temporal order (0, 1, or 2).
    domain: Domain                                                                                                                      # Configured Domain with BCs.
    pde: PDE                                                                                                                            # Configured PDE physics object.
    upwind: bool                                                                                                                        # Recommended upwind flag.
    t_span: Optional[Tuple[float, float]]                                                                                               # Physical time span (None if stat).
    exact_fn: Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]                                                                  # Exact reference evaluator.

def _mixed_south_north_masks(p: np.ndarray) -> Tuple[Callable, Callable]:                                                               # 50/50 south-Neumann north-Dirichlet.
    """Partition boundary nodes at median Y into southern Neumann and northern Dirichlet."""
    b_mask = p[:, 2] != 0                                                                                                               # All boundary nodes.
    y_med  = float(np.median(p[b_mask, 1]))                                                                                             # Median boundary Y coordinate.
    return (lambda x, y: y < y_med), (lambda x, y: y >= y_med)                                                                          # Return (is_neumann, is_dirichlet).

def build_problem(name: str, cloud: Cloud) -> ProblemInstance:                                                                          # Declarative PDE problem factory.
    """
    build_problem
    Construct a canonical benchmark ProblemInstance bound to the given Cloud geometry.
    """
    p = cloud.p                                                                                                                         # Raw (m, 3) coordinate array.

    if name == "Poisson":                                                                                                               # 1. Stationary Poisson Dirichlet.
        phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)                                                                                    # Exact solution u(x, y).
        src = lambda x, y: 10.0 * np.exp(2.0 * x + y)                                                                                   # Exact Laplacian source.
        dom = cloud.set_boundary(Dirichlet(phi))                                                                                        # Pure Dirichlet domain.
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src, order=0)                                                         # Elliptic PDE.
        return ProblemInstance(name, 0, dom, pde, False, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1]))                               # Return Poisson instance.

    if name == "Poisson_Neumann":                                                                                                       # 2. Stationary Poisson Mixed.
        cloud.estimate_normals()                                                                                                        # Pre-estimate outward normals.
        phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)                                                                                    # Exact solution u(x, y).
        src = lambda x, y: 10.0 * np.exp(2.0 * x + y)                                                                                   # Exact Laplacian source.

        def flux_p(x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray) -> np.ndarray:                                         # Exact normal flux du/dn.
            return (4.0 * nx + 2.0 * ny) * np.exp(2.0 * x + y)                                                                          # Outward normal derivative.

        is_neu, is_dir = _mixed_south_north_masks(p)                                                                                    # South/north boundary split.
        dom = cloud.set_boundary([Neumann(flux_p, where=is_neu), Dirichlet(phi, where=is_dir)])                                         # Mixed Dirichlet-Neumann domain.
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src, order=0)                                                         # Elliptic PDE.
        return ProblemInstance(name, 0, dom, pde, False, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1]))                               # Return mixed Poisson instance.

    if name == "Perturbation":                                                                                                          # 3. Stationary Singular Perturbation.
        vx, vy, D = 1.0, 0.0, 1e-5                                                                                                      # Advection-dominated regime.
        phi = lambda x, y: (x**2 - np.exp(-(1.0 - x) / D)) * y * (1.0 - y)                                                              # Boundary-layer exact solution.

        def src_pert(x: np.ndarray, y: np.ndarray) -> np.ndarray:                                                                       # Exact forcing term.
            exp_t = np.exp((x - 1.0) / D)                                                                                               # Exponential boundary layer.
            t1    = -D * (2.0 * exp_t - 2.0 * x**2 + y * (exp_t / (D**2) - 2.0) * (y - 1.0))                                            # Diffusive contribution.
            t2    = -y * (2.0 * x - exp_t / D) * (y - 1.0)                                                                              # Advective contribution.
            return t1 + t2                                                                                                              # Combined forcing.

        dom = cloud.set_boundary(Dirichlet(phi))                                                                                        # Pure Dirichlet domain.
        pde = PDE(operator=[vx, vy, -D, 0.0, -D, 0.0], source=src_pert, order=0)                                                        # Singular perturbation PDE.
        return ProblemInstance(name, 0, dom, pde, True, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1]))                                # Return perturbation instance.

    if name == "Heat":                                                                                                                  # 4. Transient Heat Dirichlet.
        v   = 0.2                                                                                                                       # Thermal diffusivity.
        bc  = lambda x, y, t=0.0, coef=None: np.exp(-2.0 * np.pi**2 * v * t) * np.sin(np.pi * x) * np.sin(np.pi * y)                    # Exact decaying sine mode.
        ic  = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)                                                                        # Initial condition at t=0.
        dom = cloud.set_boundary(Dirichlet(bc))                                                                                         # Dirichlet heat domain.
        pde = PDE(operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v])                                            # Parabolic PDE.

        def exact_h(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                        # Space-time exact matrix.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            return np.outer(np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.exp(-2.0 * v * np.pi**2 * T_arr))                 # Outer product exact matrix.

        return ProblemInstance(name, 1, dom, pde, False, (0.0, 1.0), exact_h)                                                           # Return Heat instance.

    if name == "Heat_Neumann":                                                                                                          # 5. Transient Heat Mixed.
        cloud.estimate_normals()                                                                                                        # Pre-estimate outward normals.
        v   = 0.2                                                                                                                       # Thermal diffusivity.
        phi = lambda x, y, t=0.0, coef=None: np.exp(-2.0 * np.pi**2 * v * t) * np.sin(np.pi * x) * np.sin(np.pi * y)                    # Exact temperature field.
        ic  = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)                                                                        # Initial condition at t=0.

        def flux_h(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None,                                                      # Exact normal heat flux.
                   nx: Optional[np.ndarray] = None, ny: Optional[np.ndarray] = None) -> np.ndarray:                                     # Outward unit normal args.
            decay = np.exp(-2.0 * np.pi**2 * v * t)                                                                                     # Exponential decay.
            u_x   = np.pi * decay * np.cos(np.pi * x) * np.sin(np.pi * y)                                                               # Partial du/dx.
            u_y   = np.pi * decay * np.sin(np.pi * x) * np.cos(np.pi * y)                                                               # Partial du/dy.
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)                                        # Normal flux dot product.

        is_neu, is_dir = _mixed_south_north_masks(p)                                                                                    # South/north boundary split.
        dom = cloud.set_boundary([Neumann(flux_h, where=is_neu), Dirichlet(phi, where=is_dir)])                                         # Mixed parabolic domain.
        pde = PDE(operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v])                                            # Parabolic PDE.

        def exact_hn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                       # Space-time exact matrix.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            return np.outer(np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.exp(-2.0 * v * np.pi**2 * T_arr))                 # Outer product exact matrix.

        return ProblemInstance(name, 1, dom, pde, False, (0.0, 0.5), exact_hn)                                                          # Return mixed Heat instance.

    if name == "Advection_Diffusion":                                                                                                   # 6. Transient Advection-Diffusion.
        v, a, b  = 0.1, 0.3, 0.2                                                                                                        # Diffusivity & velocity vector.
        interior = p[p[:, 2] == 0]                                                                                                      # Interior nodes.
        if len(interior) > 0:                                                                                                           # Center Gaussian at interior node.
            xm, ym = float(np.mean(p[:, 0])), float(np.mean(p[:, 1]))                                                                   # Cloud centroid.
            idx    = int(np.argmin((interior[:, 0] - xm)**2 + (interior[:, 1] - ym)**2))                                                # Nearest interior node to centroid.
            xc, yc = float(interior[idx, 0]), float(interior[idx, 1])                                                                   # Dynamic pulse origin.
        else:                                                                                                                           # Fallback if no interior nodes.
            xc, yc = float(np.mean(p[:, 0])), float(np.mean(p[:, 1]))                                                                   # Centroid fallback.

        def u_ad(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:                                         # Exact traveling Gaussian pulse.
            denom = v * (4.0 * t + 1.0)                                                                                                 # Spreading variance denominator.
            dist2 = (x - a * t - xc)**2 + (y - b * t - yc)**2                                                                           # Advected squared distance.
            return (1.0 / (4.0 * t + 1.0)) * np.exp(-dist2 / denom)                                                                     # Exact Gaussian amplitude.

        ic  = lambda x, y: u_ad(x, y, 0.0)                                                                                              # Initial pulse at t=0.
        dom = cloud.set_boundary(Dirichlet(u_ad))                                                                                       # Dirichlet domain.
        pde = PDE(operator=[-a, -b, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v, a, b])                                        # Advection-Diffusion PDE.

        def exact_ad(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                       # Vectorized space-time pulse.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            X, Y, T = pts[:, 0, None], pts[:, 1, None], T_arr[None, :]                                                                  # Broadcast space-time arrays.
            return (1.0 / (4.0 * T + 1.0)) * np.exp(-((X - a * T - xc)**2 + (Y - b * T - yc)**2) / (v * (4.0 * T + 1.0)))               # Exact space-time matrix.

        return ProblemInstance(name, 1, dom, pde, True, (0.0, 1.0), exact_ad)                                                           # Return AdvDif instance.

    if name == "Advection_Reaction_Diffusion":                                                                                          # 7. Transient ADR with source.
        a, b, nu, f_react, lam = 0.1, 0.1, 0.2, 0.5, 0.5                                                                                # ADR physical constants.

        def u_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:                                        # Manufactured cosine solution.
            return np.cos(np.pi * x) * np.cos(np.pi * y) * np.exp(-lam * t)                                                             # Exact state field.

        def src_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:                                      # Balanced forcing source.
            decay = np.exp(-lam * t)                                                                                                    # Temporal decay.
            u_val = np.cos(np.pi * x) * np.cos(np.pi * y) * decay                                                                       # Analytical state.
            adv   = np.pi * decay * (a * np.sin(np.pi * x) * np.cos(np.pi * y) + b * np.cos(np.pi * x) * np.sin(np.pi * y))             # Advective contribution.
            return (2.0 * nu * np.pi**2 - lam - f_react) * u_val - adv                                                                  # Source balancing PDE.

        ic  = lambda x, y, t=0.0, coef=None: u_adr(x, y, 0.0)                                                                           # Initial state at t=0.
        dom = cloud.set_boundary(Dirichlet(u_adr))                                                                                      # Dirichlet domain.
        pde = PDE(operator=[-a, -b, 2.0 * nu, 0.0, 2.0 * nu, f_react], ic=ic, source=src_adr, order=1, coef=[nu, a, b])                 # ADR PDE.

        def exact_adr(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                      # Space-time exact matrix.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            return np.outer(np.cos(np.pi * pts[:, 0]) * np.cos(np.pi * pts[:, 1]), np.exp(-lam * T_arr))                                # Outer product exact matrix.

        return ProblemInstance(name, 1, dom, pde, True, (0.0, 2.0), exact_adr)                                                          # Return ADR instance.

    if name == "Wave":                                                                                                                  # 8. Transient Wave Dirichlet.
        c     = float(np.sqrt(0.5))                                                                                                     # Wave propagation speed.
        omega = np.pi * c * np.sqrt(2.0)                                                                                                # Natural angular frequency.
        bc    = lambda x, y, t=0.0, coef=None: np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)                                # Exact standing wave.
        g_fn  = lambda x, y, t=0.0, coef=None: -omega * np.sin(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)                       # Exact velocity field.
        ic    = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)                                                                      # Initial displacement.
        dom   = cloud.set_boundary(Dirichlet(bc))                                                                                       # Dirichlet wave domain.
        pde   = PDE(operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], ic=ic, g=g_fn, order=2, coef=[c])                            # Hyperbolic Wave PDE.

        def exact_w(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                        # Space-time exact matrix.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            return np.outer(np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr))                               # Outer product exact matrix.

        return ProblemInstance(name, 2, dom, pde, False, (0.0, 1.0), exact_w)                                                           # Return Wave instance.

    if name == "Wave_Neumann":                                                                                                          # 9. Transient Wave Mixed.
        cloud.estimate_normals()                                                                                                        # Pre-estimate outward normals.
        c     = 1.0                                                                                                                     # Wave propagation speed.
        omega = c * np.pi * np.sqrt(2.0)                                                                                                # Natural angular frequency.
        phi   = lambda x, y, t=0.0, coef=None: np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)                                # Exact standing wave.
        ic    = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)                                                                      # Initial displacement.

        def flux_w(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None,                                                      # Exact normal wave flux.
                   nx: Optional[np.ndarray] = None, ny: Optional[np.ndarray] = None) -> np.ndarray:                                     # Outward unit normals.
            osc = np.cos(omega * t)                                                                                                     # Temporal cosine factor.
            u_x = np.pi * osc * np.cos(np.pi * x) * np.sin(np.pi * y)                                                                   # Partial du/dx.
            u_y = np.pi * osc * np.sin(np.pi * x) * np.cos(np.pi * y)                                                                   # Partial du/dy.
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)                                        # Normal flux dot product.

        is_neu, is_dir = _mixed_south_north_masks(p)                                                                                    # South/north boundary split.
        dom = cloud.set_boundary([Neumann(flux_w, where=is_neu), Dirichlet(phi, where=is_dir)])                                         # Mixed hyperbolic domain.
        pde = PDE(operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], ic=ic, g=0.0, order=2, coef=[c])                               # Hyperbolic Wave PDE.

        def exact_wn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:                                                       # Space-time exact matrix.
            assert T_arr is not None                                                                                                    # Require discrete time vector.
            return np.outer(np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr))                               # Outer product exact matrix.

        return ProblemInstance(name, 2, dom, pde, False, (0.0, 0.3), exact_wn)                                                          # Return mixed Wave instance.

    raise ValueError(f"Unknown benchmark problem '{name}'. Valid problems: {PROBLEM_NAMES}.")                                           # Reject unknown PDE name.
