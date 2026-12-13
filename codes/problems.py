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

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import numpy as np

from mGFD import PDE, Cloud, Dirichlet, Domain, Neumann

PROBLEM_NAMES: Tuple[str, ...] = (
    "Poisson",
    "Poisson_Neumann",
    "Perturbation",
    "Heat",
    "Heat_Neumann",
    "Advection_Diffusion",
    "Advection_Reaction_Diffusion",
    "Wave",
    "Wave_Neumann",
)


@dataclass
class ProblemInstance:
    """Encapsulates a configured Domain, PDE, exact solution evaluator, and solver hints."""

    name: str
    order: int
    domain: Domain
    pde: PDE
    upwind: bool
    t_span: Optional[Tuple[float, float]]
    exact_fn: Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]


def _mixed_south_north_masks(p: np.ndarray) -> Tuple[Callable, Callable]:
    """Partition boundary nodes at median Y into southern Neumann and northern Dirichlet."""
    b_mask = p[:, 2] != 0
    y_med = float(np.median(p[b_mask, 1]))
    return (lambda x, y: y < y_med), (lambda x, y: y >= y_med)


def build_problem(name: str, cloud: Cloud) -> ProblemInstance:
    """
    build_problem
    Construct a canonical benchmark ProblemInstance bound to the given Cloud geometry.
    """
    p = cloud.p

    if name == "Poisson":
        phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)
        src = lambda x, y: 10.0 * np.exp(2.0 * x + y)
        dom = cloud.set_boundary(Dirichlet(phi))
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src, order=0)
        return ProblemInstance(
            name, 0, dom, pde, False, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1])
        )

    if name == "Poisson_Neumann":
        cloud.estimate_normals()
        phi = lambda x, y: 2.0 * np.exp(2.0 * x + y)
        src = lambda x, y: 10.0 * np.exp(2.0 * x + y)

        def flux_p(x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
            return (4.0 * nx + 2.0 * ny) * np.exp(2.0 * x + y)

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary([Neumann(flux_p, where=is_neu), Dirichlet(phi, where=is_dir)])
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src, order=0)
        return ProblemInstance(
            name, 0, dom, pde, False, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1])
        )

    if name == "Perturbation":
        vx, vy, D = 1.0, 0.0, 1e-5
        phi = lambda x, y: (x**2 - np.exp(-(1.0 - x) / D)) * y * (1.0 - y)

        def src_pert(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            exp_t = np.exp((x - 1.0) / D)
            t1 = -D * (2.0 * exp_t - 2.0 * x**2 + y * (exp_t / (D**2) - 2.0) * (y - 1.0))
            t2 = -y * (2.0 * x - exp_t / D) * (y - 1.0)
            return t1 + t2

        dom = cloud.set_boundary(Dirichlet(phi))
        pde = PDE(operator=[vx, vy, -D, 0.0, -D, 0.0], source=src_pert, order=0)
        return ProblemInstance(
            name, 0, dom, pde, True, None, lambda pts, _T: phi(pts[:, 0], pts[:, 1])
        )

    if name == "Heat":
        v = 0.2
        bc = (
            lambda x, y, t=0.0, coef=None: np.exp(-2.0 * np.pi**2 * v * t)
            * np.sin(np.pi * x)
            * np.sin(np.pi * y)
        )
        ic = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
        dom = cloud.set_boundary(Dirichlet(bc))
        pde = PDE(operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v])

        def exact_h(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]),
                np.exp(-2.0 * v * np.pi**2 * T_arr),
            )

        return ProblemInstance(name, 1, dom, pde, False, (0.0, 1.0), exact_h)

    if name == "Heat_Neumann":
        cloud.estimate_normals()
        v = 0.2
        phi = (
            lambda x, y, t=0.0, coef=None: np.exp(-2.0 * np.pi**2 * v * t)
            * np.sin(np.pi * x)
            * np.sin(np.pi * y)
        )
        ic = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

        def flux_h(
            x: np.ndarray,
            y: np.ndarray,
            t: float = 0.0,
            coef: Any = None,
            nx: Optional[np.ndarray] = None,
            ny: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            decay = np.exp(-2.0 * np.pi**2 * v * t)
            u_x = np.pi * decay * np.cos(np.pi * x) * np.sin(np.pi * y)
            u_y = np.pi * decay * np.sin(np.pi * x) * np.cos(np.pi * y)
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary([Neumann(flux_h, where=is_neu), Dirichlet(phi, where=is_dir)])
        pde = PDE(operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v])

        def exact_hn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]),
                np.exp(-2.0 * v * np.pi**2 * T_arr),
            )

        return ProblemInstance(name, 1, dom, pde, False, (0.0, 0.5), exact_hn)

    if name == "Advection_Diffusion":
        v, a, b = 0.1, 0.3, 0.2
        interior = p[p[:, 2] == 0]
        if len(interior) > 0:
            xm, ym = float(np.mean(p[:, 0])), float(np.mean(p[:, 1]))
            idx = int(np.argmin((interior[:, 0] - xm) ** 2 + (interior[:, 1] - ym) ** 2))
            xc, yc = float(interior[idx, 0]), float(interior[idx, 1])
        else:
            xc, yc = float(np.mean(p[:, 0])), float(np.mean(p[:, 1]))

        def u_ad(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            denom = v * (4.0 * t + 1.0)
            dist2 = (x - a * t - xc) ** 2 + (y - b * t - yc) ** 2
            return (1.0 / (4.0 * t + 1.0)) * np.exp(-dist2 / denom)

        ic = lambda x, y: u_ad(x, y, 0.0)
        dom = cloud.set_boundary(Dirichlet(u_ad))
        pde = PDE(operator=[-a, -b, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic, order=1, coef=[v, a, b])

        def exact_ad(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            X, Y, T = pts[:, 0, None], pts[:, 1, None], T_arr[None, :]
            return (1.0 / (4.0 * T + 1.0)) * np.exp(
                -((X - a * T - xc) ** 2 + (Y - b * T - yc) ** 2) / (v * (4.0 * T + 1.0))
            )

        return ProblemInstance(name, 1, dom, pde, True, (0.0, 1.0), exact_ad)

    if name == "Advection_Reaction_Diffusion":
        a, b, nu, f_react, lam = 0.1, 0.1, 0.2, 0.5, 0.5

        def u_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            return np.cos(np.pi * x) * np.cos(np.pi * y) * np.exp(-lam * t)

        def src_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            decay = np.exp(-lam * t)
            u_val = np.cos(np.pi * x) * np.cos(np.pi * y) * decay
            adv = (
                np.pi
                * decay
                * (
                    a * np.sin(np.pi * x) * np.cos(np.pi * y)
                    + b * np.cos(np.pi * x) * np.sin(np.pi * y)
                )
            )
            return (2.0 * nu * np.pi**2 - lam - f_react) * u_val - adv

        ic = lambda x, y, t=0.0, coef=None: u_adr(x, y, 0.0)
        dom = cloud.set_boundary(Dirichlet(u_adr))
        pde = PDE(
            operator=[-a, -b, 2.0 * nu, 0.0, 2.0 * nu, f_react],
            ic=ic,
            source=src_adr,
            order=1,
            coef=[nu, a, b],
        )

        def exact_adr(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            return np.outer(
                np.cos(np.pi * pts[:, 0]) * np.cos(np.pi * pts[:, 1]), np.exp(-lam * T_arr)
            )

        return ProblemInstance(name, 1, dom, pde, True, (0.0, 2.0), exact_adr)

    if name == "Wave":
        c = float(np.sqrt(0.5))
        omega = np.pi * c * np.sqrt(2.0)
        bc = (
            lambda x, y, t=0.0, coef=None: np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
        )
        g_fn = (
            lambda x, y, t=0.0, coef=None: -omega
            * np.sin(omega * t)
            * np.sin(np.pi * x)
            * np.sin(np.pi * y)
        )
        ic = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
        dom = cloud.set_boundary(Dirichlet(bc))
        pde = PDE(
            operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], ic=ic, g=g_fn, order=2, coef=[c]
        )

        def exact_w(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr)
            )

        return ProblemInstance(name, 2, dom, pde, False, (0.0, 1.0), exact_w)

    if name == "Wave_Neumann":
        cloud.estimate_normals()
        c = 1.0
        omega = c * np.pi * np.sqrt(2.0)
        phi = (
            lambda x, y, t=0.0, coef=None: np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
        )
        ic = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)

        def flux_w(
            x: np.ndarray,
            y: np.ndarray,
            t: float = 0.0,
            coef: Any = None,
            nx: Optional[np.ndarray] = None,
            ny: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            osc = np.cos(omega * t)
            u_x = np.pi * osc * np.cos(np.pi * x) * np.sin(np.pi * y)
            u_y = np.pi * osc * np.sin(np.pi * x) * np.cos(np.pi * y)
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary([Neumann(flux_w, where=is_neu), Dirichlet(phi, where=is_dir)])
        pde = PDE(
            operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0], ic=ic, g=0.0, order=2, coef=[c]
        )

        def exact_wn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr)
            )

        return ProblemInstance(name, 2, dom, pde, False, (0.0, 0.3), exact_wn)

    raise ValueError(f"Unknown benchmark problem '{name}'. Valid problems: {PROBLEM_NAMES}.")
