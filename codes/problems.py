"""
codes.problems - Declarative Catalog of Canonical PDE Benchmark Problems

Overview:
    Centralizes all 9 official 2D PDE benchmark problems (elliptic, singular perturbation,
    parabolic, advection-diffusion-reaction, hyperbolic, with Dirichlet and mixed
    Dirichlet-Neumann boundary conditions) into a declarative factory consumed by
    run_benchmark.py, run_studies.py, and plot_results.py.

Public API:
    PROBLEM_NAMES       Canonical ordered tuple of benchmark problem names.
    ProblemInstance     Dataclass holding configured Domain, PDE, exact evaluator, and metadata.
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
        SIIIA MATH: Soluciones de Ingeniería. México.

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
    """
    Configured benchmark problem pairing domain, PDE, and analytical reference.

    Attributes
    ----------
    name : str
        Canonical benchmark problem identifier from ``PROBLEM_NAMES``.
    order : int
        Temporal derivative order (``0`` stationary, ``1`` parabolic/advective,
        ``2`` hyperbolic wave).
    domain : Domain
        Point cloud geometry bound to Dirichlet or mixed Dirichlet-Neumann
        boundary conditions.
    pde : PDE
        Configured mGFD differential operator, source term, and initial data.
    upwind : bool
        ``True`` when upwind stabilization is enabled for advective terms.
    t_span : tuple of (float, float), optional
        Physical time interval ``(t_start, t_end)`` for transient problems, or
        ``None`` for stationary equations.
    exact_fn : callable
        Analytical evaluator accepting ``(pts, t_arr)`` and returning the exact
        solution array.
    """

    name: str
    order: int
    domain: Domain
    pde: PDE
    upwind: bool
    t_span: Optional[Tuple[float, float]]
    exact_fn: Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]


def _mixed_south_north_masks(
    p: np.ndarray,
) -> Tuple[
    Callable[[np.ndarray, np.ndarray], np.ndarray],
    Callable[[np.ndarray, np.ndarray], np.ndarray],
]:
    """
    Partition boundary nodes at median Y into southern Neumann and northern Dirichlet.

    Parameters
    ----------
    p : ndarray of float, shape (m, 3)
        Point cloud array ``[x, y, flag]``.

    Returns
    -------
    is_south : callable
        Predicate selecting boundary points strictly below the median Y value.
    is_north : callable
        Predicate selecting boundary points at or above the median Y value.
    """
    # 1. Compute median boundary Y coordinate
    b_mask = p[:, 2] != 0
    y_med = float(np.median(p[b_mask, 1]))

    # 2. Build southern Neumann and northern Dirichlet predicates
    def is_south(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Return boolean mask for boundary points in the southern half.

        Parameters
        ----------
        x : ndarray of float, shape (n,)
            Horizontal coordinates of queried nodes.
        y : ndarray of float, shape (n,)
            Vertical coordinates of queried nodes.

        Returns
        -------
        mask : ndarray of bool, shape (n,)
            ``True`` where ``y < y_med``.
        """
        return y < y_med

    def is_north(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Return boolean mask for boundary points in the northern half.

        Parameters
        ----------
        x : ndarray of float, shape (n,)
            Horizontal coordinates of queried nodes.
        y : ndarray of float, shape (n,)
            Vertical coordinates of queried nodes.

        Returns
        -------
        mask : ndarray of bool, shape (n,)
            ``True`` where ``y >= y_med``.
        """
        return y >= y_med

    return is_south, is_north


def build_problem(name: str, cloud: Cloud) -> ProblemInstance:
    """
    Construct a canonical benchmark ``ProblemInstance`` bound to a point cloud.

    Parameters
    ----------
    name : str
        Benchmark problem identifier from ``PROBLEM_NAMES``.
    cloud : Cloud
        Point cloud geometry on which boundary conditions are attached.

    Returns
    -------
    instance : ProblemInstance
        Configured problem containing domain, PDE, exact evaluator, and metadata.

    Raises
    ------
    ValueError
        If ``name`` is not listed in ``PROBLEM_NAMES``.
    """
    p = cloud.p

    # 1. Poisson (Dirichlet)
    if name == "Poisson":

        def phi_poisson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the analytical Poisson solution.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact field values ``2 * exp(2x + y)``.
            """
            return 2.0 * np.exp(2.0 * x + y)

        def src_poisson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the Poisson forcing term.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Source values ``10 * exp(2x + y)``.
            """
            return 10.0 * np.exp(2.0 * x + y)

        def exact_poisson(pts: np.ndarray, _t_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact Poisson solution on a point cloud.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            _t_arr : ndarray of float, shape (t,), optional
                Unused time vector for stationary problems.

            Returns
            -------
            u_exact : ndarray of float, shape (m,)
                Exact stationary solution at each node.
            """
            return phi_poisson(pts[:, 0], pts[:, 1])

        dom = cloud.set_boundary(Dirichlet(phi_poisson))
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src_poisson, order=0)
        return ProblemInstance(name, 0, dom, pde, False, None, exact_poisson)

    # 2. Poisson (mixed Dirichlet-Neumann)
    if name == "Poisson_Neumann":
        cloud.estimate_normals()

        def phi_poisson_neu(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the analytical solution for mixed-BC Poisson.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact field values ``2 * exp(2x + y)``.
            """
            return 2.0 * np.exp(2.0 * x + y)

        def src_poisson_neu(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the forcing term for mixed-BC Poisson.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Source values ``10 * exp(2x + y)``.
            """
            return 10.0 * np.exp(2.0 * x + y)

        def flux_p(x: np.ndarray, y: np.ndarray, nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
            """
            Evaluate the outward normal flux for mixed-BC Poisson.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates of Neumann boundary nodes.
            y : ndarray of float, shape (n,)
                Vertical coordinates of Neumann boundary nodes.
            nx : ndarray of float, shape (n,)
                Outward unit normal x-components.
            ny : ndarray of float, shape (n,)
                Outward unit normal y-components.

            Returns
            -------
            flux : ndarray of float, shape (n,)
                Normal derivative ``du/dn`` along the Neumann boundary.
            """
            return (4.0 * nx + 2.0 * ny) * np.exp(2.0 * x + y)

        def exact_poisson_neu(pts: np.ndarray, _t_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact mixed-BC Poisson solution on a point cloud.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            _t_arr : ndarray of float, shape (t,), optional
                Unused time vector for stationary problems.

            Returns
            -------
            u_exact : ndarray of float, shape (m,)
                Exact stationary solution at each node.
            """
            return phi_poisson_neu(pts[:, 0], pts[:, 1])

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary(
            [Neumann(flux_p, where=is_neu), Dirichlet(phi_poisson_neu, where=is_dir)]
        )
        pde = PDE(operator=[0.0, 0.0, 2.0, 0.0, 2.0, 0.0], source=src_poisson_neu, order=0)
        return ProblemInstance(name, 0, dom, pde, False, None, exact_poisson_neu)

    # 3. Singular perturbation (Dirichlet)
    if name == "Perturbation":
        vx, vy, D = 1.0, 0.0, 1e-5

        def phi_pert(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the analytical boundary-layer perturbation solution.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact singular-perturbation field values.
            """
            return (x**2 - np.exp(-(1.0 - x) / D)) * y * (1.0 - y)

        def src_pert(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the forcing term for the singular perturbation PDE.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Manufactured source term matching ``phi_pert``.
            """
            exp_t = np.exp((x - 1.0) / D)
            t1 = -D * (2.0 * exp_t - 2.0 * x**2 + y * (exp_t / (D**2) - 2.0) * (y - 1.0))
            t2 = -y * (2.0 * x - exp_t / D) * (y - 1.0)
            return t1 + t2

        def exact_pert(pts: np.ndarray, _t_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact singular perturbation solution on a point cloud.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            _t_arr : ndarray of float, shape (t,), optional
                Unused time vector for stationary problems.

            Returns
            -------
            u_exact : ndarray of float, shape (m,)
                Exact stationary solution at each node.
            """
            return phi_pert(pts[:, 0], pts[:, 1])

        dom = cloud.set_boundary(Dirichlet(phi_pert))
        pde = PDE(operator=[vx, vy, -2.0 * D, 0.0, -2.0 * D, 0.0], source=src_pert, order=0)
        return ProblemInstance(name, 0, dom, pde, True, None, exact_pert)

    # 4. Heat (Dirichlet)
    if name == "Heat":
        v = 0.2

        def bc_heat(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the time-dependent Dirichlet boundary condition for Heat.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact Dirichlet boundary values at time ``t``.
            """
            return np.exp(-2.0 * np.pi**2 * v * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

        def ic_heat(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the initial temperature profile at ``t = 0``.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial field values ``sin(pi * x) * sin(pi * y)``.
            """
            return np.sin(np.pi * x) * np.sin(np.pi * y)

        def exact_h(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact transient Heat solution across all time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]),
                np.exp(-2.0 * v * np.pi**2 * T_arr),
            )

        dom = cloud.set_boundary(Dirichlet(bc_heat))
        pde = PDE(operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic_heat, order=1, coef=[v])
        return ProblemInstance(name, 1, dom, pde, False, (0.0, 1.0), exact_h)

    # 5. Heat (mixed Dirichlet-Neumann)
    if name == "Heat_Neumann":
        cloud.estimate_normals()
        v = 0.2

        def phi_heat_neu(
            x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None
        ) -> np.ndarray:
            """
            Evaluate the Dirichlet boundary value for mixed-BC Heat.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact boundary values at time ``t``.
            """
            return np.exp(-2.0 * np.pi**2 * v * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

        def ic_heat_neu(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the initial condition for mixed-BC Heat.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial field values ``sin(pi * x) * sin(pi * y)``.
            """
            return np.sin(np.pi * x) * np.sin(np.pi * y)

        def flux_h(
            x: np.ndarray,
            y: np.ndarray,
            t: float = 0.0,
            coef: Any = None,
            nx: Optional[np.ndarray] = None,
            ny: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            """
            Evaluate the outward normal flux for mixed-BC Heat.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates of Neumann boundary nodes.
            y : ndarray of float, shape (n,)
                Vertical coordinates of Neumann boundary nodes.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.
            nx : ndarray of float, shape (n,), optional
                Outward unit normal x-components.
            ny : ndarray of float, shape (n,), optional
                Outward unit normal y-components.

            Returns
            -------
            flux : ndarray of float, shape (n,)
                Normal derivative ``du/dn`` at time ``t``.
            """
            decay = np.exp(-2.0 * np.pi**2 * v * t)
            u_x = np.pi * decay * np.cos(np.pi * x) * np.sin(np.pi * y)
            u_y = np.pi * decay * np.sin(np.pi * x) * np.cos(np.pi * y)
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)

        def exact_hn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact mixed-BC Heat solution across all time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]),
                np.exp(-2.0 * v * np.pi**2 * T_arr),
            )

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary(
            [Neumann(flux_h, where=is_neu), Dirichlet(phi_heat_neu, where=is_dir)]
        )
        pde = PDE(
            operator=[0.0, 0.0, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic_heat_neu, order=1, coef=[v]
        )
        return ProblemInstance(name, 1, dom, pde, False, (0.0, 0.5), exact_hn)

    # 6. Advection-diffusion (Dirichlet)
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
            """
            Evaluate the translating Gaussian pulse for advection-diffusion.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact concentration values at time ``t``.
            """
            denom = v * (4.0 * t + 1.0)
            dist2 = (x - a * t - xc) ** 2 + (y - b * t - yc) ** 2
            return (1.0 / (4.0 * t + 1.0)) * np.exp(-dist2 / denom)

        def ic_ad(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the initial Gaussian pulse at ``t = 0``.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial concentration field.
            """
            return u_ad(x, y, 0.0)

        def exact_ad(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact advection-diffusion solution across all time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            X, Y, T = pts[:, 0, None], pts[:, 1, None], T_arr[None, :]
            return (1.0 / (4.0 * T + 1.0)) * np.exp(
                -((X - a * T - xc) ** 2 + (Y - b * T - yc) ** 2) / (v * (4.0 * T + 1.0))
            )

        dom = cloud.set_boundary(Dirichlet(u_ad))
        pde = PDE(operator=[-a, -b, 2.0 * v, 0.0, 2.0 * v, 0.0], ic=ic_ad, order=1, coef=[v, a, b])
        return ProblemInstance(name, 1, dom, pde, True, (0.0, 1.0), exact_ad)

    # 7. Advection-reaction-diffusion (Dirichlet)
    if name == "Advection_Reaction_Diffusion":
        a, b, nu, f_react, lam = 0.1, 0.1, 0.2, 0.5, 0.5

        def u_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the exact advection-reaction-diffusion field.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact solution values at time ``t``.
            """
            return np.cos(np.pi * x) * np.cos(np.pi * y) * np.exp(-lam * t)

        def src_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the manufactured source term for advection-reaction-diffusion.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Forcing values matching ``u_adr`` at time ``t``.
            """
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

        def ic_adr(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the initial condition for advection-reaction-diffusion.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Unused time argument for interface compatibility.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial field values at ``t = 0``.
            """
            return u_adr(x, y, 0.0)

        def exact_adr(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact advection-reaction-diffusion matrix across time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            return np.outer(
                np.cos(np.pi * pts[:, 0]) * np.cos(np.pi * pts[:, 1]), np.exp(-lam * T_arr)
            )

        dom = cloud.set_boundary(Dirichlet(u_adr))
        pde = PDE(
            operator=[-a, -b, 2.0 * nu, 0.0, 2.0 * nu, f_react],
            ic=ic_adr,
            source=src_adr,
            order=1,
            coef=[nu, a, b],
        )
        return ProblemInstance(name, 1, dom, pde, True, (0.0, 2.0), exact_adr)

    # 8. Wave (Dirichlet)
    if name == "Wave":
        c = float(np.sqrt(0.5))
        omega = np.pi * c * np.sqrt(2.0)

        def bc_wave(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the Dirichlet boundary condition for the Wave equation.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact standing-wave displacement at time ``t``.
            """
            return np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

        def g_wave(x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None) -> np.ndarray:
            """
            Evaluate the time derivative ``du/dt`` for the Wave equation.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact velocity field at time ``t``.
            """
            return -omega * np.sin(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

        def ic_wave(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the initial displacement for the Wave equation.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial displacement ``sin(pi * x) * sin(pi * y)``.
            """
            return np.sin(np.pi * x) * np.sin(np.pi * y)

        def exact_w(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact Wave solution across all time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr)
            )

        dom = cloud.set_boundary(Dirichlet(bc_wave))
        pde = PDE(
            operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0],
            ic=ic_wave,
            g=g_wave,
            order=2,
            coef=[c],
        )
        return ProblemInstance(name, 2, dom, pde, False, (0.0, 1.0), exact_w)

    # 9. Wave (mixed Dirichlet-Neumann)
    if name == "Wave_Neumann":
        cloud.estimate_normals()
        c = 1.0
        omega = c * np.pi * np.sqrt(2.0)

        def phi_wave_neu(
            x: np.ndarray, y: np.ndarray, t: float = 0.0, coef: Any = None
        ) -> np.ndarray:
            """
            Evaluate the Dirichlet boundary value for mixed-BC Wave.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Exact standing-wave displacement at time ``t``.
            """
            return np.cos(omega * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

        def ic_wave_neu(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            """
            Evaluate the initial displacement for mixed-BC Wave.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates.
            y : ndarray of float, shape (n,)
                Vertical coordinates.

            Returns
            -------
            values : ndarray of float, shape (n,)
                Initial displacement ``sin(pi * x) * sin(pi * y)``.
            """
            return np.sin(np.pi * x) * np.sin(np.pi * y)

        def flux_w(
            x: np.ndarray,
            y: np.ndarray,
            t: float = 0.0,
            coef: Any = None,
            nx: Optional[np.ndarray] = None,
            ny: Optional[np.ndarray] = None,
        ) -> np.ndarray:
            """
            Evaluate the outward normal flux for mixed-BC Wave.

            Parameters
            ----------
            x : ndarray of float, shape (n,)
                Horizontal coordinates of Neumann boundary nodes.
            y : ndarray of float, shape (n,)
                Vertical coordinates of Neumann boundary nodes.
            t : float, default=0.0
                Physical time instant.
            coef : sequence of float, optional
                Optional PDE coefficient vector from the solver interface.
            nx : ndarray of float, shape (n,), optional
                Outward unit normal x-components.
            ny : ndarray of float, shape (n,), optional
                Outward unit normal y-components.

            Returns
            -------
            flux : ndarray of float, shape (n,)
                Normal derivative ``du/dn`` at time ``t``.
            """
            osc = np.cos(omega * t)
            u_x = np.pi * osc * np.cos(np.pi * x) * np.sin(np.pi * y)
            u_y = np.pi * osc * np.sin(np.pi * x) * np.cos(np.pi * y)
            return (nx * u_x + ny * u_y) if (nx is not None and ny is not None) else (u_x + u_y)

        def exact_wn(pts: np.ndarray, T_arr: Optional[np.ndarray]) -> np.ndarray:
            """
            Evaluate the exact mixed-BC Wave solution across all time levels.

            Parameters
            ----------
            pts : ndarray of float, shape (m, 3)
                Point cloud coordinates ``[x, y, flag]``.
            T_arr : ndarray of float, shape (t,), optional
                Discrete time grid at which to evaluate the exact field.

            Returns
            -------
            u_exact : ndarray of float, shape (m, t)
                Space-time exact solution matrix.
            """
            assert T_arr is not None
            return np.outer(
                np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]), np.cos(omega * T_arr)
            )

        is_neu, is_dir = _mixed_south_north_masks(p)
        dom = cloud.set_boundary(
            [Neumann(flux_w, where=is_neu), Dirichlet(phi_wave_neu, where=is_dir)]
        )
        pde = PDE(
            operator=[0.0, 0.0, 2.0 * c**2, 0.0, 2.0 * c**2, 0.0],
            ic=ic_wave_neu,
            g=0.0,
            order=2,
            coef=[c],
        )
        return ProblemInstance(name, 2, dom, pde, False, (0.0, 0.3), exact_wn)

    raise ValueError(f"Unknown benchmark problem '{name}'. Valid problems: {PROBLEM_NAMES}.")
