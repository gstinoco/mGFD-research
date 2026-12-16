# Benchmark Problems (9 PDEs)

Every run in the primary `mGFD-research` benchmark executes one of nine canonical 2D partial differential equations defined declaratively in `codes/problems.py`. Every problem has a closed-form analytical solution $u_{\text{ex}}$ so nodal errors are computed exactly on arbitrary lake coastlines without needing a fine reference mesh.

## Quick overview of the nine PDEs

| Name | Class | Time order | Boundary type | `upwind` | Time horizon | Primary numerical test |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `Poisson` | Elliptic | `0` | Dirichlet | `False` | Stationary | Pure diffusion accuracy and `O(h^4)` convergence |
| `Poisson_Neumann` | Elliptic | `0` | Mixed (S: Neu, N: Dir) | `False` | Stationary | Ghost-node Neumann elimination on curved shores and islands |
| `Perturbation` | Singular elliptic | `0` | Dirichlet | `True` | Stationary | Extreme Péclet ($D=10^{-5}$), upwind split, and UA-AMG stability |
| `Heat` | Parabolic | `1` | Dirichlet | `False` | $t \in [0, 1]$ | Diffusion decay and automatic `BDF4` temporal accuracy |
| `Heat_Neumann` | Parabolic | `1` | Mixed (S: Neu, N: Dir) | `False` | $t \in [0, 0.5]$ | Time-varying Neumann flux coupled with `BDF4` / CN stepping |
| `Advection_Diffusion` | Transport | `1` | Dirichlet | `True` | $t \in [0, 1]$ | Moving Gaussian pulse with balanced diffusion + upwind advection |
| `Advection_Reaction_Diffusion` | Transport + source | `1` | Dirichlet | `True` | $t \in [0, 2]$ | Long-horizon forced transport with linear reaction term |
| `Wave` | Hyperbolic | `2` | Dirichlet | `False` | $t \in [0, 1]$ | Undamped standing wave and $F_3$ resolvent velocity filter |
| `Wave_Neumann` | Hyperbolic | `2` | Mixed (S: Neu, N: Dir) | `False` | $t \in [0, 0.3]$ | Undamped wave with ghost-node Neumann reflection and $F_3$ filter |

## Shared conventions across all 20 lakes

Two rules apply uniformly across every geometry in `codes/problems.py`.

First, `mGFD` defines a general second-order operator $L u = A u_{xx} + B u_{xy} + C u_{yy} + D u_x + E u_y + F u$ through the 6-element vector `operator = [D, E, 2*A, B, 2*C, F]`, where the factor of 2 on $A$ and $C$ matches the Taylor coefficients $\Delta x^2/2$ and $\Delta y^2/2$ (see [Mathematical Formulation](../methodology.md)).

Second, all three mixed boundary problems (`Poisson_Neumann`, `Heat_Neumann`, and `Wave_Neumann`) partition boundary nodes using `_mixed_south_north_masks(p)`. Taking all nodes with boundary flag $p_{i,2} \ne 0$ (both outer coastlines and interior islands), the benchmark computes the median vertical coordinate $y_{\text{med}} = \operatorname{median}\{y_i : p_{i,2} \ne 0\}$ and assigns:

$$\Gamma_N = \{p_i \in \partial \Omega : y_i < y_{\text{med}}\}, \qquad \Gamma_D = \{p_i \in \partial \Omega : y_i \ge y_{\text{med}}\}.$$

Every lake therefore exercises Neumann flux enforcement across half of its outer shoreline and, whenever islands intersect the southern half, across interior island perimeters as well. Outward unit normals $\hat{n}_i = (n_x, n_y)$ are computed automatically from coordinates via `cloud.estimate_normals()`.

## Elliptic and singular-perturbation problems (`order = 0`)

### 1. `Poisson`

- Governing equation: $\nabla^2 u = u_{xx} + u_{yy} = f(x, y)$ on $\Omega$.
- Operator vector: `[0, 0, 2, 0, 2, 0]`, `upwind = False`.
- Exact solution and forcing:

$$u_{\text{ex}}(x, y) = 2 e^{2x + y}, \qquad f(x, y) = 10 e^{2x + y}.$$

- Boundary condition: $u = u_{\text{ex}}$ on $\partial \Omega$.

Because all derivatives of $2 e^{2x+y}$ are non-zero everywhere, truncation terms never vanish artificially by symmetry. This test isolates pure spatial convergence for second-order and fourth-order stencils.

### 2. `Poisson_Neumann`

- Governing equation: $\nabla^2 u = 10 e^{2x + y}$ on $\Omega$.
- Operator vector: `[0, 0, 2, 0, 2, 0]`, `upwind = False`.
- Exact solution: $u_{\text{ex}}(x, y) = 2 e^{2x + y}$.
- Boundary conditions: Dirichlet $u = u_{\text{ex}}$ on $\Gamma_D$ ($y \ge y_{\text{med}}$) and outward normal flux on $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y) = \nabla u \cdot \hat{n} = (4 n_x + 2 n_y) e^{2x + y}.$$

This problem directly measures how accurately `estimate_cloud_normals` and `apply_ghost_neumann` capture curved coastlines, narrow peninsulas, and island boundaries.

### 3. `Perturbation`

- Governing equation: $v_x u_x + v_y u_y - D \nabla^2 u = f(x, y)$ with $v_x = 1.0$, $v_y = 0.0$, and $D = 10^{-5}$.
- Operator vector in `codes/problems.py`: `[1.0, 0.0, -1e-5, 0.0, -1e-5, 0.0]`, `upwind = True`.
- Exact solution:

$$u_{\text{ex}}(x, y) = \left(x^2 - e^{-(1 - x)/D}\right) y (1 - y).$$

- Manufactured forcing $f(x, y) = -D(u_{xx} + u_{yy}) + u_x$:

$$f(x, y) = -D\left[2 e^{(x-1)/D} - 2 x^2 + y(y - 1)\left(\frac{e^{(x-1)/D}}{D^2} - 2\right)\right] - y(y - 1)\left(2x - \frac{e^{(x-1)/D}}{D}\right).$$

- Boundary condition: $u = u_{\text{ex}}$ on $\partial \Omega$.

With diffusivity $D = 10^{-5}$, the exponential outflow layer near $x = 1$ has width $O(10^{-5})$, two orders of magnitude thinner than the Scale 5 spacing ($h \approx 2.8 \times 10^{-3}$). That regime checks oscillation-free operator-split upwinding and forces `NativeAMG` into its non-symmetric UA-AMG branch ($\alpha_{\text{asym}} > 0.50$).

## Parabolic and transport problems (`order = 1`)

### 4. `Heat`

- Governing equation: $u_t = \nu \nabla^2 u$ on $\Omega \times [0, 1]$ with $\nu = 0.2$.
- Operator vector: `[0, 0, 2*0.2, 0, 2*0.2, 0]`, `upwind = False`.
- Exact solution and initial state:

$$u_{\text{ex}}(x, y, t) = e^{-2 \pi^2 \nu t} \sin(\pi x) \sin(\pi y), \qquad u(x, y, 0) = \sin(\pi x) \sin(\pi y).$$

- Boundary condition: time-dependent Dirichlet $u = u_{\text{ex}}(x, y, t)$ on $\partial \Omega$.

Because the solution decays smoothly by more than an order of magnitude over $t \in [0, 1]$, any temporal truncation floor above $O(\Delta t^4)$ immediately caps fourth-order spatial convergence. This benchmark verifies the automatic `BDF4` pairing introduced in `v0.13.2`.

### 5. `Heat_Neumann`

- Governing equation: $u_t = \nu \nabla^2 u$ on $\Omega \times [0, 0.5]$ with $\nu = 0.2$.
- Operator vector: `[0, 0, 2*0.2, 0, 2*0.2, 0]`, `upwind = False`.
- Exact solution and initial state: identical to `Heat`.
- Boundary conditions: Dirichlet $u = u_{\text{ex}}$ on $\Gamma_D$ ($y \ge y_{\text{med}}$) and time-varying Neumann flux on $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y, t) = \pi e^{-2 \pi^2 \nu t}\left[n_x \cos(\pi x)\sin(\pi y) + n_y \sin(\pi x)\cos(\pi y)\right].$$

This problem tests transient ghost-node Neumann forcing $+c_i g_N(p_i, t)$ inside both Crank-Nicolson (`O2`) and Lagrange-bootstrapped `BDF4` (`O4`).

### 6. `Advection_Diffusion`

- Governing equation: $u_t = \nu \nabla^2 u - a u_x - b u_y$ on $\Omega \times [0, 1]$ with $\nu = 0.1$, $a = 0.3$, and $b = 0.2$.
- Operator vector: `[-a, -b, 2*nu, 0, 2*nu, 0]`, `upwind = True`.
- Pulse center $(x_c, y_c)$: selected automatically per lake as the interior node ($p_{i,2} = 0$) closest in Euclidean distance to the geometric cloud centroid $(\bar{x}, \bar{y})$.
- Exact solution (advecting, spreading Gaussian pulse):

$$u_{\text{ex}}(x, y, t) = \frac{1}{4t + 1} \exp\!\left(-\frac{(x - a t - x_c)^2 + (y - b t - y_c)^2}{\nu(4t + 1)}\right).$$

- Initial and boundary conditions: $u(x, y, 0) = u_{\text{ex}}(x, y, 0)$ in $\Omega$ and time-varying Dirichlet $u = u_{\text{ex}}(x, y, t)$ on $\partial \Omega$.

The pulse moves diagonally across irregular point clouds and islands while widening diffusively. Any excessive numerical dissipation smears the peak amplitude, while poorly conditioned upwind stars introduce trailing ripples.

### 7. `Advection_Reaction_Diffusion`

- Governing equation: $u_t = \nu \nabla^2 u - a u_x - b u_y + f_r u + S(x, y, t)$ on $\Omega \times [0, 2]$ with $\nu = 0.2$, $a = 0.1$, $b = 0.1$, $f_r = 0.5$, and decay constant $\lambda = 0.5$.
- Operator vector: `[-a, -b, 2*nu, 0, 2*nu, f_r]`, `upwind = True`.
- Exact solution and manufactured source:

$$u_{\text{ex}}(x, y, t) = \cos(\pi x)\cos(\pi y) e^{-\lambda t},$$

$$S(x, y, t) = (2\nu\pi^2 - \lambda - f_r)\, u_{\text{ex}}(x, y, t) - \pi e^{-\lambda t}\left[a \sin(\pi x)\cos(\pi y) + b \cos(\pi x)\sin(\pi y)\right].$$

- Initial and boundary conditions: $u(x, y, 0) = \cos(\pi x)\cos(\pi y)$ and time-varying Dirichlet $u = u_{\text{ex}}(x, y, t)$.

With positive linear reaction ($f_r = 0.5$), time-dependent forcing, and a doubled horizon $t \in [0, 2]$, this test exercises all six operator terms simultaneously over thousands of time steps.

## Hyperbolic wave problems (`order = 2`)

### 8. `Wave`

- Governing equation: $u_{tt} = c^2 \nabla^2 u$ on $\Omega \times [0, 1]$ with wave speed $c = \sqrt{0.5}$ and angular frequency $\omega = \pi c \sqrt{2} = \pi$.
- Operator vector: `[0, 0, 2*c^2, 0, 2*c^2, 0]` (`[0, 0, 1, 0, 1, 0]`), `upwind = False`, zero physical damping ($\eta = 0$).
- Exact solution, initial state, and analytical velocity:

$$u_{\text{ex}}(x, y, t) = \cos(\omega t)\sin(\pi x)\sin(\pi y), \qquad u(x, y, 0) = \sin(\pi x)\sin(\pi y), \qquad g(x, y, t) = -\omega \sin(\omega t)\sin(\pi x)\sin(\pi y).$$

- Boundary condition: time-dependent Dirichlet $u = u_{\text{ex}}(x, y, t)$ on $\partial \Omega$.

Physical damping is strictly zero, so any unstable complex eigenvalue caused by $k$-NN matrix asymmetry grows exponentially across $t \in [0, 1]$. This test validates long-horizon stability of the $F_3$ filter at `O(h^2)` and `O(h^4)`.

### 9. `Wave_Neumann`

- Governing equation: $u_{tt} = c^2 \nabla^2 u$ on $\Omega \times [0, 0.3]$ with $c = 1.0$ and $\omega = \pi \sqrt{2}$.
- Operator vector: `[0, 0, 2, 0, 2, 0]`, `upwind = False`, zero damping ($\eta = 0$).
- Exact solution and initial conditions: $u_{\text{ex}}(x, y, t) = \cos(\omega t)\sin(\pi x)\sin(\pi y)$, $u(x, y, 0) = \sin(\pi x)\sin(\pi y)$, and initial velocity $u_t(x, y, 0) = 0$.
- Boundary conditions: Dirichlet $u = u_{\text{ex}}$ on $\Gamma_D$ ($y \ge y_{\text{med}}$) and oscillating normal flux on $\Gamma_N$ ($y < y_{\text{med}}$):

$$\frac{\partial u}{\partial \hat{n}}(x, y, t) = \pi \cos(\omega t)\left[n_x \cos(\pi x)\sin(\pi y) + n_y \sin(\pi x)\cos(\pi y)\right].$$

This is the strictest transient test in the suite: undamped acoustic waves reflect repeatedly off curved Neumann coastlines and islands, coupling ghost-node boundary elimination with the $F_3$ velocity filter.

## Analytical problems in the three focused studies (`codes/run_studies.py`)

Beyond the nine primary PDEs, `codes/run_studies.py` evaluates three additional analytical setups on the five representative lakes (`Zirahuen`, `Patzcuaro`, `Huron`, `Titicaca`, `Ness`):

1. Biharmonic operators and coupled BVP (`run_biharmonic_study`): evaluates $u(x, y) = \sin(\pi x)\sin(\pi y)$ under the direct 14-term Biharmonic operator $\nabla^4 u = 4\pi^4 u$, the 15-term shifted operator $\nabla^4 u + 3u = (4\pi^4 + 3)u$, and the coupled simply-supported BVP $\nabla^2 w = 4\pi^4 \sin(\pi x)\sin(\pi y)$ ($w|_{\partial\Omega} = -2\pi^2 \sin(\pi x)\sin(\pi y)$) followed by $\nabla^2 u = w$ ($u|_{\partial\Omega} = \sin(\pi x)\sin(\pi y)$).
2. Localized steep Gaussian peak (`run_adaptivity_study`): solves stationary Poisson $\nabla^2 u = f$ with Dirichlet data for a sharp interior peak centered at the Scale 1 interior node $(x_c, y_c)$ closest to the cloud centroid ($\alpha = 80$):

$$u_{\text{ex}}(x, y) = \exp\!\left(-\alpha\left[(x - x_c)^2 + (y - y_c)^2\right]\right), \qquad f(x, y) = 4\alpha\left(\alpha\left[(x - x_c)^2 + (y - y_c)^2\right] - 1\right) u_{\text{ex}}(x, y).$$

3. Multi-solver `NativeAMG` scaling (`run_amg_scaling_study`): reuses `Poisson`, `Poisson_Neumann`, `Perturbation`, `Heat`, and `Wave` directly from `codes/problems.py`, capping the Scale 5 transient horizon to $t \in [0, 0.1]$ across all four solver lanes so per-step timing stays strictly comparable.

Next: inspect cloud calibration, run counts, error metrics, and versioned archiving in [Experimental Protocol & Metrics](protocol.md).
