# Mathematical Formulation

This page documents the full mathematical formulation implemented in `mGFD v0.13.2` and evaluated across all `5,770` benchmark runs in `mGFD-research`. Every section opens with a short plain-language intuition before giving exact matrices, stability bounds, and discrete algorithms.

!!! tip "How the technical reference is organized"
    Start here for the numerical discretization and solver theory. Continue to [Benchmark Problems (9 PDEs)](methodology/problems.md) for the exact equations, analytical solutions, and boundary rules of every test case, and to [Experimental Protocol & Metrics](methodology/protocol.md) for cloud calibration, run counts, error formulas, and version archiving. For hands-on Python usage guides, visit the [mGFD Core Library Documentation](https://gstinoco.github.io/mGFD/).

## 1. General second-order operator and local Taylor consistency

In plain terms, `mGFD` replaces classical finite-difference grid stencils with local linear combinations built directly from neighboring scattered points. No triangulation, polygonal mesh, or element connectivity table is ever built.

Let $P = \{p_i = (x_i, y_i)\}_{i=1}^m$ be an unstructured 2D point cloud where every node carries a single global index $i \in \{1, \dots, m\}$. On this cloud, consider the second-order linear differential operator $L$:

$$L u = A u_{xx} + B u_{xy} + C u_{yy} + D u_x + E u_y + F u,$$

where $A, B, C$ govern diffusion or wave dispersion, $D, E$ set advective transport velocity, and $F$ is a linear reaction coefficient.

<figure class="mgfd-figure" markdown="block">
![Arbitrary unstructured distribution of nodes](images/methodology_nodes.png)
<figcaption markdown="span">Fig 1. Arbitrary unstructured distribution of nodes in a two-dimensional domain.</figcaption>
</figure>

Around each node $p_i = (x_i, y_i)$, the solver selects a local star of $n_i$ neighbors $\{p_j = (x_j, y_j)\}_{j=1}^{n_i}$ with relative displacements:

$$\Delta x_j = x_j - x_i, \qquad \Delta y_j = y_j - y_i \qquad (j = 1, \dots, n_i).$$

The discrete operator $L_0$ approximates $L u(p_i)$ as a linear combination of nodal values inside the star:

$$L_0 u(p_i) = \Gamma_0 u(p_i) + \sum_{j=1}^{n_i} \Gamma_j u(p_j).$$

For a smooth function $u \in C^3(\bar{\Omega})$ with third partial derivatives locally bounded by $M_3 = \max_{|\alpha|=3} |D^\alpha u|$, expanding $u(p_j)$ in a Taylor series around $p_i$ gives:

$$u(p_j) = u(p_i) + \Delta x_j u_x(p_i) + \Delta y_j u_y(p_i) + \frac{\Delta x_j^2}{2} u_{xx}(p_i) + \Delta x_j \Delta y_j u_{xy}(p_i) + \frac{\Delta y_j^2}{2} u_{yy}(p_i) + R_j,$$

where the remainder satisfies $|R_j| \le \frac{1}{6} M_3 h_i^3$ and $h_i = \max_{1 \le j \le n_i} \|p_j - p_i\|_2$ is the stencil radius. Substituting this expansion into $L_0 u(p_i)$ and matching the coefficients of $u$ and its five first and second partial derivatives to $L u(p_i)$ yields the $5 \times n_i$ consistency system $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ for $\boldsymbol{\Gamma} = (\Gamma_1, \dots, \Gamma_{n_i})^T$:

$$
\begin{pmatrix}
\Delta x_1 & \dots & \Delta x_{n_i} \\
\Delta y_1 & \dots & \Delta y_{n_i} \\
\Delta x_1^2 & \dots & \Delta x_{n_i}^2 \\
\Delta x_1 \Delta y_1 & \dots & \Delta x_{n_i} \Delta y_{n_i} \\
\Delta y_1^2 & \dots & \Delta y_{n_i}^2
\end{pmatrix}
\begin{pmatrix}
\Gamma_1 \\
\Gamma_2 \\
\vdots \\
\Gamma_{n_i}
\end{pmatrix}
=
\begin{pmatrix}
D(p_i) \\
E(p_i) \\
2 A(p_i) \\
B(p_i) \\
2 C(p_i)
\end{pmatrix}.
$$

Because the rows for $\Delta x_j^2$ and $\Delta y_j^2$ absorb the Taylor factor $1/2$, the right-hand side carries $2A$ and $2C$. That is why the 6-element `PDE` operator vector in `mGFD` follows the order `[D, E, 2*A, B, 2*C, F]`. Once $\boldsymbol{\Gamma}$ is known, the central coefficient follows directly from zero-order consistency:

$$\Gamma_0 = F(p_i) - \sum_{j=1}^{n_i} \Gamma_j.$$

<figure class="mgfd-figure" markdown="block">
![Local star neighborhood around a central node](images/methodology_neighbors.png)
<figcaption markdown="span">Fig 2. Local star neighborhood selected around a central node.</figcaption>
</figure>

A consistent solution exists whenever $M$ has full row rank 5. Geometrically, the neighbor set cannot be collinear and cannot lie entirely on a single conic section (circle, ellipse, parabola, hyperbola, or pair of lines) through $p_i$. Picking $n_i > 5$ (default $n_i = 16$ at `spatial_order=2`) makes $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ underdetermined and gives angular redundancy on irregular point clouds. On non-symmetric interior stars at second order, `mGFD v0.13.2` also cancels leading cubic truncation modes whenever the star geometry supports full rank, sharpening $O(h^2)$ accuracy without widening the stencil.

## 2. Dimensionless row scaling and parameter-free Moore-Penrose SVD

When spacing $h_i$ shrinks across refined clouds, raw powers like $\Delta x_j$ and $\Delta x_j^4$ span many orders of magnitude and distort the condition number of $M$. Scaling every star to unit radius before factoring removes that numerical sensitivity completely.

For each node $p_i$, `mGFD` computes the star radius $r_{\max} = \max_{1 \le j \le n_i} \|p_j - p_i\|_2$ and defines dimensionless coordinates:

$$\hat{x}_j = \frac{\Delta x_j}{r_{\max}}, \qquad \hat{y}_j = \frac{\Delta y_j}{r_{\max}}.$$

Rewriting the Taylor constraints in $(\hat{x}_j, \hat{y}_j)$ produces the row-scaled system $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$, where each $k$-th derivative entry in $\boldsymbol{\beta}$ is scaled by $r_{\max}^{-k}$ ($r_{\max}^{-1}$ for first derivatives, $r_{\max}^{-2}$ for second derivatives, and so on). The condition number of $\hat{M}$ depends only on local star geometry, never on physical units or domain scale.

Since $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$ is underdetermined for $n_i > 5$, `mGFD` computes the unique minimum Euclidean-norm solution via the Moore-Penrose SVD pseudoinverse:

$$\boldsymbol{\Gamma} = \hat{M}^+ \hat{\boldsymbol{\beta}} = \arg\min_{\hat{M}\boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}} \|\boldsymbol{\Gamma}\|_2.$$

No radial weight functions and no user-tuned shape parameters enter this calculation. Stencil assembly stays fast, reproduces quadratic polynomials at `spatial_order=2` and quartic polynomials at `spatial_order=4` to machine precision, and avoids parameter retuning when changing geometries or refinement levels.

## 3. Fourth-order stencils ($O(h^4)$), Lebesgue stability cascade, and Biharmonic operators

Fourth-order stencils fit a degree-4 polynomial around each node so errors drop roughly $16\times$ every time spacing halves. Near sharp bays or narrow islands, a single skewed star can still overfit; a local Lebesgue ratio check catches those rare rows automatically and lowers their degree individually.

Setting `spatial_order=4` expands the dimensionless Taylor basis to all 14 non-constant 2D monomials up to degree 4 (2 linear, 3 quadratic, 4 cubic, and 5 quartic terms):

$$\mathbf{m}(\hat{x}_j, \hat{y}_j) = \left(\hat{x}_j, \hat{y}_j, \tfrac{1}{2}\hat{x}_j^2, \hat{x}_j \hat{y}_j, \tfrac{1}{2}\hat{y}_j^2, \tfrac{1}{6}\hat{x}_j^3, \tfrac{1}{2}\hat{x}_j^2 \hat{y}_j, \tfrac{1}{2}\hat{x}_j \hat{y}_j^2, \tfrac{1}{6}\hat{y}_j^3, \tfrac{1}{24}\hat{x}_j^4, \tfrac{1}{6}\hat{x}_j^3 \hat{y}_j, \tfrac{1}{4}\hat{x}_j^2 \hat{y}_j^2, \tfrac{1}{6}\hat{x}_j \hat{y}_j^3, \tfrac{1}{24}\hat{y}_j^4\right)^T \in \mathbb{R}^{14}.$$

The $14 \times n_i$ scaled consistency system is solved by the same Moore-Penrose SVD pseudoinverse with at least $n_i = 20$ quadrant-balanced neighbors (benchmark default $n_i = 25$).

### Local Lebesgue stability cascade

High-degree extrapolation on one-sided boundary stars can produce large alternating coefficients in $\boldsymbol{\Gamma}$, much like Runge oscillations in 1D interpolation. Even a few such rows can create unstable eigenvalues in $K$.

To keep fourth-order interior convergence while protecting global spectral stability, every diffusive or elliptic row checks two conditions: negative central diagonal ($\Gamma_0 < 0$) and a bounded local Lebesgue ratio:

$$\Lambda_i = \frac{1}{|\Gamma_0|} \sum_{j=1}^{n_i} |\Gamma_j| \le \Lambda_{\max}.$$

Interior rows use $\Lambda_{\max} = 6.0$; stars touching Neumann boundary nodes enforce a stricter ceiling $\Lambda_{\max} = 1.5$ to suppress Schur-complement boundary amplification. When a boundary-adjacent star violates these checks, only that single row drops to a 9-monomial cubic stencil ($O(h^3)$) and, if still above threshold, to the 5-monomial second-order SVD stencil ($O(h^2)$). Nearly every interior star remains fourth order, so global errors track $\mathcal{O}(h^4)$ while $\max \operatorname{Re}(\lambda) < 0$.

### Direct fourth-order and Biharmonic operators

Because the 14-monomial basis explicitly contains $u_{xxxx}$, $u_{xxyy}$, and $u_{yyyy}$, `mGFD` accepts 14-term and 15-term operator vectors directly at `spatial_order=4`. Accounting for the Taylor denominators $1/24$ and $1/4$ in $\mathbf{m}$, the direct Biharmonic operator $\nabla^4 u + \sigma u = u_{xxxx} + 2 u_{xxyy} + u_{yyyy} + \sigma u$ maps to the sparse coefficient vector:

$$L_{15}[9] = 24, \qquad L_{15}[11] = 8, \qquad L_{15}[13] = 24, \qquad L_{15}[14] = \sigma,$$

with all remaining entries set to zero. For simply-supported boundary value problems ($u = g_1$ and $\nabla^2 u = g_2$ on $\partial \Omega$), the same solver also handles the standard coupled second-order split $\nabla^2 w = f$, $\nabla^2 u = w$ at both $O(h^2)$ and $O(h^4)$.

## 4. Balanced stars, outward normals, ghost-node Neumann BCs, and operator-split upwinding

Irregular lake shorelines with narrow inlets and interior islands expose three geometric failure modes: one-sided neighbor clustering, inaccurate boundary normals, and oscillatory upwind advection. `mGFD v0.13.2` addresses each mechanism directly inside the spatial assembly layer.

### Quadrant-balanced neighbor stars

Plain $k$-nearest-neighbor queries near concave bays often cluster all $n_i$ points on one side of $p_i$. `find_neighbors_balanced` splits candidates into four Cartesian quadrants around $p_i$ and picks nodes round-robin until the target count is met and the angular moment matrix satisfies $\kappa(M M^T) < 100$. On boundary nodes, an explicit interior audit ensures nearby interior points enter the star.

### Outward unit normal estimation

`estimate_cloud_normals` computes outward unit normals $\hat{n}_i = (n_x, n_y)$ directly from cloud coordinates without external CAD curves. Outer shorelines (`flag = 1`) and island perimeters (`flag = 2`) are indexed in separate KD-trees so nearby islands never corrupt outer tangents. Along smooth boundary arcs, a local quadratic curve fit refines the PCA tangent to cancel $O(h)$ asymmetric-spacing tilt; at sharp corners and peninsula tips, the estimator switches to the geometric angle bisector. Outward orientation is fixed from the nearest interior node and checked for local coherence along each contour.

### Dirichlet and ghost-node Neumann boundary conditions

On a Dirichlet node $p_i \in \Gamma_D$, the global sparse matrix $K$ enforces $u(p_i) = g_D(p_i)$ through an identity row ($K_{ii} = 1$, $K_{ij} = 0$ for $j \ne i$).

On a Neumann node $p_i \in \Gamma_N$ for any operator with a second-order diffusive or wave term, `apply_ghost_neumann` places one virtual exterior point $p_i^* = p_i + h_i \hat{n}_i$ along the outward normal. Using the same parameter-free row-scaled Taylor SVD solver on the augmented star $\{p_i^*\} \cup \mathcal{S}_i$, it builds local stencils for both the interior PDE operator and the normal derivative:

$$L_0 u(p_i) = g_0 u_i + \sum_{j \in \mathcal{S}_i} g_j u_j + g_* u_*, \qquad \frac{\partial u}{\partial \hat{n}}(p_i) \approx a_0 u_i + \sum_{j \in \mathcal{S}_i} a_j u_j + a_* u_* = g_N(p_i).$$

Solving the second equation for $u_*$ and substituting into the first eliminates the ghost unknown algebraically:

$$L_0 u(p_i) = \left(g_0 - c_i a_0\right) u_i + \sum_{j \in \mathcal{S}_i} \left(g_j - c_i a_j\right) u_j + c_i g_N(p_i), \qquad c_i = \frac{g_*}{a_*}.$$

The global sparse matrix stays $m \times m$ with zero extra unknowns. Every ghost row preserves the exact constant nullspace and is screened for four stability criteria: physical flux signs ($a_* > 0$ and $\operatorname{sign}(\Delta) g_* > 0$), physical diagonal sign, local Lebesgue bound ($\Lambda_i \le 2.5$), and Gershgorin dominance on the Neumann subblock. On rare extreme tips that fail these checks (or when `symmetric=True` is explicitly requested on $O(h^2)$ waves), that individual row falls back to a consistent zero-sum directional flux stencil:

$$\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta x_j = n_x, \qquad \sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta y_j = n_y, \qquad \Gamma_0^{(\hat{n})} = -\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})}.$$

For purely Neumann stationary problems ($\Gamma_D = \emptyset$), shifting $u$ by any constant $c \in \mathbb{R}$ leaves both $L u$ and $\partial u / \partial \hat{n}$ unchanged. `mGFD` removes that one-dimensional nullspace by pinning one reference value, $u(p_0) = 0$, replacing row 0 with an identity equation.

### Operator-split upwinding

In advection-dominated flows where the local Péclet number is large, central first-derivative stencils generate spurious spatial oscillations. Selecting neighbors from the upstream half-plane $\vec{v}(p_i) \cdot (\Delta x_j, \Delta y_j) \le 0$ restores directional causality (Fig. 3).

<figure class="mgfd-figure" markdown="block">
![Upstream half-plane neighbor selection](images/methodology_upwind.png)
<figcaption markdown="span">Fig 3. Upstream neighbor selection relative to the local advection velocity vector.</figcaption>
</figure>

Evaluating second-order diffusion on a strictly one-sided star, however, inflates diffusive truncation error. `assemble_operator_matrix` avoids that trade-off by splitting the spatial operator into two terms:

$$L u = \underbrace{(A u_{xx} + B u_{xy} + C u_{yy} + F u)}_{\text{isotropic balanced star}} + \underbrace{(D u_x + E u_y)}_{\text{upstream upwind star}}.$$

Diffusion, reaction, and boundary rows assemble on the omnidirectional balanced star; first-order advection assembles on the upstream star and adds directly into the same sparse CSR matrix $K$. The split works identically at `spatial_order=2` and `spatial_order=4` without adding artificial viscosity.

## 5. Time integration, $F_3$ wave resolvent filter, and unified block linear systems

Transient accuracy requires matching temporal and spatial orders while keeping the global linear system matrix constant in time. In `v0.13.2`, parabolic problems pair `BDF4` with fourth-order space, and hyperbolic waves pair trapezoidal Newmark stepping with a high-order resolvent velocity filter that removes meshless $k$-NN asymmetry noise.

### Parabolic equations (first order in time)

For parabolic and transport PDEs $\frac{\partial u}{\partial t} = L u + f(x, y, t)$, `mGFD` implements the implicit $\theta$-method (Crank-Nicolson $\theta = 0.5$ by default at `spatial_order=2`) and implicit Backward Differentiation Formulas (`bdf2`, `bdf3`, `bdf4`):

$$\frac{\mathbf{u}^{n+1} - \mathbf{u}^n}{\Delta t} = \theta K \mathbf{u}^{n+1} + (1 - \theta) K \mathbf{u}^n + \mathbf{f}_{\text{eff}}^{n+\theta}, \qquad (I - \beta_p \Delta t \, K) \mathbf{u}^{n} = \sum_{j=1}^{p} c_j \mathbf{u}^{n-j} + \beta_p \Delta t \, \mathbf{f}_{\text{eff}}^{n}.$$

The effective forcing $\mathbf{f}_{\text{eff}}$ folds the ghost-node boundary contribution $+c_i g_N(p_i, t)$ directly into ghost-eliminated Neumann rows. Under `time_scheme="auto"`, fourth-order spatial solves automatically choose `BDF4` ($\beta_4 = 12/25$, $c = [48/25, -36/25, 16/25, -3/25]$) and bootstrap the first three steps with substepped Crank-Nicolson using Lagrange-interpolated boundary and source data. Temporal truncation error then matches $O(h^4)$ space while factoring or building AMG only once per run.

### Hyperbolic equations and the $F_3$ resolvent velocity filter

Consider the damped or undamped wave equation $\frac{\partial^2 u}{\partial t^2} + \eta \frac{\partial u}{\partial t} = c^2 (u_{xx} + u_{yy}) + f(x, y, t)$. On unstructured $k$-NN clouds, roughly `18%` to `24%` of neighbor links are unidirectional ($p_j \in \mathcal{S}_i$ while $p_i \notin \mathcal{S}_j$), so the discrete spatial matrix splits as:

$$K = K_{\text{sym}} + K_{\text{skew}}, \qquad K_{\text{skew}} = \frac{1}{2}(K - K^T) \ne 0.$$

Even when all eigenvalues of $K$ satisfy $\max \operatorname{Re}(\lambda) < 0$, high-frequency grid modes appear as complex conjugate pairs $\lambda = -\mu \pm i \omega$. In a second-order wave equation, their exact semi-discrete growth rate is $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$, which eventually destabilizes long-horizon undamped waves unless grid-scale modes are attenuated.

Time marching uses the exact $(u, v, a)$ Newmark-$\beta$ and Hilber-Hughes-Taylor ($\alpha$, default $\alpha = 0.0$, $\beta = 0.25$, $\gamma = 0.5$):

$$u^{n+1} = u^n + \Delta t \, v^n + \Delta t^2 \left[\left(\frac{1}{2} - \beta\right) a^n + \beta a^{n+1}\right], \qquad v^{n+1} = v^n + \Delta t \left[(1 - \gamma) a^n + \gamma a^{n+1}\right].$$

By default (`symmetric=False`, `wave_filter=True`), each implicit step applies a parameter-free third-order real resolvent velocity filter $F_3$ to $\mathbf{v}^{n+1}$:

$$R = (I - \tau_f K)^{-1}, \qquad \tau_f = \frac{h_{\text{avg}}^2}{c^2}, \qquad F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v},$$

and re-synchronizes acceleration via $\mathbf{a}^{n+1} = K \mathbf{u}^{n+1} - \eta \mathbf{v}^{n+1} + \mathbf{f}_{\text{eff}}^{n+1}$ (with fourth-order boundary time derivatives for boundary velocities at `spatial_order=4`). On any eigenmode with eigenvalue $\lambda$, the exact amplification factor of $F_3$ is:

$$F_3(\lambda) = 1 + \frac{(\tau_f \lambda)^3}{(1 - \tau_f \lambda)^3}.$$

For resolved physical waves ($\tau_f |\lambda| = (k h_{\text{avg}})^2 \ll 1$), one step perturbs the mode by only $O((k h_{\text{avg}})^6)$, so cumulative filter error over $O(1/h)$ time steps stays $O(h^5)$, strictly below both $O(h^2)$ and $O(h^4)$ spatial truncation error. On grid-scale modes ($\tau_f |\lambda| = O(1)$), $|F_3(\lambda)| < 1$ damps asymmetric energy growth at rate $O(c/h)$. The filter matrix $A_f = I_{\text{pde}}(I - \tau_f K) + I_D + I_{\text{fb}} K$ keeps the exact sparsity pattern of $K$ (zero $K^2$ fill-in) and maintains a constant $O(1)$ condition number independent of $N$. On CPU `spsolve` it factors once with SuperLU; on iterative CPU and CUDA backends it converges in a few Jacobi-BiCGSTAB steps without building a second AMG hierarchy.

When strict interior symmetry ($K_{\Omega\Omega} = K_{\Omega\Omega}^T \le 0$) is explicitly requested at second order (`spatial_order=2, symmetric=True`), `mGFD` applies Conservative Laplacian Symmetrization to the positive interior off-diagonals $G_{\Omega\Omega} = \max(0, K_{\Omega\Omega,\text{off}})$ while keeping $100\%$ of interior-to-boundary links $K_{\Omega\Gamma}$ intact:

$$G_{\Omega\Omega,\text{sym}} = \frac{1}{2}(G_{\Omega\Omega} + G_{\Omega\Omega}^T), \qquad D_{ii} = -\sum_{j \in \Omega, j \ne i} (G_{\Omega\Omega,\text{sym}})_{ij} - \sum_{j \in \Gamma} (K_{\Omega\Gamma})_{ij}, \qquad K_{\Omega\Omega} = G_{\Omega\Omega,\text{sym}} + \operatorname{diag}(D).$$

### Automatic CFL step sizing

`estimate_cfl_dt` computes a characteristic spacing $h_{\text{char}} = \max(h_{\min}, 0.25\, h_{\text{avg}})$ and sets the maximum time step from the physical coefficients:

$$\Delta t_{\max} = \text{CFL} \cdot \frac{h_{\text{char}}}{V_{\text{adv}} + \sqrt{\nu}} \quad (\text{order 1}), \qquad \Delta t_{\max} = 0.60 \cdot \text{CFL} \cdot \frac{h_{\text{char}}}{c \sqrt{2}} \quad (\text{order 2}).$$

### Unified time-invariant block linear system

Ordering unknowns into interior nodes $\Omega$, Dirichlet boundary nodes $D$, and Neumann boundary nodes $N$, both parabolic and hyperbolic implicit integrators assemble a single time-invariant block system at $t = 0$:

$$
\begin{pmatrix}
c_{\text{lhs}} I - \beta_\alpha K_{\Omega\Omega} & -\beta_\alpha K_{\Omega D} & -\beta_\alpha K_{\Omega N} \\
0 & I & 0 \\
K_{N\Omega}^{(\hat{n})} & K_{ND}^{(\hat{n})} & K_{NN}^{(\hat{n})}
\end{pmatrix}
\begin{pmatrix}
\mathbf{u}_\Omega^{n+1} \\
\mathbf{u}_D^{n+1} \\
\mathbf{u}_N^{n+1}
\end{pmatrix}
=
\begin{pmatrix}
\mathbf{f}_{\text{int}}^n \\
\mathbf{g}_D(t_{n+1}) \\
\mathbf{g}_N(t_{n+1})
\end{pmatrix}.
$$

For parabolic $\theta$-stepping, $c_{\text{lhs}} = 1$ and $\beta_\alpha = \theta \Delta t$ (or $\beta_p \Delta t$ for `BDFp`). For Newmark/HHT-$\alpha$ waves, $c_{\text{lhs}} = 1 + \gamma \eta \Delta t$ and $\beta_\alpha = \beta (1 + \alpha) \Delta t^2$. On ghost-eliminated Neumann rows, the third block row carries the PDE-eliminated operator $(c_{\text{lhs}} I - \beta_\alpha K_{N\cdot}^{\text{ghost}})$ with $+c_i g_N$ folded into the right-hand side. Because the left-hand matrix never changes across time steps, direct sparse LU factorization or the `NativeAMG` hierarchy is built once at $t = 0$ and reused on every step.

## 6. Meshless $h$-adaptivity, `NativeAMG`, and multilayer interfaces

Uniform refinement wastes nodes on localized peaks and slows direct LU solvers on large 2D clouds. `mGFD` pairs local point-cloud adaptivity with a zero-dependency Algebraic Multigrid preconditioner for CPU and CUDA VRAM.

### Goal-oriented meshless $h$-adaptivity

`Solver.solve_adaptive` runs an iterative solve-estimate-mark-refine cycle directly on the point array $P$:

1. Error estimation (`compute_error_indicator`): computes a nodal indicator $\eta_i$ from local gradient magnitude (`gradient`), discrete Laplacian curvature (`curvature`), hierarchical defect between fourth-order and second-order reconstructions (`residual`), or a physically scaled hybrid (`combined`).
2. Dörfler bulk marking: sorts nodes by decreasing $\eta_i$ and selects the smallest subset $\mathcal{M}$ capturing a fraction $\theta \in (0, 1)$ of the total squared indicator ($\sum_{i \in \mathcal{M}} \eta_i^2 \ge \theta \sum_{i=1}^m \eta_i^2$), followed by 2:1 local gradation closure so spacing transitions smoothly.
3. Zero-leakage node insertion (`refine_cloud`): inserts new interior points at the largest angular-sector Voronoi void centroids around marked nodes. Every candidate undergoes boundary-spacing screening and outward-normal half-plane checks so no point leaks outside concave coastlines or into islands.

### Preconditioned Krylov solvers and `NativeAMG`

Before calling an iterative solver (`cg`, `bicgstab`, `gmres`), `LinearSystemSolver` eliminates Dirichlet identity rows algebraically and sign-normalizes interior rows ($D_s A x = D_s b$) to enforce positive diagonals. `NativeAMG` constructs a multilevel V-cycle via Numba-compiled 3-pass uncoupled greedy aggregation and classifies operator asymmetry automatically through the scale-invariant metric:

$$\alpha_{\text{asym}} = \frac{\|D^{-1} A - (D^{-1} A)^T\|_F}{\|D^{-1} A\|_F}.$$

When $\alpha_{\text{asym}} \le 0.50$ (elliptic, parabolic, hyperbolic, and mixed-Neumann operators), `NativeAMG` builds Smoothed Aggregation (SA-AMG) with damped Jacobi prolongation smoothing. When $\alpha_{\text{asym}} > 0.50$ (strongly non-symmetric upwind advection and singular perturbation), it switches to Unsmoothed Aggregation (UA-AMG, $P = T$, $R = T^T$) to avoid unstable coarse-grid coupling. On CPU, symmetric forward-backward Gauss-Seidel smoothing keeps the preconditioner symmetric for PCG; on CUDA, a VRAM-resident fused damped-Jacobi V-cycle with a direct GPU coarse solve avoids host-device copies at every step and warm-starts each transient step from $\mathbf{u}^n$.

### Discontinuous coefficients (multilayer interfaces)

When diffusivity jumps across an internal material interface ($\nu_1 \ne \nu_2$), flux continuity requires matching normal derivatives across the seam:

$$\nu_1 \frac{\partial u}{\partial \hat{n}}(p_i) = \nu_2 \frac{\partial u}{\partial \hat{n}}(p_i).$$

<figure class="mgfd-figure" markdown="block">
![Ghost node projection across an internal interface](images/methodology_ghost.png)
<figcaption markdown="span">Fig 4. Ghost node projection across an internal material interface for discontinuous coefficients.</figcaption>
</figure>

Ghost nodes projected across the seam along $\hat{n}$ couple real interface nodes on both subdomains directly inside the global sparse matrix, enforcing continuous normal flux across sharp coefficient jumps without background meshing.

Next: inspect all 9 benchmark equations and analytical solutions in [Benchmark Problems (9 PDEs)](methodology/problems.md).
