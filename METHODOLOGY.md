<div align="center">

# Mathematical Methodology: mGFD v0.13.3

*Meshless Generalized Finite Difference operators, fourth-order reconstruction, adaptivity, and Algebraic Multigrid*

</div>

The meshless Generalized Finite Difference (mGFD) method discretizes linear partial differential equations directly on an unstructured cloud of points $P = \{p_i = (x_i, y_i)\}_{i=1}^m$ without constructing a polygonal mesh. Each node carries a single global index $i \in \{1, \dots, m\}$. Local differential operators are assembled on star neighborhoods computed from spatial KD-trees, yielding sparse linear systems that work identically on CPU and CUDA GPU hardware.

## 1. General Second-Order Operator and Local Consistency

Consider a general second-order linear partial differential operator $L$ acting on a smooth scalar field $u(x, y)$:

$$L u = A u_{xx} + B u_{xy} + C u_{yy} + D u_x + E u_y + F u,$$

where $A, B, C$ govern diffusion or wave dispersion, $D, E$ represent advective transport velocity, and $F$ is a linear reaction coefficient.

<div align="center">
  <img src="docs/images/methodology_nodes.png" alt="Arbitrary distribution of nodes" width="400" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 1. Arbitrary unstructured distribution of nodes in a two-dimensional domain.</em></sub>
</div>

Around a central node $p_i = (x_i, y_i)$, select a local star of $n_i$ neighboring nodes $\{p_j = (x_j, y_j)\}_{j=1}^{n_i}$ with relative displacements

$$\Delta x_j = x_j - x_i, \qquad \Delta y_j = y_j - y_i \qquad (j = 1, \dots, n_i).$$

The discrete operator $L_0$ approximates $L u(p_i)$ as a linear combination of nodal values in the star:

$$L_0 u(p_i) = \Gamma_0 u(p_i) + \sum_{j=1}^{n_i} \Gamma_j u(p_j).$$

For a function $u \in C^3(\bar{\Omega})$ with third partial derivatives locally bounded by $M_3 = \max_{|\alpha|=3} |D^\alpha u|$, expanding $u(p_j)$ in a Taylor series around $p_i$ gives

$$u(p_j) = u(p_i) + \Delta x_j u_x(p_i) + \Delta y_j u_y(p_i) + \frac{\Delta x_j^2}{2} u_{xx}(p_i) + \Delta x_j \Delta y_j u_{xy}(p_i) + \frac{\Delta y_j^2}{2} u_{yy}(p_i) + R_j,$$

where the remainder satisfies $`|R_j| \le \frac{1}{6} M_3 h_i^3`$ and $`h_i = \max_{1 \le j \le n_i} \|p_j - p_i\|_2`$ is the stencil radius. Substituting this expansion into $L_0 u(p_i)$ and equating the coefficients of $u$ and its first five partial derivatives to those of $L u(p_i)$ produces a $5 \times n_i$ consistency system $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ for the neighbor coefficients $`\boldsymbol{\Gamma} = (\Gamma_1, \dots, \Gamma_{n_i})^T`$:

```math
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
```

Once $\boldsymbol{\Gamma}$ is computed, the central coefficient follows directly from the zero-order identity:

$$\Gamma_0 = F(p_i) - \sum_{j=1}^{n_i} \Gamma_j.$$

<div align="center">
  <img src="docs/images/methodology_neighbors.png" alt="Selection of the neighbor nodes" width="400" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 2. Local star neighborhood selected around a central node.</em></sub>
</div>

For the linear system $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ to admit an exact solution, the target vector must be compatible with the column space of $M$ ($\boldsymbol{\beta} \in \operatorname{col}(M)$). Full row rank 5 is sufficient for any quadratic operator, but specific compatible targets remain exact at lower rank (for example, an eight-point coordinate cross has zero $xy$ moment row and rank 4, yet still reproduces the Laplacian target on $x^2 + y^2$). Choosing $n_i > 5$ (typically $n_i = 16$ at second order) makes the system underdetermined and provides angular redundancy on irregular point clouds.

## 2. Dimensionless Row Scaling and Moore-Penrose Pseudoinverse

When node spacing $h_i \ll 1$, powers of $\Delta x_j$ and $\Delta y_j$ span different orders of magnitude and inflate the condition number of $M$. To avoid scale-dependent ill-conditioning, `mGFD` normalizes neighbor offsets by $r_{\max} = \max_{1 \le j \le n_i} \|p_j - p_i\|_2$:

$$\hat{x}_j = \frac{\Delta x_j}{r_{\max}}, \qquad \hat{y}_j = \frac{\Delta y_j}{r_{\max}}.$$

Writing the consistency equations in dimensionless coordinates produces the row-scaled system $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$, where each derivative entry in $\boldsymbol{\beta}$ is scaled by $r_{\max}^{-1}$ (first derivatives) or $r_{\max}^{-2}$ (second derivatives). The scaled matrix $\hat{M}$ has a bounded condition number independent of physical scale across arbitrary domain dimensions.

Because $\hat{M} \boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}$ is underdetermined for $n_i > 5$, `mGFD` computes the unique minimum Euclidean-norm solution directly through the Moore-Penrose SVD pseudoinverse:

$$\boldsymbol{\Gamma} = \hat{M}^+ \hat{\boldsymbol{\beta}} = \arg\min_{\hat{M}\boldsymbol{\Gamma} = \hat{\boldsymbol{\beta}}} \|\boldsymbol{\Gamma}\|_2.$$

This direct, parameter-free formulation requires no user-tuned shape parameters, keeps stencil assembly fast, and reproduces quadratic polynomials (at `spatial_order=2`) and quartic polynomials (on rows that remain at degree 4 with compatible moments) to machine precision across general elliptic, parabolic, hyperbolic, and mixed-derivative operators.

## 3. Fourth-Order Spatial Stencils ($`O(h^4)`$) and Biharmonic Operators

Second-order stencils reproduce polynomials up to degree 2. Setting `spatial_order=4` extends the local Taylor expansion to degree 4, incorporating all 14 non-constant 2D monomials (2 linear, 3 quadratic, 4 cubic, and 5 quartic):

$$\mathbf{m}(\hat{x}_j, \hat{y}_j) = \left(\hat{x}_j, \hat{y}_j, \tfrac{1}{2}\hat{x}_j^2, \hat{x}_j \hat{y}_j, \tfrac{1}{2}\hat{y}_j^2, \tfrac{1}{6}\hat{x}_j^3, \dots, \tfrac{1}{24}\hat{y}_j^4\right)^T \in \mathbb{R}^{14}.$$

The $14 \times n_i$ row-scaled consistency system is solved via the same Moore-Penrose SVD pseudoinverse (scaling $k$-th derivatives by $r_{\max}^{-k}$) with at least $n_i = 20$ quadrant-balanced neighbors (default $n_i = 25$).

### The Lebesgue Stability Cascade

Near sharp inlets or island tips, a fourth-order star can become geometrically one-sided. High-degree extrapolation on skewed nodes produces large alternating stencil coefficients, analogous to Runge's phenomenon in 1D interpolation. Even a few such rows can create positive real eigenvalues in the global matrix.

To preserve fourth-order convergence in the interior without risking spectral blow-up near irregular boundaries, `mGFD` evaluates a local Lebesgue stability ratio on every diffusive or elliptic row:

$$\Lambda_i = \frac{1}{|\Gamma_0|} \sum_{j=1}^{n_i} |\Gamma_j|.$$

A candidate row stays at order 4 on positive-elliptic operators only when $\Gamma_0 < 0$ and $\Lambda_i \le 6.0$ (or $\Lambda_i \le 1.5$ near non-ghost algebraic Neumann rows). If a candidate violates those checks, the solver drops that row to a 9-monomial cubic stencil and, when no third- or fourth-derivative terms appear, to an unguarded degree-2 SVD fallback so no interior row is dropped. Most interior stars remain at degree 4, though a few final rows near concave boundaries can still exceed the candidate ratio or have nonnegative diagonals after fallback.

### Direct Fourth-Order Differential Operators

Because the 14-monomial basis explicitly contains the fourth derivatives $u_{xxxx}$, $u_{xxyy}$, and $u_{yyyy}$, `mGFD` accepts 14-term and 15-term operator vectors directly. In particular, the Biharmonic operator $\nabla^4 u + \sigma u = u_{xxxx} + 2 u_{xxyy} + u_{yyyy} + \sigma u$ is assembled directly without auxiliary variables, or solved as a coupled second-order system ($\nabla^2 v = f$, $\nabla^2 u = v$) for simply-supported boundary value problems ($u = g_1$, $\nabla^2 u = g_2$ on $\partial \Omega$).

## 4. Boundary Conditions, Balanced Stars, and Operator-Split Upwinding

### Quadrant-Balanced Stencils

Standard nearest-neighbor queries near concave shorelines often cluster all neighbors on one side of $p_i$. `find_neighbors_balanced` partitions candidate nodes into four Cartesian quadrants around $p_i$ and picks nodes round-robin across quadrants until the minimum neighbor count is met and the angular moment matrix satisfies $\kappa(M M^T) < 100$. For boundary nodes, an explicit interior-coupling audit verifies that every boundary star includes nearby interior points alongside adjacent boundary nodes.

### Dirichlet and Ghost-Node Neumann Boundary Conditions

Outward unit normal vectors $\hat{n}_i = (n_x, n_y)$ are estimated directly from boundary coordinates with separate KD-trees for outer (`flag = 1`) and island (`flag = 2`) contours. Smooth segments refine the local PCA tangent via a local quadratic curve fit to remove $O(h)$ asymmetric-spacing tilt, sharp corners and narrow peninsula tips switch to the angle-bisector direction, and outward sign orientation uses the nearest interior node plus a local curve-coherence check.

On a Dirichlet boundary node $p_i \in \Gamma_D$, the global sparse matrix $K$ enforces $u(p_i) = g_D(p_i)$ directly through an identity row ($K_{ii} = 1$, $K_{ij} = 0$ for $j \ne i$).

On a Neumann boundary node $p_i \in \Gamma_N$ for any operator with a second-order diffusive term, `apply_ghost_neumann` introduces a virtual exterior ghost node $p_i^* = p_i + h_i \hat{n}_i$ and discretizes both the PDE operator $L u(p_i)$ and the outward normal derivative $\frac{\partial u}{\partial \hat{n}}(p_i) = g_N(p_i)$ on the augmented star $\{p_i^*\} \cup \mathcal{S}_i$ using the same parameter-free row-scaled Taylor SVD solver used in the interior:

$$L_0 u(p_i) = g_0 u_i + \sum_{j \in \mathcal{S}_i} g_j u_j + g_* u_*, \qquad \frac{\partial u}{\partial \hat{n}}(p_i) \approx a_0 u_i + \sum_{j \in \mathcal{S}_i} a_j u_j + a_* u_* = g_N(p_i).$$

Eliminating $u_*$ algebraically yields an $m \times m$ boundary PDE row with zero extra degrees of freedom:

$$L_0 u(p_i) = \left(g_0 - c_i a_0\right) u_i + \sum_{j \in \mathcal{S}_i} \left(g_j - c_i a_j\right) u_j + c_i g_N(p_i), \qquad c_i = \frac{g_*}{a_*}.$$

Each ghost row preserves the exact constant nullspace and is verified for physical flux signs ($a_* > 0$ and $\operatorname{sign}(\Delta) g_* > 0$), physical diagonal sign, Lebesgue ratio ($\Lambda_i \le 2.5$), and Gershgorin dominance on the Neumann subblock. On rare extreme tips that cannot satisfy those bounds, and when optional conservative symmetrization (`symmetric=True`) is enabled on $O(h^2)$ waves, the row keeps a consistent directional algebraic flux stencil:

$$\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta x_j = n_x, \qquad \sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta y_j = n_y, \qquad \Gamma_0^{(\hat{n})} = -\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})}.$$

On a stationary elliptic problem with purely Neumann boundary conditions ($\Gamma_D = \emptyset$), `apply_pure_neumann_gauge` calls `has_constant_nullspace` before pinning $u(p_0) = 0$. Pinning runs only when no nonzero zero-order reaction term removes the constant nullspace and the constant-vector residual $\|K\mathbf{1}\|_\infty$ is negligible; reaction-damped systems such as $\Delta u - u = -1$ stay unpinned. When a pin is applied, `SolverResult` separates the pinned solve status (`converged`) from discrete compatibility (`compatible`, evaluated on the original unpinned residual).

### Operator-Split Upwinding

In advection-dominated transport, central stencils produce spurious spatial oscillations when the cell Péclet number is large. Selecting neighbors strictly inside the upstream half-plane $\vec{v}(p_i) \cdot (\Delta x_j, \Delta y_j) \le 0$ restores directional causality (Fig. 3).

<div align="center">
  <img src="docs/images/methodology_upwind.png" alt="Upwind neighbor selection" width="420" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 3. Upstream neighbor selection relative to the local velocity vector.</em></sub>
</div>

Discretizing a second-order diffusion term on a strictly one-sided upstream star, however, inflates diffusive truncation errors and weakens angular conditioning. `mGFD` resolves this through **operator-split upwinding** (`assemble_operator_matrix`). The spatial operator is decomposed into two physical pieces:

$$L u = \underbrace{(A u_{xx} + B u_{xy} + C u_{yy} + F u)}_{\text{isotropic balanced star}} + \underbrace{(D u_x + E u_y)}_{\text{upstream upwind star}}.$$

Diffusion, reaction, and boundary rows are discretized on an omnidirectional quadrant-balanced star, while the advective gradient is discretized on the upstream half-plane star and summed into the same sparse matrix $K$. This decomposition works identically at `spatial_order=2` and `spatial_order=4`, eliminating oscillations without adding artificial viscosity.

## 5. Time Integration, Resolvent Wave Filtering, and Unified Block Systems

### Parabolic Equations (First Order in Time)

For parabolic equations $\frac{\partial u}{\partial t} = L u + f(x, y, t)$, `mGFD` supports the implicit $\theta$-method (default Crank-Nicolson, $\theta = 0.5$, for `spatial_order=2`) as well as implicit Backward Differentiation Formulas (`bdf2`, `bdf3`, `bdf4`):

$$\frac{\mathbf{u}^{n+1} - \mathbf{u}^n}{\Delta t} = \theta K \mathbf{u}^{n+1} + (1 - \theta) K \mathbf{u}^n + \mathbf{f}_{\text{eff}}^{n+\theta}, \qquad (I - \beta_p \Delta t \, K) \mathbf{u}^{n} = \sum_{j=1}^{p} c_j \mathbf{u}^{n-j} + \beta_p \Delta t \, \mathbf{f}_{\text{eff}}^{n},$$

where $\mathbf{f}_{\text{eff}}$ folds the ghost-node Neumann forcing $+c_i g_N(p_i, t)$ directly into ghost-eliminated boundary rows. Under `time_scheme="auto"`, fourth-order spatial solves automatically select `BDF4` (bootstrapped over the first three steps via substepped Crank-Nicolson with Lagrange-interpolated boundary and source data) so temporal truncation error matches $O(h^4)$ spatial accuracy while keeping a single fixed system matrix per simulation.

### Hyperbolic Equations, Resolvent Velocity Filtering, and Optional Symmetrization

For the wave equation $\frac{\partial^2 u}{\partial t^2} + \eta \frac{\partial u}{\partial t} = c^2 (u_{xx} + u_{yy}) + f(x, y, t)$, unstructured $k$-nearest-neighbor graphs contain roughly 18% to 24% unidirectional edges ($p_j$ belongs to the star of $p_i$, but $p_i$ does not belong to the star of $p_j$). As a result, the raw spatial matrix $K$ splits into a symmetric part and a non-zero skew-symmetric part:

$$K = K_{\text{sym}} + K_{\text{skew}}, \qquad K_{\text{skew}} = \frac{1}{2}(K - K^T) \ne 0.$$

Even when every eigenvalue of $K$ lies in the open left half-plane ($\max \operatorname{Re}(\lambda) < 0$), high-frequency grid modes appear as complex conjugate pairs $\lambda = -\mu \pm i \omega$. Their exact semi-discrete growth rate is $\operatorname{Re}(\sqrt{\lambda}) \approx |\omega| / (2\sqrt{\mu}) \propto c/h > 0$. Without high-frequency damping, undamped wave runs eventually grow unstable.

Time integration uses the exact $(u, v, a)$ Newmark-$\beta$ and Hilber-Hughes-Taylor ($\alpha$, default $\alpha = 0.0$, default $\beta = 0.25$ for `order=2`) family:

$$u^{n+1} = u^n + \Delta t \, v^n + \Delta t^2 \left[\left(\frac{1}{2} - \beta\right) a^n + \beta a^{n+1}\right], \qquad v^{n+1} = v^n + \Delta t \left[(1 - \gamma) a^n + \gamma a^{n+1}\right].$$

To suppress high-frequency meshless asymmetry without clipping stencil coefficients or losing spatial order, implicit hyperbolic solves default to `symmetric=False` and apply a parameter-free **third-order real resolvent velocity filter** (`wave_filter=True`) after each step:

$$R = (I - \tau_f K)^{-1}, \qquad \tau_f = \frac{h_{\text{avg}}^2}{c^2}, \qquad F_3(\mathbf{v}) = 3 R \mathbf{v} - 3 R^2 \mathbf{v} + R^3 \mathbf{v},$$

followed by re-synchronizing acceleration via $\mathbf{a}^{n+1} = K \mathbf{u}^{n+1} - \eta \mathbf{v}^{n+1} + \mathbf{f}_{\text{eff}}^{n+1}$ (with fourth-order boundary time derivatives for boundary velocities at `spatial_order=4`). On an eigenmode with eigenvalue $\lambda$, the filter response is

$$F_3(\lambda) = 1 + \frac{(\tau_f \lambda)^3}{(1 - \tau_f \lambda)^3}.$$

For resolved physical waves ($\tau_f |\lambda| = (k h_{\text{avg}})^2 \ll 1$), $F_3(\lambda) = 1 - O((k h_{\text{avg}})^6)$ per step, so cumulative global filter error over $O(1/h)$ steps is $O(h^5)$, strictly below both $O(h^2)$ and $O(h^4)$ spatial truncation error. On grid-scale modes ($\tau_f |\lambda| = O(1)$), $|F_3(\lambda)| < 1$ damps asymmetric energy growth at rate $O(c/h)$. The filter operator $A_f = I_{\text{pde}}(I - \tau_f K) + I_D + I_{\text{fb}} K$ shares the sparsity pattern of $K$ (no $K^2$ fill-in) and has a constant $O(1)$ condition number independent of $N$; on CPU `spsolve` it is pre-factorized once via SuperLU, on iterative CPU backends it uses pre-allocated Numba/SciPy Krylov workspaces, and on CUDA it runs through a captured 4-iteration CUDA Graph Jacobi-BiCGSTAB kernel without building a second AMG hierarchy.

At second order (`spatial_order=2, symmetric=True`), `mGFD` also supports **Conservative Laplacian Symmetrization**. Symmetrizing the positive off-diagonal entries of the interior-interior block $G_{\Omega\Omega} = \max(0, K_{\Omega\Omega,\text{off}})$ while preserving 100% of the interior-to-boundary coupling $K_{\Omega\Gamma}$ gives:

$$G_{\Omega\Omega,\text{sym}} = \frac{1}{2}(G_{\Omega\Omega} + G_{\Omega\Omega}^T), \qquad D_{ii} = -\sum_{j \in \Omega, j \ne i} (G_{\Omega\Omega,\text{sym}})_{ij} - \sum_{j \in \Gamma} (K_{\Omega\Gamma})_{ij}, \qquad K_{\Omega\Omega} = G_{\Omega\Omega,\text{sym}} + \operatorname{diag}(D),$$

making $K_{\Omega\Omega} = K_{\Omega\Omega}^T \le 0$ strictly real and negative semi-definite without requiring `wave_filter`.

Automatic time-step selection uses `estimate_cfl_dt` based on the characteristic spacing $h_{\text{char}} = \max(h_{\text{min}}, 0.25\,h_{\text{avg}})$:

$$\Delta t_{\max} = \text{CFL} \cdot \frac{h_{\text{char}}}{V_{\text{adv}} + \sqrt{\nu}} \quad (\text{order 1}), \qquad \Delta t_{\max} = 0.60 \cdot \text{CFL} \cdot \frac{h_{\text{char}}}{c \sqrt{2}} \quad (\text{order 2}).$$

### Unified Time-Invariant Block Linear System

Ordering nodes into interior degrees of freedom $\Omega$, Dirichlet boundary nodes $D$, and Neumann boundary nodes $N$, both parabolic and hyperbolic implicit schemes assemble a single time-invariant block linear system at $t = 0$:

```math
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
\end{pmatrix},
```

where $c_{\text{lhs}} = 1$, $\beta_\alpha = \theta \Delta t$ for parabolic $\theta$-stepping, and $c_{\text{lhs}} = 1 + \gamma \eta \Delta t$, $`\beta_\alpha = \beta (1 + \alpha) \Delta t^2`$ for Newmark/HHT-α wave stepping. The left-hand side matrix is constant in time. Direct LU (`spsolve`) or the `NativeAMG` hierarchy therefore builds once at $t = 0$ and is reused across every step.

## 6. Meshless $h$-Adaptivity and Algebraic Multigrid (`NativeAMG`)

### Goal-Oriented Meshless $h$-Adaptivity

Solutions with sharp localized peaks or steep internal layers waste degrees of freedom under uniform refinement. `Solver.solve_adaptive` executes an iterative solve-estimate-mark-refine loop directly on the point cloud:

1. Error estimation (`compute_error_indicator`): evaluates a nodal indicator $\eta_i$ using local gradient magnitude (`gradient`), discrete Laplacian curvature (`curvature`), hierarchical defect between fourth-order and second-order reconstructions (`residual`), or a physically scaled combination (`combined`).
2. Dörfler bulk marking: sorts nodes by decreasing $\eta_i$ and marks the minimal subset $\mathcal{M}$ capturing a prescribed fraction $\theta \in (0, 1)$ of the total squared error ($\sum_{i \in \mathcal{M}} \eta_i^2 \ge \theta \sum_{i=1}^m \eta_i^2$), followed by 2:1 local gradation closure so adjacent spacings never jump abruptly.
3. Zero-leakage node insertion (`refine_cloud`): inserts new interior nodes at the largest angular-sector Voronoi void centroids around each marked node. Candidate insertions are screened against local boundary spacing ratios and outward-normal half-plane tests so no node can leak outside non-convex coastlines or inside islands.

### Preconditioned Krylov Solvers and `NativeAMG`

Direct sparse LU factorization scales superlinearly in memory and time on large 2D clouds, especially at `spatial_order=4` where each row has ~25 non-zeros. `mGFD` pairs Krylov solvers (`cg`, `bicgstab`, `gmres`) with `jacobi`, `ilu`, and `amg` on CPU and CUDA.

Inside `LinearSystemSolver`, Dirichlet identity rows are eliminated algebraically before iteration, and every remaining interior row is sign-normalized ($D_s A x = D_s b$) to maintain a positive diagonal. `NativeAMG` builds a multilevel V-cycle hierarchy using Numba-compiled 3-pass uncoupled greedy aggregation. To classify operator symmetry automatically across all PDE classes, `NativeAMG` measures the scale-invariant diagonal-normalized asymmetry:

$$\alpha_{\text{asym}} = \frac{\|D^{-1} A - (D^{-1} A)^T\|_F}{\|D^{-1} A\|_F}.$$

When $\alpha_{\text{asym}} \le 0.50$ (symmetric elliptic, parabolic, hyperbolic, and mixed-Neumann operators), `NativeAMG` uses **Smoothed Aggregation (SA-AMG)** with damped Jacobi prolongation smoothing. When $\alpha_{\text{asym}} > 0.50$ (strongly non-symmetric upwind advection and singular perturbation), it switches to **Unsmoothed Aggregation (UA-AMG)** ($P = T$, $R = T^T$) to avoid unstable coarse-grid coupling. On CPU, symmetric forward/backward Gauss-Seidel smoothing (upgraded automatically to deterministic Hybrid Block-Parallel Symmetric Gauss-Seidel when `nnz >= 450,000` and block locality is at least `0.80`) paired with a pure-Numba dense LU coarse solver preserves preconditioner symmetry for PCG with zero OpenMP/OpenBLAS contention; on CUDA, a VRAM-resident CUDA Graph V-cycle built from native CUDA C kernels eliminates host-device transfers and launch overhead at every time step while warm-starting each transient solve from $\mathbf{u}^n$.

## 7. Discontinuous Coefficients (Multilayer Interfaces)

In layered physical media where diffusivity jumps across an internal interface ($\nu_1 \ne \nu_2$), flux continuity requires matching normal derivatives across the boundary:

$$\nu_1 \frac{\partial u}{\partial \hat{n}}(p_i) = \nu_2 \frac{\partial u}{\partial \hat{n}}(p_i).$$

<div align="center">
  <img src="docs/images/methodology_ghost.png" alt="Ghost node selection" width="380" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 4. Ghost node projection across an internal material interface.</em></sub>
</div>

To enforce this condition without background meshing, ghost nodes are projected across the interface along the normal vector $\hat{n}$. Standard mGFD directional stencils on both sides couple real interface nodes and projected ghost values directly inside the global sparse system, preserving continuous normal flux across sharp coefficient jumps.
