<div align="center">

# Mathematical Methodology: mGFD v0.13.0

*Meshless Generalized Finite Difference operators, smooth radial kernels, fourth-order reconstruction, adaptivity, and Algebraic Multigrid*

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

where the remainder satisfies $`|R_j| \le \frac{1}{6} M_3 h_i^3`$ and $`h_i = \max_{1 \le j \le n_i} \|p_j - p_i\|_2`$ is the stencil radius. Substituting this expansion into $L_0 u(p_i)$ and equating the coefficients of $u$ and its first five partial derivatives to those of $L u(p_i)$ produces a $5 \times n_i$ consistency system $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ for the neighbor weights $`\boldsymbol{\Gamma} = (\Gamma_1, \dots, \Gamma_{n_i})^T`$:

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

Once $\boldsymbol{\Gamma}$ is computed, the central weight follows directly from the zero-order identity:

$$\Gamma_0 = F(p_i) - \sum_{j=1}^{n_i} \Gamma_j.$$

<div align="center">
  <img src="docs/images/methodology_neighbors.png" alt="Selection of the neighbor nodes" width="400" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 2. Local star neighborhood selected around a central node.</em></sub>
</div>

For the linear system $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ to admit a consistent solution, the $5 \times n_i$ matrix $M$ must have full row rank 5. Geometrically, this means the neighbor nodes cannot be collinear and cannot all lie on a single quadratic curve (circle, ellipse, parabola, hyperbola, or pair of lines) passing through $p_i$. Choosing $n_i > 5$ (typically $n_i = 16$ at second order) makes the system underdetermined and provides angular redundancy on irregular point clouds.

## 2. Dimensionless Scaling, Radial Weight Kernels, and M-Matrix Stability

When node spacing $h_i \ll 1$, powers of $\Delta x_j$ and $\Delta y_j$ span different orders of magnitude and inflate the condition number of $M$. To eliminate scale-dependent ill-conditioning, `mGFD` normalizes local coordinates by the support radius $R = 1.2\,h_i$:

$$\bar{x}_j = \frac{\Delta x_j}{R}, \qquad \bar{y}_j = \frac{\Delta y_j}{R}, \qquad q_j = \frac{\sqrt{\Delta x_j^2 + \Delta y_j^2}}{R} \in (0, 1).$$

The scaled consistency matrix $\bar{M}$ has a bounded condition number independent of physical scale from $h = 10^{-3}$ to $h = 10^3$. Physical stencil weights are recovered after solving by multiplying each derivative slot by $R^{-1}$ or $R^{-2}$.

Because $M \boldsymbol{\Gamma} = \boldsymbol{\beta}$ is underdetermined, infinitely many consistent stencils exist. In the original unweighted mGFD scheme, the Moore-Penrose pseudoinverse $\boldsymbol{\Gamma} = M^+ \boldsymbol{\beta}$ selects the minimum Euclidean-norm solution, assigning comparable influence to near and far neighbors. On irregular clouds, distant neighbors carry much larger $\mathcal{O}(r_j^3)$ Taylor remainders and degrade local accuracy.

Starting in `mGFD v0.13.0`, the underdetermined constraint is solved with a diagonal radial weight matrix $W = \operatorname{diag}(w_1, \dots, w_{n_i})$ normalized so $\max_j w_j = 1$. Writing $\boldsymbol{\Gamma} = W \mathbf{z}$ and minimizing $\|\mathbf{z}\|_2$ subject to $(M W) \mathbf{z} = \boldsymbol{\beta}$ penalizes distant neighbors smoothly while preserving exact polynomial reproduction:

$$\min_{\boldsymbol{\Gamma}} \sum_{j=1}^{n_i} \frac{\Gamma_j^2}{w_j} \quad \text{subject to} \quad M \boldsymbol{\Gamma} = \boldsymbol{\beta}.$$

Six radial weight kernels are available in `mGFD.spatial`:

| Kernel | Formula $w(q)$ for $q = r_j / R \in [0, 1)$ | Smoothness at $q = 1$ |
| :--- | :--- | :--- |
| `unweighted` | $w(q) = 1$ | Constant (original baseline) |
| `inverse_distance` | $w(q) = 1 / (q^2 + 10^{-6})$ | Singular at $q \to 0$, non-zero at $q = 1$ |
| `wendland_c2` | $w(q) = (1 - q)_+^4 (4q + 1)$ | $C^2$ compact support |
| `wendland_c4` | $w(q) = (1 - q)_+^6 (\frac{35}{3} q^2 + 6q + 1)$ | $C^4$ compact support |
| `cubic_spline` | Piecewise cubic B-spline on $[0, 1)$ | $C^2$ compact support |
| `quartic_spline` | $w(q) = (1 - q)_+^3 (3q + 1)$ | $C^2$ compact support |

For positive diffusive and elliptic operators ($A \ge 0$, $C \ge 0$, $B = 0$, $A + C > 0$) at second order, `mGFD` enforces $\Gamma_j \ge 0$ for all $j \ge 1$ via weighted Non-Negative Least Squares (NNLS) whenever a positive solution exists. Non-negative off-diagonal weights imply $\Gamma_0 = F(p_i) - \sum_{j=1}^{n_i} \Gamma_j \le 0$ (for $F \le 0$), so the global sparse matrix satisfies the discrete maximum principle and stays free of spurious interior extrema.

## 3. Fourth-Order Spatial Stencils ($`O(h^4)`$) and Biharmonic Operators

Second-order stencils reproduce polynomials up to degree 2 and converge at rate $\mathcal{O}(h^2)$. Setting `spatial_order=4` extends the local Taylor expansion to degree 4, incorporating all 14 non-constant 2D monomials (2 linear, 3 quadratic, 4 cubic, and 5 quartic):

$$\mathbf{m}(\bar{x}_j, \bar{y}_j) = \left(\bar{x}_j, \bar{y}_j, \tfrac{1}{2}\bar{x}_j^2, \bar{x}_j \bar{y}_j, \tfrac{1}{2}\bar{y}_j^2, \tfrac{1}{6}\bar{x}_j^3, \dots, \tfrac{1}{24}\bar{y}_j^4\right)^T \in \mathbb{R}^{14}.$$

The $14 \times n_i$ scaled consistency system is solved using dimensionless weighted SVD with support radius $R = 1.25\,h_i$ and at least $n_i = 20$ quadrant-balanced neighbors (default $n_i = 25$).

### The Lebesgue Stability Cascade

Near sharp inlets or island tips, a fourth-order star can become geometrically one-sided. High-degree polynomial extrapolation on skewed nodes produces large alternating positive and negative weights, analogous to Runge's phenomenon in 1D interpolation. In a global PDE matrix, even a few such rows can create positive real eigenvalues and destabilize transient integration.

To preserve fourth-order convergence in the interior without risking spectral blow-up near irregular boundaries, `mGFD` evaluates a local Lebesgue stability ratio on every diffusive or elliptic row:

$$\Lambda_i = \frac{1}{|\Gamma_0|} \sum_{j=1}^{n_i} |\Gamma_j|.$$

A row is accepted at order 4 only if $\Gamma_0 < 0$ and $\Lambda_i \le 6.0$. If a boundary-adjacent star violates this condition, the solver drops that individual row to a 9-monomial cubic stencil ($`O(h^3)`$) and, if needed, to the positive M-matrix $`O(h^2)`$ stencil. Interior stars remain fourth order across almost the entire domain, keeping global errors at $\mathcal{O}(h^4)$ while ensuring $`\max \operatorname{Re}(\lambda) < 0`$.

### Direct Fourth-Order Differential Operators

Because the 14-monomial basis explicitly contains the fourth derivatives $u_{xxxx}$, $u_{xxyy}$, and $u_{yyyy}$, `mGFD` accepts 14-term and 15-term operator vectors directly. In particular, the Biharmonic operator $\nabla^4 u + \sigma u = u_{xxxx} + 2 u_{xxyy} + u_{yyyy} + \sigma u$ is assembled directly without auxiliary variables, or solved as a coupled second-order system ($\nabla^2 v = f$, $\nabla^2 u = v$) for simply-supported boundary value problems ($u = g_1$, $\nabla^2 u = g_2$ on $\partial \Omega$).

## 4. Boundary Conditions, Balanced Stars, and Operator-Split Upwinding

### Quadrant-Balanced Stencils

Standard nearest-neighbor queries near concave shorelines often cluster all neighbors on one side of $p_i$. `find_neighbors_balanced` partitions candidate nodes into four Cartesian quadrants around $p_i$ and picks nodes round-robin across quadrants until the minimum neighbor count is met and the angular moment matrix satisfies $\kappa(M M^T) < 100$. For boundary nodes, an explicit interior-coupling audit checks that every boundary star includes nearby interior nodes instead of relying exclusively on adjacent boundary points.

### Dirichlet and Neumann Boundary Conditions

Outward unit normal vectors $\hat{n}_i = (n_x, n_y)$ are estimated directly from the boundary coordinates via local principal component analysis (PCA) oriented away from the interior cloud.

On a Dirichlet boundary node $p_i \in \Gamma_D$, the global sparse matrix $K$ enforces $u(p_i) = g_D(p_i)$ directly through an identity row ($K_{ii} = 1$, $K_{ij} = 0$ for $j \ne i$).

On a Neumann boundary node $p_i \in \Gamma_N$, the normal flux $\frac{\partial u}{\partial \hat{n}}(p_i) = g_N(p_i)$ is approximated by a directional first-order mGFD stencil satisfying

$$\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta x_j = n_x, \qquad \sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} \Delta y_j = n_y, \qquad \Gamma_0^{(\hat{n})} = -\sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})}.$$

The zero-sum property $\Gamma_0^{(\hat{n})} + \sum_{j=1}^{n_i} \Gamma_j^{(\hat{n})} = 0$ guarantees that any constant field has zero discrete normal flux. When assembling Neumann boundary rows, neighboring nodes that also belong to $\Gamma_N$ receive a $1000\times$ distance penalty in the directional weight calculation so that boundary fluxes couple directly into the interior field and never form isolated boundary-to-boundary loops.

When a stationary elliptic problem has purely Neumann boundary conditions ($\Gamma_D = \emptyset$), adding any constant $c \in \mathbb{R}$ to $u$ leaves both $L u$ and $\frac{\partial u}{\partial \hat{n}}$ unchanged. The matrix $K$ therefore has a one-dimensional nullspace spanned by the constant vector $\mathbf{1}$. `mGFD` removes this ambiguity by pinning one reference potential, $u(p_0) = 0$, replacing row 0 with an identity equation so the global system becomes non-singular.

### Operator-Split Upwinding

In advection-dominated transport, central stencils produce spurious spatial oscillations when the cell Péclet number is large. Restricting all candidate neighbors to the upstream half-plane $\vec{v}(p_i) \cdot (\Delta x_j, \Delta y_j) \le 0$ resolves advective causality, as illustrated in Fig. 3.

<div align="center">
  <img src="docs/images/methodology_upwind.png" alt="Upwind neighbor selection" width="420" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 3. Upstream neighbor selection relative to the local velocity vector.</em></sub>
</div>

Discretizing a second-order diffusion term on a strictly one-sided upstream star, however, destroys positive NNLS solvability and inflates diffusive truncation errors. `mGFD v0.13.0` resolves this through **operator-split upwinding** (`assemble_operator_matrix`). The spatial operator is decomposed into two physical pieces:

$$L u = \underbrace{(A u_{xx} + B u_{xy} + C u_{yy} + F u)}_{\text{isotropic balanced star}} + \underbrace{(D u_x + E u_y)}_{\text{upstream upwind star}}.$$

Diffusion, reaction, and boundary rows are discretized on an omnidirectional quadrant-balanced star, while the advective gradient is discretized on the upstream half-plane star and summed into the same sparse matrix $K$. This decomposition works identically at `spatial_order=2` and `spatial_order=4`, eliminating oscillations without adding artificial viscosity.

## 5. Time Integration, Conservative Symmetrization, and Unified Block Systems

### Parabolic Equations (First Order in Time)

For parabolic equations $\frac{\partial u}{\partial t} = L u + f(x, y, t)$, `mGFD` applies the implicit $\theta$-method (default Crank-Nicolson, $\theta = 0.5$):

$$\frac{\mathbf{u}^{n+1} - \mathbf{u}^n}{\Delta t} = \theta K \mathbf{u}^{n+1} + (1 - \theta) K \mathbf{u}^n + \mathbf{f}^{n+\theta}.$$

Because Crank-Nicolson is unconditionally A-stable and second-order accurate in time, the time step scales linearly with characteristic node spacing ($\Delta t \propto h_{\text{char}}$) instead of the restrictive explicit parabolic bound $\Delta t \propto h^2$.

### Hyperbolic Equations and Conservative Symmetrization

For the wave equation $\frac{\partial^2 u}{\partial t^2} = c^2 (u_{xx} + u_{yy}) + f(x, y, t)$, unstructured $k$-nearest-neighbor graphs contain roughly 18% to 24% unidirectional edges ($p_j$ belongs to the star of $p_i$, but $p_i$ does not belong to the star of $p_j$). As a result, the raw spatial matrix $K$ splits into a symmetric part and a non-zero skew-symmetric part:

$$K = K_{\text{sym}} + K_{\text{skew}}, \qquad K_{\text{skew}} = \frac{1}{2}(K - K^T) \ne 0.$$

In an undamped wave equation, $K_{\text{skew}}$ creates a non-zero discrete energy rate $`\frac{dE}{dt} = \mathbf{u}_t^T K_{\text{skew}} \mathbf{u} \ne 0`$. Eigenvalues acquire imaginary parts, and centered time integrators can push amplification roots outside the unit circle.

At second order (`spatial_order=2`), `mGFD` eliminates this instability via **Conservative Laplacian Symmetrization**. Taking the non-negative off-diagonal entries $W = \max(0, K_{\text{off}})$, the symmetrized matrix is built as

$$W_{\text{sym}} = \frac{1}{2}(W + W^T), \qquad D_{ii} = -\sum_{j \ne i} (W_{\text{sym}})_{ij}, \qquad K_{\text{cons}} = W_{\text{sym}} + \operatorname{diag}(D).$$

The matrix $K_{\text{cons}}$ is strictly symmetric negative semi-definite ($`K_{\text{cons}} = K_{\text{cons}}^T \le 0`$), so all eigenvalues are real and non-positive. At fourth order (`spatial_order=4`), outer-ring weights are intentionally signed and cannot be clipped to $W \ge 0$; `mGFD` automatically bypasses edge clipping and relies on the smooth Wendland kernel plus the Lebesgue stability cascade.

Time integration uses the Newmark-β and Hilber-Hughes-Taylor ($\alpha$) family with optional physical damping $\eta u_t$:

$$u^{n+1} = u^n + \Delta t \, v^n + \Delta t^2 \left[\left(\frac{1}{2} - \beta\right) a^n + \beta a^{n+1}\right], \qquad v^{n+1} = v^n + \Delta t \left[(1 - \gamma) a^n + \gamma a^{n+1}\right].$$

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

where $c_{\text{lhs}} = 1$, $\beta_\alpha = \theta \Delta t$ for parabolic $\theta$-stepping, and $c_{\text{lhs}} = 1 + \gamma \eta \Delta t$, $`\beta_\alpha = \beta (1 + \alpha) \Delta t^2`$ for Newmark/HHT-α wave stepping. Because the left-hand side matrix does not change across time steps, direct sparse LU factorization (`spsolve`) or the Algebraic Multigrid hierarchy (`NativeAMG`) is constructed once at $t = 0$ and reused across every time step.

## 6. Meshless $h$-Adaptivity and Algebraic Multigrid (`NativeAMG`)

### Goal-Oriented Meshless $h$-Adaptivity

Solutions with sharp localized peaks or steep internal layers waste degrees of freedom under uniform refinement. `Solver.solve_adaptive` executes an iterative solve-estimate-mark-refine loop directly on the point cloud:

1. **Error Estimation (`compute_error_indicator`):** Evaluates a nodal indicator $\eta_i$ using local gradient magnitude (`gradient`), discrete Laplacian curvature (`curvature`), hierarchical defect between fourth-order and second-order reconstructions (`residual`), or a physically scaled combination (`combined`).
2. **Dörfler Bulk Marking:** Sorts nodes by decreasing $\eta_i$ and marks the minimal subset $\mathcal{M}$ capturing a prescribed fraction $\theta \in (0, 1)$ of the total squared error ($\sum_{i \in \mathcal{M}} \eta_i^2 \ge \theta \sum_{i=1}^m \eta_i^2$), followed by 2:1 local gradation closure so adjacent spacings never jump abruptly.
3. **Zero-Leakage Node Insertion (`refine_cloud`):** Inserts new interior nodes at the largest angular-sector Voronoi void centroids around each marked node. Candidate insertions are screened against local boundary spacing ratios and outward-normal half-plane tests so no node can leak outside non-convex coastlines or inside islands.

### Preconditioned Krylov Solvers and `NativeAMG`

Direct sparse LU factorization scales superlinearly in memory and time on large 2D clouds, especially at `spatial_order=4` where each row has ~25 non-zeros. `mGFD v0.13.0` includes preconditioned Krylov solvers (`cg`, `bicgstab`, `gmres`) with `jacobi`, `ilu`, and Algebraic Multigrid (`amg`) preconditioners on both CPU and CUDA GPU.

Inside `LinearSystemSolver`, Dirichlet identity rows are eliminated algebraically before iteration, and every remaining interior row is sign-normalized ($D_s A x = D_s b$) to maintain a positive diagonal. `NativeAMG` builds a multilevel V-cycle hierarchy using Numba-compiled 3-pass uncoupled greedy aggregation. To classify operator symmetry automatically across all PDE classes, `NativeAMG` measures the scale-invariant diagonal-normalized asymmetry:

$$\alpha_{\text{asym}} = \frac{\|D^{-1} A - (D^{-1} A)^T\|_F}{\|D^{-1} A\|_F}.$$

When $\alpha_{\text{asym}} \le 0.50$ (symmetric elliptic, parabolic, hyperbolic, and mixed-Neumann operators), `NativeAMG` uses **Smoothed Aggregation (SA-AMG)** with damped Jacobi prolongation smoothing. When $\alpha_{\text{asym}} > 0.50$ (strongly non-symmetric upwind advection and singular perturbation), it switches to **Unsmoothed Aggregation (UA-AMG)** ($P = T$, $R = T^T$) to avoid unstable coarse-grid coupling. On CPU, symmetric forward/backward Gauss-Seidel smoothing preserves preconditioner symmetry for PCG; on CUDA, a VRAM-resident fused damped-Jacobi V-cycle with a direct GPU coarse solve avoids host-device transfers at every time step and warm-starts each transient solve from $\mathbf{u}^n$.

## 7. Discontinuous Coefficients (Multilayer Interfaces)

In layered physical media where diffusivity jumps across an internal interface ($\nu_1 \ne \nu_2$), flux continuity requires matching normal derivatives across the boundary:

$$\nu_1 \frac{\partial u}{\partial \hat{n}}(p_i) = \nu_2 \frac{\partial u}{\partial \hat{n}}(p_i).$$

<div align="center">
  <img src="docs/images/methodology_ghost.png" alt="Ghost node selection" width="380" style="background-color: #ffffff; padding: 10px; border-radius: 8px; margin: 15px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.08);">
  <br/>
  <sub><em>Fig 4. Ghost node projection across an internal material interface.</em></sub>
</div>

To enforce this condition without background meshing, ghost nodes are projected across the interface along the normal vector $\hat{n}$. Standard mGFD directional stencils on both sides couple real interface nodes and projected ghost values directly inside the global sparse system, preserving continuous normal flux across sharp coefficient jumps.
