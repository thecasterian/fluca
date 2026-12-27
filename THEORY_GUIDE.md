# Theory Guide

This document presents the theoretical foundations and numerical methods implemented in Fluca. It is intended for researchers and developers seeking to understand the mathematical formulation and numerical algorithms underlying the software.

## Table of Contents

- [Governing Equations](#governing-equations)
- [Grid System](#grid-system)
- [Temporal Discretization](#temporal-discretization)
- [Spatial Discretization](#spatial-discretization)
- [Immersed Boundary Method](#immersed-boundary-method)
- [Segregated Solvers](#segregated-solvers)

## Governing Equations

Fluca is designed to simulate unsteady incompressible viscous flow. Assuming constant density $\rho$, the governing equations consist of the continuity equation (mass conservation) and the Navier-Stokes equations (momentum conservation):

```math
\frac{\partial u_i}{\partial x_i} = 0 \tag{1}
```

```math
\frac{\partial u_i}{\partial t} + \frac{\partial}{\partial x_j} u_i u_j = -\frac{1}{\rho} \frac{\partial p}{\partial x_i} + \frac{\partial}{\partial x_j} \left( \nu \frac{\partial u_i}{\partial x_j} \right) \tag{2}
```

## Grid System

Fluca employs a non-staggered (collocated) grid system, in which all variables, including velocity components and pressure, are stored at cell centers. This arrangement offers several advantages over staggered grids: simplified implementation, more straightforward treatment of boundary conditions, and improved suitability for unstructured or hybrid grids. The collocated arrangement also facilitates extension to three-dimensional domains and complex geometries.

However, collocated grids are susceptible to the checkerboard (odd-even decoupling) instability, which manifests as spurious pressure oscillations in the solution. This phenomenon arises because the pressure gradient at a cell center, computed from neighboring cell-center pressures, is decoupled from the pressure at that cell itself, permitting non-physical pressure modes to persist. To address this issue, Fluca introduces a staggered face-normal velocity component that provides the necessary coupling between the pressure and velocity fields.

The face-normal velocity $U$ is defined as

```math
U = \mathbf{u}_\text{face} \cdot \mathbf{n}
```

where $\mathbf{u}_\text{face}$ denotes the velocity vector evaluated at the face center and $\mathbf{n}$ is the unit outward normal vector of the face. Since each face admits two possible normal directions, a consistent convention must be established. On Cartesian grids, Fluca adopts the convention that the face normal vector is oriented in the positive direction of the coordinate axis perpendicular to the face.

The face velocity is not obtained by simple linear interpolation from neighboring cell centers; rather, it is computed using the Rhie-Chow interpolation scheme, which incorporates a pressure-gradient correction term. This correction establishes proper coupling between the pressure and velocity fields, thereby suppressing the checkerboard instability while preserving the advantages of the collocated grid. The details of this interpolation are presented in the temporal discretization section.

## Temporal Discretization

### Navier-Stokes Equation

Fluca employs a second-order accurate time advancement scheme based on the method of Kim & Choi [1]. Second-order temporal accuracy is essential for minimizing numerical dissipation and dispersion errors, which is particularly important for resolving unsteady flow phenomena such as vortex shedding and transition to turbulence. The scheme is unconditionally stable and accommodates both explicit and implicit treatment of different terms.

The discretization begins by applying the Crank-Nicolson scheme to both the convective and viscous terms of the Navier-Stokes equation (2):

```math
\frac{u_i^{n+1} - u_i^n}{\Delta t} + \frac{1}{2} \frac{\partial}{\partial x_j} (u_i^{n+1} u_j^{n+1} + u_i^n u_j^n) = -\frac{1}{\rho} \frac{\partial p^{n+1/2}}{\partial x_i} + \frac{1}{2} \frac{\partial}{\partial x_j} \left( \nu^{n+1} \frac{\partial u_i^{n+1}}{\partial x_j} + \nu^n \frac{\partial u_i^n}{\partial x_j} \right) \tag{3}
```

Here, the pressure is evaluated at the half time step $n+1/2$, consistent with the time-centered nature of the scheme. The product $u_i^{n+1} u_j^{n+1}$ in the convective term introduces strong nonlinearity. To circumvent this difficulty, the convective term is linearized as follows:

```math
u_i^{n+1} u_j^{n+1} + u_i^n u_j^n = u_i^{n+1} u_j^n + u_i^n u_j^{n+1} + O(\Delta t^2) \tag{4}
```

This linearization preserves second-order accuracy in $\Delta t$. The linearized form permits direct solution without inner iterations when viscosity is constant. The resulting fully implicit time advancement scheme is:

```math
\frac{u^{n+1} - u^n}{\Delta t} + \frac{1}{2} \frac{\partial}{\partial x_j} (u_i^{n+1} u_j^n + u_i^n u_j^{n+1}) = -\frac{1}{\rho} \frac{\partial p^{n+1/2}}{\partial x_i} + \frac{1}{2} \frac{\partial}{\partial x_j} \left( \nu^{n+1} \frac{\partial u_i^{n+1}}{\partial x_j} + \nu^n \frac{\partial u_i^n}{\partial x_j} \right) \tag{5}
```

Rearranging to isolate known quantities from unknowns yields:

```math
u_i^{n+1} + \frac{\Delta t}{2} \frac{\partial}{\partial x_j} (u_i^{n+1} u_j^n + u_i^n u_j^{n+1}) - \frac{\Delta t}{2} \frac{\partial}{\partial x_j} \left( \nu^{n+1} \frac{\partial u_i^{n+1}}{\partial x_j} \right) + \frac{\Delta t}{\rho} \frac{\partial p'}{\partial x_i} = u_i^n + \frac{\Delta t}{2} \frac{\partial}{\partial x_j} \left( \nu^n \frac{\partial u_i^n}{\partial x_j} \right) - \frac{\Delta t}{\rho} \frac{\partial q}{\partial x_i} \tag{6}
```

Here, $p'=p^{n+1/2}-q$ denotes the pressure correction and $q$ represents a known pressure field from the previous step. Employing the pressure correction rather than the pressure itself as an unknown enhances accuracy when the governing equation operators are approximated in the solver, since $p'=O(\Delta t)$. The field $q$ is defined as the pressure at the previous half time step, $p^{n-1/2}$, except at the initial time step ($n=0$), where the initial pressure field $p^0$ is used.

The pressure field $p^{n+1}$ is obtained by extrapolation from the known values $p^{n+1/2}$ and $q$. Armfield & Street [3] demonstrated that this extrapolation preserves second-order temporal accuracy for the pressure field.

### Rhie-Chow Interpolation

Based on the temporal discretization presented above, the Rhie-Chow interpolation for the face velocity takes the form:

```math
\mathbf{u}_\text{face}^{n+1} = \overline{\mathbf{u}}^{n+1} + \frac{\Delta t}{\rho} \left[ \overline{\nabla p'} - \left. \nabla p' \right|_\text{face} \right] \tag{7}
```

where $\overline{\phi}$ denotes linear interpolation of $\phi$ from neighboring cell centers to the face. The first term $\overline{\mathbf{u}}^{n+1}$ represents the linear interpolation of cell-centered velocities. The second term is the correction, comprising the difference between the interpolated pressure gradient (from cell centers) and the pressure gradient computed directly at the face. This correction couples the pressure and velocity fields at the face, suppressing checkerboard oscillations.

The coefficient of the correction term is fixed as $\Delta t / \rho$, in contrast to the classical Rhie-Chow interpolation, which employs coefficients derived from the discretized momentum equation. This formulation follows Zang et al. [2], who developed a similar approach for collocated grids.

### Continuity Equation

The continuity equation (1) is enforced at the new time step $n+1$:

```math
\frac{\partial u_i^{n+1}}{\partial x_i} = 0 \tag{8}
```

### Outflow Boundary Condition

An outflow face imposes the do-nothing condition

```math
\mu \frac{\partial \mathbf{u}}{\partial n} - p \mathbf{n} = 0 .
```

It is the natural boundary condition of the momentum equation with the viscous term in the form $\mu \nabla^2 \mathbf{u}$ that Fluca discretizes: integrating the viscous and pressure-gradient terms by parts leaves the boundary flux $\mu \, \partial \mathbf{u} / \partial n$ from the first and $-p \mathbf{n}$ from the second, so setting their sum to zero adds nothing to the weak form. Poiseuille flow satisfies it exactly, and with no-slip walls at both ends of the outlet the integral of $p$ over the outlet is zero.

Let the face have its normal along direction $e$, and let $t$ range over the other directions. Using continuity at the face, the condition splits into

```math
\frac{\partial u_t}{\partial x_e} = 0, \qquad
\frac{\partial u_e}{\partial x_e} = -\sum_t \frac{\partial u_t}{\partial x_t}, \qquad
p = -\mu \sum_t \frac{\partial u_t}{\partial x_t} .
```

The sign of $\partial u_e / \partial x_e$ does not depend on the side of the domain, because flipping $\mathbf{n}$ flips both $u_n$ and $\partial / \partial n$. The tangential velocities get a homogeneous Neumann condition. The other two values are linear operators on the tangential velocities at the face, and they enter the Jacobian as stencil entries, not as data lagged from the previous step: the normal velocity gets a Neumann condition whose value is the operator $-\sum_t \delta u_t / \delta x_t$, and the pressure a Dirichlet condition whose value is $\mu$ times that operator.

The unknown is the pressure correction $p' = p^{n+1/2} - q$, so the outflow condition is imposed on $p'$. With $B = -\mu \sum_t \partial / \partial x_t$ acting on the tangential velocities and $E$ the linear extrapolation of the cell pressure to the face,

```math
p'_b = \frac{1}{2} B u^{n+1} + \frac{1}{2} B u^n - E q ,
```

so that $p^{n+1/2}_b = B (u^n + u^{n+1}) / 2$, the Crank-Nicolson level. The matrix carries the $u^{n+1}$ part and the right-hand side the rest. Taking $q_b$ from the cell values of $q$, rather than from the boundary values of earlier steps, resets the pressure level at every step: a form in which the boundary values of $p'$ only add up over the steps has no restoring force, and the level drifts by the accumulated solver and odd-even errors, which grow as $\Delta t \rightarrow 0$ because the outflow rows couple $p'$ with a coefficient $\Delta t / \rho$.

On a velocity face, the face velocity is the prescribed $\mathbf{u}_b \cdot \mathbf{n}$. On an outflow face it is unknown, and its row is the full Rhie-Chow interpolation (7): $\overline{\mathbf{u}}^{n+1}$ interpolates $u_e$ through its outflow Neumann condition, the face pressure gradient uses the Dirichlet value $p'_b$, and the interpolated cell pressure gradient uses the same interpolation with the same outflow closure, since Rhie-Chow interpolates the velocity $\mathbf{u} + (\Delta t / \rho) \nabla p'$ before its cell pressure gradient is removed. That closure assumes a divergence-free field, which $\nabla p'$ is not, so the correction at the outflow face is $O(h \, \nabla^2 p')$ rather than $O(h^2)$; it is multiplied by $\Delta t / \rho$ and $p' = O(\Delta t)$. The face pressure gradient is affine in $p'_b$: its part with $p'_b = 0$ depends only on the grid and is cached with the parts that depend only on $\Delta t$ and $\rho$, while the part $a_b p'_b$, with $a_b$ the weight of the boundary value in the closure, carries $\mu$ and is added to the outflow-face rows with every Jacobian. With an outflow face the pressure has no null space.

All outflow faces must be normal to the same direction: where two outflow faces meet, the value operator of one would read a velocity whose condition is itself an operator.

## Spatial Discretization

### Cartesian Grid

Fluca employs the finite difference method (FDM) for spatial discretization on Cartesian grids. This approach is well-suited for structured grids, approximating spatial derivatives by finite differences of function values at discrete grid points.

As an illustrative example, consider the second derivative of a variable $\phi$ in the $x$-direction at cell $(i, j)$, assuming a two-dimensional configuration:

```math
\begin{aligned}
\left. \frac{\partial}{\partial x} \frac{\partial}{\partial x} \phi \right|_{i,j} & \approx \frac{\delta}{\delta x} \left( \frac{\delta}{\delta x} \phi_\text{cell} \right)_\text{face} \\
& = \frac{\left.\frac{\delta}{\delta x}\phi_\text{cell}\right|_{i+1/2,j} - \left.\frac{\delta}{\delta x}\phi_\text{cell}\right|_{i-1/2,j}}{\Delta x_{i-1/2,i+1/2}} \\
& = \frac{(\phi_{i+1,j} - \phi_{i,j}) / \Delta x_{i,i+1} - (\phi_{i,j} - \phi_{i-1,j}) / \Delta x_{i-1,i}}{\Delta x_{i-1/2,i+1/2}}
\end{aligned}
```

Here, $\delta$ denotes a finite difference operator, and subscripts indicate cell indices or face locations (half-integer indices denote face positions). This nested difference formulation ensures consistency with the control volume approach and provides second-order spatial accuracy on uniform grids. On non-uniform grids, second-order accuracy is preserved provided the grid stretching is sufficiently smooth. All spatial derivatives in the governing equations are discretized analogously.

When variable values are required at face locations, they are typically obtained by linear interpolation from neighboring cell centers. However, for the convective and continuity terms, Fluca employs the face-normal velocity $U$ computed via Rhie-Chow interpolation, which provides enhanced coupling between the pressure and velocity fields [1]:

```math
\frac{\partial}{\partial x_j} (u_i^{n+1} u_j^n + u_i^n u_j^{n+1}) \approx \frac{\delta}{\delta x_j} (\overline{u}_i^{n+1} U^n + \overline{u}_i^n \overline{u}_j^{n+1})
```

```math
\frac{\partial u_i^{n+1}}{\partial x_i} \approx \sum_i \frac{\delta U^{n+1}}{\delta x_i}
```

For a two-dimensional Cartesian grid, the discrete divergence of velocity at cell $(i, j)$ is:

```math
\left( \frac{\delta U}{\delta x} + \frac{\delta U}{\delta y} \right)_{i,j} = \frac{U_{i+1/2,j} - U_{i-1/2,j}}{\Delta x_{i-1/2,i+1/2}} + \frac{U_{i,j+1/2} - U_{i,j-1/2}}{\Delta y_{j-1/2,j+1/2}}
```

## Immersed Boundary Method

Fluca represents solid bodies on the Cartesian grid by the immersed boundary (IB) method: the grid does not conform to the body. Fluca uses a _ghost-cell_ method. Cells inside the body next to the fluid, the ghost cells, keep their unknowns, and their equations are replaced by a relation that extends the flow smoothly into the body while satisfying the wall condition (the body velocity for velocity, a Neumann condition for pressure). Fluid cells keep their ordinary equations and read ghost values as ordinary unknowns, so every existing operator is unchanged. Cells deep inside the body are solid and carry no flow equation.

The method proceeds in three stages, each owned by a different object:

```mermaid
flowchart LR
    subgraph IBBody["IBBody: what is solid"]
        LS["levelset<br/>user φ(x)"]
        SF["surface<br/>polyline / triangles / STL"]
        PS["presampled<br/>φ loaded from CGNS"]
    end
    subgraph Mesh["Mesh (MeshSetUp)"]
        MIN["φ = min_b φ_b<br/>body id = argmin"]
        CLS["classify points<br/>FLUID / GHOST / SOLID"]
        REC["ghost records<br/>wall point x_w, normal n,<br/>image point x_I, fit nodes"]
    end
    subgraph FD["FlucaFD: rows"]
        G["IBGHOST<br/>extension weights"]
        S["IBSELECT<br/>operator per point type"]
    end
    LS --> MIN
    SF --> MIN
    PS --> MIN
    MIN --> CLS --> REC --> G
    CLS --> S
    G --> S
```

### Level-Set Representation

Every body $b$ is described by a level-set function $\phi_b(\mathbf{x})$ that is negative inside the body and non-negative in the fluid. A body given as a function is evaluated directly; the user function needs only to be smooth with the correct sign, but an approximate signed distance ($|\nabla\phi| \approx 1$ near the wall) is recommended so that the wall normals are well defined. A body given as a closed surface (a polyline in 2D, a triangulation or STL file in 3D) is converted to a signed distance: the unsigned distance is computed exactly within a narrow band of three grid spacings and clamped outside it, and the sign comes from the parity of surface crossings along each grid line.

The level sets are sampled at every classified grid location: the cell centers and the face centers of each direction. Several bodies are combined into one field,

```math
\phi = \min_b \phi_b, \qquad \text{body}(\mathbf{x}) = \arg\min_b \phi_b(\mathbf{x}),
```

and after setup Fluca uses only $\phi$ and the body index; the original geometry is released. Because of this, the sampled $\phi$ is a complete description of the geometry as seen by the solver: `MeshView` stores it with the grid, and `MeshLoad` restores it as _presampled_ bodies, which carry only a wall velocity. A restarted run therefore rebuilds the same ghost records as the original run.

### Point Classification

Cell centers are classified from the sign of $\phi$ at the cell and at its star neighbours (the cells $\pm 1$ along each coordinate direction):

| Type | Condition | Equation at the cell |
|------|-----------|----------------------|
| FLUID | $\phi \ge 0$ | the ordinary equation, unchanged |
| GHOST | $\phi < 0$ and at least one star neighbour is FLUID | the ghost relation (below) |
| SOLID | $\phi < 0$ and no star neighbour is FLUID | not an equation of the discretization: NS sets $u = 0$, $p' = 0$ here, and no FLUID row reads a SOLID cell |

There is one layer of ghosts. Neighbours outside a non-periodic domain are ignored, since the domain boundary condition already applies there. Neighbours across a periodic boundary are taken from the periodic image, so classification does not depend on the domain decomposition.

<p align="center"><img src="images/ib-classification.svg" alt="FLUID, GHOST, and SOLID cell centers around a circular body, with the five-point stencil of a FLUID cell next to the wall reaching a ghost" width="760"/></p>

Faces are classified from their two adjacent cells, not from the level set at the face: a face with at least one FLUID adjacent cell is FLUID, because its normal velocity $U$ feeds a fluid continuity row; otherwise it is SOLID. A face on a non-periodic domain boundary takes the type of its one cell. Faces are never GHOST. The face velocity next to the wall is the ordinary Rhie-Chow interpolation (11) evaluated over the ghost values.

### Wall Point and Normal

Each ghost cell $g$ gets a record built once at `MeshSetUp`:

- the wall point $\mathbf{x}_w$, a point on the zero level set approximately at the foot of the normal from the ghost center $\mathbf{x}_g$;
- the unit normal $\mathbf{n}$ at $\mathbf{x}_w$, pointing into the fluid;
- the image point $\mathbf{x}_I = 2\mathbf{x}_w - \mathbf{x}_g$, approximately the mirror image of the ghost center;
- the fit nodes, a list of FLUID cells that may be owned by other ranks.

$\mathbf{x}_w$ and $\mathbf{n}$ come from the sampled $\phi$ rather than from the body function, since presampled bodies cannot be evaluated off the grid. Around the ghost, a full quadratic $\hat\phi$ is fitted by least squares to the sampled $\phi$ at every cell center and face center within one index of the ghost. Newton's method from $\mathbf{x}_g$ projects onto the zero set of $\hat\phi$,

```math
\mathbf{x} \leftarrow \mathbf{x} - \frac{\hat\phi(\mathbf{x})}{|\nabla\hat\phi(\mathbf{x})|^2} \nabla\hat\phi(\mathbf{x}),
```

and the normal is $\mathbf{n} = \nabla\hat\phi / |\nabla\hat\phi|$ at the root. For a smooth wall the quadratic locates it to $O(h^3)$.

If the fit is singular, Newton does not converge in 20 iterations, or the root lies farther than $1.5\,h_d$ from the ghost along any axis $d$ ($h_d$ being the width of the ghost cell along $d$, so anisotropic cells are judged per axis), the record falls back to the linear root of $\phi$ along the grid edge from the ghost to its nearest FLUID star neighbour, with the normal from central differences of $\phi$ (or the sum of the fluid directions where those vanish). It is the rarer path: the kinked quadratic fit of a body with corners still places the wall to about one cell near a corner and usually takes the Newton path, and the fallback handles the ghosts the fit cannot place. It is accurate to about one cell.

### Image Point and Fit Nodes

The fit nodes of a ghost are the FLUID cell centers nearest to $\mathbf{x}_I$ among the $5 \times 5$ (2D) or $5 \times 5 \times 5$ (3D) block of cells centered on the cell that contains $\mathbf{x}_I$, nearest first with ties broken by grid index. At most 12 nodes are kept in 2D and 30 in 3D. Set-up fails if fewer than 9 (2D) or 20 (3D) are found, since the full quadratic has 6 (2D) or 10 (3D) terms and the wall condition is one more constraint. An image point that falls outside a non-periodic domain is clamped to the nearest in-domain cell.

<p align="center"><img src="images/ib-ghost-record.svg" alt="One ghost record: the ghost center, its wall point and normal, the image point, the 5 x 5 search block around the cell that contains the image point, and the 12 fit nodes nearest the image point" width="760"/></p>

### Constrained Least-Squares Weights

Let $\mathbf{m}(\mathbf{y})$ be the monomials of the full quadratic ($1$, $y_d$, $y_d y_e$ for $d \le e$), evaluated at the scaled coordinate $\mathbf{y} = (\mathbf{x} - \mathbf{x}_I)/h$, with $h$ the smallest cell width of the ghost. A quadratic $q(\mathbf{x}) = \mathbf{a}^T \mathbf{m}(\mathbf{y})$ is fitted to the values $u_k$ at the $K$ fit nodes by least squares, with the wall condition imposed exactly:

```math
\min_{\mathbf{a}} \sum_k \left( \mathbf{a}^T \mathbf{m}_k - u_k \right)^2 \quad \text{subject to} \quad \mathbf{c}^T \mathbf{a} = g.
```

For a Dirichlet condition $q(\mathbf{x}_w) = g$, the constraint row is $\mathbf{c} = \mathbf{m}(\mathbf{y}_w)$ and $g$ is the body velocity at $\mathbf{x}_w$. For a Neumann condition $\mathbf{n} \cdot \nabla q(\mathbf{x}_w) = g$ it is $\mathbf{c} = \mathbf{n} \cdot \nabla_\mathbf{x} \mathbf{m}(\mathbf{y}_w)$. With $\boldsymbol\Phi$ the matrix whose rows are $\mathbf{m}_k^T$, the ghost value is $q$ evaluated at the ghost center. It follows from the KKT system

```math
\begin{bmatrix} \boldsymbol\Phi^T \boldsymbol\Phi & \mathbf{c} \\ \mathbf{c}^T & 0 \end{bmatrix} \begin{bmatrix} \mathbf{z} \\ \mu \end{bmatrix} = \begin{bmatrix} \mathbf{m}(\mathbf{y}_g) \\ 0 \end{bmatrix}, \qquad
w_k = (\boldsymbol\Phi \mathbf{z})_k, \quad w_b = \mu,
```

as

```math
u_g = \sum_k w_k\, u_k + w_b\, g. \tag{IB1}
```

The weights depend only on geometry, so they are computed once at set-up. The system is solved by Gaussian elimination with partial pivoting; $\boldsymbol\Phi^T\boldsymbol\Phi$ alone can be singular when the nodes lie on two grid lines, for example in a narrow gap between bodies, while the constrained system is still well posed. Set-up fails if a pivot falls below $10^{-12}$ times the largest entry.

The quadratic evaluated directly at $\mathbf{x}_g$ is $O(h^3)$ accurate in value, whereas the classical mirror formula $2g - q(\mathbf{x}_I)$ is $O(h^2)$; the image point only centers the fit nodes. Every ghost relation uses FLUID unknowns and the wall datum $g$ only, never another ghost, so the extension is an explicit sparse linear map.

### Extension and System Rows

Let $\mathbf{E}$ be the extension operator. Applied to a field $\mathbf{u}$ it returns $u$ unchanged at FLUID cells, the value (IB1) at GHOST cells. At SOLID cells it is empty (zero) when the extension is built as $\mathrm{Sel}(\mathbf{I}, \mathbf{G}, \varnothing)$, as NS does; $\mathrm{Sel}(\mathbf{I}, \mathbf{G}, \mathbf{G})$ with the Dirichlet $\mathbf{G}$ would give the body velocity there, and NS does not use that form. Splitting off the wall datum,

```math
\mathbf{E}\mathbf{u} = \mathbf{E}_\text{lin}\mathbf{u} + \mathbf{E}_b\, g,
```

where $\mathbf{E}_\text{lin}$ is the assembled sparse matrix (identity on FLUID rows, the weights $w_k$ on GHOST rows) and $\mathbf{E}_b g$ carries the wall data, which may depend on time (for example a rotating cylinder). Applying the operator includes $\mathbf{E}_b g$, which is what initial conditions and right-hand sides need; the assembled matrix is $\mathbf{E}_\text{lin}$, which is what the preconditioner and the Rhie-Chow construction below need.

In the system, a ghost row keeps its unknown and reads

```math
u_g - \sum_k w_k\, u_k = w_b\, g,
```

so every ghost row has zero residual on $\mathbf{E}\mathbf{u}$ of any field. With $\mathbf{P}_F$ selecting FLUID rows, $\mathbf{L}$ an ordinary operator and $\mathbf{B}$ the matrix of ghost and solid rows, a momentum equation $\mathbf{A}\mathbf{u} = \mathbf{r}$ becomes

```math
\left[\mathbf{P}_F \mathbf{A} + \mathbf{B}\right] \mathbf{u} = \mathbf{P}_F \mathbf{r} + \mathbf{b}_\text{ib}(t).
```

In FlucaFD these are two operator types. `IBGHOST` produces the weights of (IB1) with the wall datum as a stencil entry that is evaluated when the operator is applied and skipped when it is assembled. `IBSELECT` chooses an operand per point type (FLUID, GHOST, SOLID), so the velocity system rows are, in effect, `IBSELECT(L, I - IBGHOST, I)` (the SOLID operand carries only the identity, so the row is $u = 0$; NS assembles them in the pieces described in the next section), and the velocity extension as `IBSELECT(I, IBGHOST, ∅)` with an empty SOLID operand. An `IBGHOST` operand has rows only at the owned ghost cells of the Mesh (the Dirichlet one also has rows at SOLID cells, the Neumann one does not), so it can be the outermost operator, a summand or an `IBSELECT` operand, and set-up rejects any composition with an `IBGHOST` operand (form such products as matrices instead).

Pressure uses a Neumann condition, with $g$ a function of position and time that defaults to zero ($\partial p/\partial n = 0$). Choosing the pressure wall condition, in particular a value derived from the normal momentum equation, is part of the coupling below.

### Parallel Gather and Limits

A fit reaches up to 5 cells from its ghost, diagonals included, past the width-2 star halo of the user's DMStag. Mesh keeps the sampled $\phi$ on a box-stencil DMStag of width 5 (the gather width), and `FlucaFDApply` and `FlucaFDGetOperator` read the input vector of an `IBGHOST` operator through a DMStag with the same global layout and a box stencil of width 5. Users keep their star-stencil DMs of width 2. The width-5 halo exchange costs more data than the width-2 one, so only operators that carry `IBGHOST` use it.

The limits of the method are:

- **Cells per rank.** Every rank must own at least 5 cells in every used direction, because a DMStag box stencil requires it. The limit applies on one rank too, so a grid smaller than 5 cells in a direction is rejected.
- **Near a domain wall.** A body within about 2 cells of a non-periodic domain wall may fail set-up: the fit-node search can find 8 candidates where 9 are needed in 2D. Bodies farther from the wall are unaffected: the Schäfer-Turek cylinder sits about 1.5 diameters (0.15 m with $D = 0.1$ m) from the walls, which is at least 7 cells even at $h = D/5$.
- **Narrow gaps.** Two bodies about 2 cells apart or closer leave too few FLUID cells between them: the fit-node search can find fewer than 9 (2D) or 20 (3D) nodes, and set-up fails with an error. Refining the grid across the gap removes the failure; for example, the two-body set-up in `tests/mesh/ex1.c` fails at 16x16 and passes at 16x24.
- **Thin bodies.** A ghost is _thin_ when both star neighbours along an axis $a$ are FLUID and either $|n_a| > 0.5$ or the normal is degenerate. Such a cell is a ghost for fluid on two opposite sides, which the one-sided extension cannot represent, and set-up fails with an error. A convex cusp of a curved body has $|n_a| \le h/R$ for a body of radius $R$, so bodies of radius two cells or more pass. A plate thinner than two cells and more oblique than about 60 degrees to the axes is not detected.
- **Corners.** The quadratic fit of a sampled signed distance cannot follow the kink at a sharp corner, so for bodies with corners (polylines, triangulations, STL) the wall is placed to about one cell near a corner, whether by the fit or by the fallback above. Corners are effectively rounded.

### Coupling with the Navier-Stokes Solver

NS uses the ghost-cell operators whenever the Mesh has bodies and at least one GHOST cell exists. Without bodies NS creates no IB object and takes the unchanged code paths. With bodies, `NSSetUp` rejects a mesh that also has an outflow face, since bodies with outflow are not supported yet.

#### Rows of the coupled system

Every operator of the coupled system $[\mathbf{A}\ \mathbf{0}\ \mathbf{G};\ -\mathbf{T}\ \mathbf{I}\ -\mathbf{R};\ \mathbf{0}\ \mathbf{D}\ \mathbf{0}]$ is a FLUID-row operator, so NS wraps it in an outermost `FLUCAFDIBSELECT` and gives the GHOST and SOLID rows their own relations. Write $\mathbf{G}_D$ for the Dirichlet `IBGHOST` of a velocity component (wall value: the body velocity), $\mathbf{G}_N$ for the Neumann `IBGHOST` of the pressure, and $\mathrm{Sel}(F, G, S)$ for `IBSELECT` with operands for FLUID, GHOST and SOLID points (a missing operand gives an empty row):

| rows | FLUID | GHOST | SOLID |
|------|-------|-------|-------|
| velocity $u_d$ | the ordinary row, $\mathrm{Sel}(\cdot, \varnothing, \varnothing)$ | $u_g - \sum_k w_k u_k = w_b g_d$ | $u = 0$ |
| face velocity $U_e$ | $-\mathbf{T}u + U - \mathbf{R}p'$, $\mathrm{Sel}(-\mathbf{T}, \varnothing, \varnothing)$ | none (faces are never GHOST) | $U = 0$ |
| pressure $p'$ | $\mathbf{D}U$ | $p'_g - \sum_k w_k p'_k = r_g$ | $p' = 0$ |

- **Velocity rows.** The identity that every velocity row carries is the identity of the GHOST and SOLID rows. The viscous, convective and gradient blocks, each with its time scale, are wrapped $\mathrm{Sel}(X, \varnothing, \varnothing)$, so the scale setters still act through the operand and nothing time-scaled reaches a GHOST or SOLID row. One unscaled block $\mathrm{Sel}(\varnothing, -\mathbf{G}_D, \varnothing)$ gives the GHOST rows their $-\sum_k w_k u_k$. A GHOST row is a geometric relation, not a momentum balance, so it is never scaled by $\Delta t$ or a material property. SOLID velocity rows are $u = 0$ here, whatever the body velocity: no fluid row reads a SOLID cell.
- **Face rows.** $-\mathbf{T}$ is wrapped $\mathrm{Sel}(-\mathbf{T}, \varnothing, \varnothing)$ on the faces. A SOLID face keeps only its identity, so $U = 0$.
- **Pressure rows.** $\mathbf{D}$ is wrapped $\mathrm{Sel}(\mathbf{D}, \mathbf{I}_p - \mathbf{G}_N, \mathbf{I}_p)$. The pressure-pressure block $\mathbf{M}_{pp}$ is therefore nonzero on GHOST and SOLID rows; it is the block $\mathbf{C}$ used by the preconditioner below.
- The operators that stay unwrapped are the Laplacian, the pressure gradient and $-\mathbf{T}$ as operands of other compositions, and the operators applied to the state. A FLUID row reads GHOST values as ordinary unknowns.

The wall datum of $\mathbf{G}_D$ and $\mathbf{G}_N$ is skipped when the matrix is assembled and evaluated when the operator is applied, so the matrix holds only the weights $w_k$ and the datum goes to the right-hand side.

#### The velocity extension $\mathbf{E}_v$

$\mathbf{E}_v$ is the assembled matrix of $\mathrm{Sel}(\mathbf{I}, \mathbf{G}_D, \varnothing)$ over all velocity components, that is $\mathbf{E}_{v,\text{lin}}$: the identity on FLUID rows, the weights $w_k$ on GHOST rows, and empty (zero) SOLID rows. NS keeps it as `ns->Ev` because both the Rhie-Chow correction and PCABF use it. The same $\mathrm{Sel}$ with the wall data included extends the initial state: at the first step NS overwrites the GHOST velocity and pressure entries of the old state by the extension of its FLUID values at $t_0$ and zeroes the SOLID entries, because the user's initial field need not satisfy the ghost relations and FLUID rows read GHOST values from the first step on.

#### Rhie-Chow correction

In the Rhie-Chow correction (11), the central gradient $\mathbf{G}_c p'$ is read at ghost cells next to a cut face. The interpolation corrects $\hat{u} = u + (\Delta t/\rho)\,\mathbf{G}_c p'$, and at a ghost $u$ is the extension of the fluid velocity, so the consistent ghost value of $\mathbf{G}_c p'$ is the extension of the fluid one with a zero wall value, because $p'$ is an increment. This gives

```math
-\mathbf{R} = (-\mathbf{T})\, \mathbf{E}_{v}\, \mathbf{G}_c + \mathbf{G}^\text{st},
```

assembled as an explicit matrix with the rows of SOLID faces zeroed. The corrected normal velocity at a cut face then has a wall condition that does not depend on $p'$, as $\mathbf{G}^\text{st}$'s homogeneous Neumann condition does at a domain wall. Without bodies the product is the unchanged $(-\mathbf{T})\mathbf{G}_c$.

#### Right-hand side

With bodies, the terms of the right-hand side of the non-IB scheme land on FLUID rows only, because the wrapped operators are applied and $u^n$ and the body force are masked by point type. The other rows hold:

| rows | right-hand side |
|------|-----------------|
| GHOST velocity | $w_b\, g_d(t + \Delta t)$, the wall data of $\mathbf{G}_D$ |
| GHOST pressure | $-[(\mathbf{I} - \mathbf{G}_N)\, q]_g$, on the total pressure |
| SOLID, faces | 0 |

The pressure condition is imposed on the total $p^{n+1/2} = q + p'$ and not on the increment, so the error of the extrapolation $q$ cannot drift, as for the outflow boundary. The known part, including the wall datum of $\mathbf{G}_N$, goes to the right-hand side and the weights of $p'$ to the matrix. The datum of the pressure rows is evaluated at $t^n + \Delta t/2$, the time of $p^{n+1/2}$.

#### The pressure ghost datum

The pressure ghost relation is a Neumann condition $\partial p/\partial n = g_p$ at the wall point. NS sets

```math
g_p = -\rho\, \mathbf{a}_b \cdot \mathbf{n}, \qquad \mathbf{a}_b = \frac{\partial \mathbf{v}_b}{\partial t} + (\mathbf{v}_b \cdot \nabla)\mathbf{v}_b,
```

with $\mathbf{n}$ the wall normal pointing into the fluid and $\mathbf{a}_b$ the Lagrangian acceleration of the body surface at the wall point; the gradient of the body velocity is a central difference with a step of $10^{-3}$ cell widths. This is the wall-acceleration part of the normal momentum equation $\rho\,\mathbf{a}_b \cdot \mathbf{n} = -\partial p/\partial n + \mu \nabla^2 \mathbf{u} \cdot \mathbf{n}$ at the wall, where the fluid moves with the body. The viscous term $\mu \nabla^2 \mathbf{u} \cdot \mathbf{n}$ is dropped. The scale $-\rho$ is refreshed from the density at each step.

The datum matters because a zero Neumann datum leaks mass (next section). For circular Couette flow the exact datum on the inner cylinder is $\partial p/\partial n = \rho\,\Omega^2 R_1 = 0.3$, which is what $-\rho\,\mathbf{a}_b \cdot \mathbf{n}$ gives for rigid rotation, since $\mathbf{a}_b = -\Omega^2 \mathbf{r}$ and $\mathbf{n} = \hat{\mathbf{r}}$. Couette flow has $\nabla^2 \mathbf{u} = 0$ in the annulus, so it cannot test the omission of the viscous term; a flow where that term matters needs its own check.

#### The pressure pin and why there is no null space

Without bodies every domain-boundary face row is an identity row, and the constant pressure is a null vector of the system that the right-hand side is orthogonal to, so the system is consistent. With bodies, the constant $p'$ over FLUID and GHOST cells is still a null vector of the system $\mathbf{J}_0$ (the ghost relation reproduces constants), but the right-hand side is generically not orthogonal to the left null vector $\mathbf{y}$, $\mathbf{y}^T\mathbf{J}_0 = 0$. The faces between a FLUID and a GHOST cell carry full Rhie-Chow rows, so $\mathbf{y}$ is dense and has no closed form, and $\mathbf{y} \cdot \mathbf{b}$ is the discrete mass leak through the wall, not zero. The singular system is inconsistent, and a solver on it stalls at a residual of order $|\mathbf{y}\cdot\mathbf{b}|/|\mathbf{y}|$.

NS therefore replaces one GHOST pressure row $k$ by $p'_k = 0$, so the system is nonsingular and creates no null space (`ns->nullspace` stays NULL, so the Picard callback and `MatSetNullSpace` skip it, and PCABF gives its Schur complement none). The pinned row is the identity in the Jacobian and zero on the right-hand side. It is the GHOST pressure cell first in the natural order (lexicographic by $(k, j, i)$, $i$ fastest), which does not depend on the rank count.

Every other row is then satisfied: all FLUID cells are exactly divergence-free, and the whole inconsistency sits in the one dropped relation. With $\mathbf{r} = \mathbf{J}_0 x - \mathbf{b}$ the residual of the pinned solution $x$, only $r_k$ is nonzero, and $0 = \mathbf{y}^T\mathbf{J}_0 x = \mathbf{y}\cdot\mathbf{b} + \mathbf{y}^T\mathbf{r} = \mathbf{y}\cdot\mathbf{b} + y_k r_k$, so

```math
r_k = [(\mathbf{I} - \mathbf{G}_N)\,p]_k = -\frac{\mathbf{y}\cdot\mathbf{b}}{y_k}.
```

`NSGetIBPinResidual` returns $r_k$ for the pressure of the current solution. It is a direct measurement of the net mass leak through the walls, weighted by $1/y_k$. The pin position is not a concern when $y_k$ is of the typical size of the other ghost-pressure entries of $\mathbf{y}$, which was checked for circular Couette flow. The datum of the pressure ghosts decides the size of the leak: with a zero datum on Couette flow the leak came entirely from the GHOST velocity rows and the pinned residual grew with refinement (-0.29 at 32^2, -0.45 at 64^2); with the wall-acceleration datum it falls with refinement on average over the alignment of the grid with the cylinders. A single grid does not fall monotonically, because the cut cells change with the alignment: the pinned residual of the tutorial is +3.8e-2, -5.1e-4, +1.9e-3 and +1.3e-3 at 32^2, 64^2, 96^2 and 128^2. Moving the cylinders by sub-cell shifts changes it by up to 1.3e-2 at 64^2 and 3.0e-3 at 96^2, and the mean of $|r_k|$ over the shifts is 2.6e-2, 5.4e-3 and 1.9e-3 at 32^2, 64^2 and 96^2, an order of 2.3 to 2.5. So the criterion is the shift-averaged $|r_k|$, not the value on one grid. `NSGetIBPinResidual` evaluates the relation on the extrapolated $p^{n+1}$ of the solution and not on $q + p' = p^{n+1/2}$; the two agree at steady state. If the leak does not fall with refinement, the remedy is cut-cell conservation, not a null space with $\mathbf{y}$, which changes every step with the convection and needs its own singular solve.

#### PCABF with $\mathbf{E}_v$ and $\mathbf{C}$

A GHOST velocity row has no pressure gradient, so an approximate inverse $\tilde{\mathbf{A}}^{-1}$ that is diagonal on GHOST rows would give the ghost cells no pressure correction. NS sets the extension with `PCABFSetVelocityExtension`, which takes the velocity-velocity block $\mathbf{E}_{vv}$ of $\mathbf{E}_v$ at setup, and PCABF approximates $\mathbf{A}$ on FLUID rows only and extends to the ghosts exactly,

```math
\tilde{\mathbf{A}}^{-1} = \mathbf{E}_{vv}\, \tilde{\mathbf{A}}_f^{-1},
```

where $\tilde{\mathbf{A}}_f^{-1}$ is the ordinary identity, diagonal or row-sum choice. Its value on GHOST and SOLID rows does not matter, because $\mathbf{E}_{vv}$ overwrites the GHOST rows from FLUID entries and zeroes the SOLID rows. This is exact on the ghost rows for increments: $(\mathbf{A}^{-1}\mathbf{G}p)_g = \sum_k w_k (\mathbf{A}^{-1}\mathbf{G}p)_k$. The extension enters the approximate Schur complement and the upper triangular stage,

```math
\mathbf{S} = \mathbf{C} + \mathbf{D}\left((-\mathbf{T})\, \mathbf{E}_{vv}\, \tilde{\mathbf{A}}_{1,f}^{-1} \mathbf{G} - (-\mathbf{R})\right), \qquad
\mathbf{w} = \mathbf{E}_{vv}\, \tilde{\mathbf{A}}_{2,f}^{-1} \mathbf{G}\, p,
```

with $\mathbf{C} = \mathbf{M}_{pp}$ the pressure-pressure block that the GHOST, SOLID and pinned pressure rows create. PCABF extracts it at setup and adds it to $\mathbf{S}$ when it has nonzeros. The pinned row is part of $\mathbf{C}$ and makes $\mathbf{S}$ nonsingular. The momentum stage still solves with the full $\mathbf{A}$.

The ghost values extend the flow smoothly, so the continuity residual of a cut cell for the exact flow is the truncation error of the extension. A mass leak through the wall of that order is accepted; exact cut-cell conservation is not part of the method. For circular Couette flow between two immersed cylinders (`tutorials/ns/ex5.c`), the means over five sub-cell shifts at 64^2 and 96^2 give orders of 2.1 for the interior velocity L1, 1.9 for the pressure L1 and 2.0 for the odd-even amplitude (3.5 for the band velocity Linf, 1.7 for the pressure Linf); the odd-even amplitude is at most 9.9e-4 over all shifts at 32^2. The pressure and the odd-even amplitude scatter by up to 3x with the alignment, the interior velocity by at most 5%.

## Segregated Solvers

### Matrix Form of the Discretized Governing Equations

To facilitate the development and analysis of solution algorithms, the discretized governing equations are expressed in matrix form using discrete operators. This representation elucidates the structure of the coupled system and enables rigorous analysis of solution methods.

The following discrete operators are defined. The operator $\mathbf{A}$ represents the implicit part of the momentum equation, comprising the identity (from the time derivative), the convective terms, and the viscous terms:

```math
(\mathbf{A}\mathbf{u}^{n+1})_i = u_i^{n+1} + \frac{\Delta t}{2} \frac{\delta}{\delta x_j} (\overline{u}_i^{n+1} U^n + \overline{u}_i^n \overline{u}_j^{n+1})  - \frac{\Delta t}{2} \frac{\delta}{\delta x_j} \left( \nu^{n+1} \frac{\delta u_i^{n+1}}{\delta x_j} \right)
```

The operator $\mathbf{G}$ represents the (scaled) cell-centered pressure gradient:

```math
(\mathbf{G}p)_i = \frac{\Delta t}{\rho} \frac{\delta p}{\delta x_i}
```

The operator $\mathbf{D}$ represents the discrete divergence operator applied to the face-normal velocities:

```math
\mathbf{D}U^{n+1} = \sum_i \frac{\delta U^{n+1}}{\delta x_i}
```

Using these operators, the discretized momentum equation (6) takes the compact form:

```math
\mathbf{A}\mathbf{u}^{n+1} + \mathbf{G}p' = u_i^n + \frac{\Delta t}{2} \frac{\delta}{\delta x_j} \left( \nu^n \frac{\delta u_i^n}{\delta x_j} \right) - \frac{\Delta t}{\rho} \frac{\delta q}{\delta x_i} \equiv \mathbf{r} \tag{9}
```

where $\mathbf{r}$ represents the right-hand side consisting of known quantities from the previous time step. The discretized continuity equation (8) becomes:

```math
\mathbf{D}U^{n+1} = 0 \tag{10}
```

To complete the operator notation, the Rhie-Chow interpolation is expressed using two additional operators. Let $\mathbf{T}$ denote the operator that linearly interpolates a cell-centered vector to the faces and extracts its normal component:

```math
\mathbf{T}\mathbf{v} = \overline{\mathbf{v}} \cdot \mathbf{n}
```

Let $\mathbf{G}^\text{st}$ denote the operator that computes the scaled face-normal pressure gradient directly at the face (the staggered gradient):

```math
\mathbf{G}^\text{st}p = \frac{\Delta t}{\rho} \left. \frac{\delta p}{\delta n} \right|_\text{face}
```

The Rhie-Chow interpolation (7) then takes the form:

```math
U^{n+1} = \mathbf{T}\mathbf{u}^{n+1} + \mathbf{T}\mathbf{G}p' - \mathbf{G}^\text{st}p' = \mathbf{T}\mathbf{u}^{n+1} + \mathbf{R}p' \tag{11}
```

where $\mathbf{R} = \mathbf{T}\mathbf{G} - \mathbf{G}^\text{st}$ represents the Rhie-Chow correction operator. Combining equations (9), (10), and (11) yields a fully coupled matrix system for the unknowns $\mathbf{u}^{n+1}$, $U^{n+1}$, and $p'$:

```math
\begin{bmatrix} \mathbf{A} & 0 & \mathbf{G} \\ -\mathbf{T} & \mathbf{I} & -\mathbf{R} \\ 0 & \mathbf{D} & 0 \end{bmatrix} \begin{bmatrix} \mathbf{u}^{n+1} \\ U^{n+1} \\ p' \end{bmatrix} = \begin{bmatrix} \mathbf{r} \\ 0 \\ 0 \end{bmatrix} \tag{12}
```

In practice, boundary conditions introduce additional constant terms in the right-hand side vector:

```math
\begin{bmatrix} \mathbf{A} & 0 & \mathbf{G} \\ -\mathbf{T} & \mathbf{I} & -\mathbf{R} \\ 0 & \mathbf{D} & 0 \end{bmatrix} \begin{bmatrix} \mathbf{u}^{n+1} \\ U^{n+1} \\ p' \end{bmatrix} = \begin{bmatrix} \mathbf{r} + \mathbf{b}_\text{mom} \\ b_\text{interp} \\ b_\text{cont} \end{bmatrix} \tag{13}
```

For non-constant viscosity, such as eddy viscosity dependent on the velocity field from a turbulence model, the matrix depends on the unknowns, necessitating iterative solution. Some formulations treat the Rhie-Chow correction term via _deferred correction_:

```math
\begin{bmatrix} \mathbf{A} & 0 & \mathbf{G} \\ -\mathbf{T} & \mathbf{I} & 0 \\ 0 & \mathbf{D} & 0 \end{bmatrix} \begin{bmatrix} \mathbf{u}^{n+1} \\ U^{n+1} \\ p' \end{bmatrix} = \begin{bmatrix} \mathbf{r} + \mathbf{b}_\text{mom} \\ \mathbf{R}p' + b_\text{interp} \\ b_\text{cont} \end{bmatrix}
```

This form requires iteration even for constant viscosity, but yields a simpler matrix structure.

The resulting systems are large, sparse, and possess saddle-point structure. Direct solution is computationally expensive. Fluca employs solution strategies based on approximate block factorization preconditioners.

### Approximate Block Factorization Preconditioners

Elman et al. [4] demonstrated that several classical solvers, including SIMPLE, can be formulated as stationary iterations:

```math
\mathbf{x}^{k+1} = \mathbf{x}^k + (\widetilde{\mathbf{M}}^k)^{-1} (\mathbf{f}^k - \mathbf{M}^k \mathbf{x}^k) \tag{14}
```

where $\widetilde{\mathbf{M}}$ is an approximation to the matrix $\mathbf{M}$. This is equivalent to one step of preconditioned Richardson iteration, with $\widetilde{\mathbf{M}}^{-1}$ serving as the preconditioner. For rapid convergence, $\widetilde{\mathbf{M}}$ must satisfy two conditions:

1. The approximation error $\mathbf{M} - \widetilde{\mathbf{M}}$ should be small.
2. The system $\widetilde{\mathbf{M}} \mathbf{y} = \mathbf{r}$ should be efficiently solvable.

Block factorizations of the original matrix provide natural candidates for such approximations.

Fluca employs the following decomposition to construct the approximation:

```math
\mathbf{M} =
\begin{bmatrix}
\mathbf{I} & 0 & 0 \\ 0 & \mathbf{I} & 0 \\ \mathbf{D}\mathbf{T}\mathbf{A}^{-1} & \mathbf{D} & \mathbf{I}
\end{bmatrix}
\begin{bmatrix}
\mathbf{A} & 0 & 0 \\ -\mathbf{T} & \mathbf{I} & 0 \\ 0 & 0 & \mathbf{S}
\end{bmatrix}
\begin{bmatrix}
\mathbf{I} & 0 & \mathbf{A}^{-1}\mathbf{G} \\ 0 & \mathbf{I} & \mathbf{T}\mathbf{A}^{-1}\mathbf{G} - \mathbf{R} \\ 0 & 0 & \mathbf{I}
\end{bmatrix} \tag{15}
```

This decomposition is derived from the LDU decomposition of $\mathbf{M}$ viewed as a $2 \times 2$ block matrix:

```math
\mathbf{M} =
\begin{bmatrix}
\mathbf{M}_{11} & \mathbf{M}_{12} \\ \mathbf{M}_{21} & \mathbf{M}_{22}
\end{bmatrix}
```

```math
\mathbf{M}_{11} =
\begin{bmatrix}
\mathbf{A} & 0 \\ -\mathbf{T} & \mathbf{I}
\end{bmatrix}
, \quad
\mathbf{M}_{12} =
\begin{bmatrix}
\mathbf{G} \\ -\mathbf{R}
\end{bmatrix}
, \quad
\mathbf{M}_{21} =
\begin{bmatrix}
0 & \mathbf{D}
\end{bmatrix}
, \quad
\mathbf{M}_{22} =
\begin{bmatrix}
0
\end{bmatrix}
```

where $\mathbf{S} = -\mathbf{D}\mathbf{T}\mathbf{A}^{-1}\mathbf{G}+\mathbf{D}\mathbf{R}$ denotes the Schur complement.

Fluca groups the lower triangular matrix and the diagonal matrix to form the following (LD)U decomposition:

```math
\mathbf{M} =
\begin{bmatrix}
\mathbf{A} & 0 & 0 \\ -\mathbf{T} & \mathbf{I} & 0 \\ 0 & \mathbf{D} & \mathbf{S}
\end{bmatrix}
\begin{bmatrix}
\mathbf{I} & 0 & \mathbf{A}^{-1}\mathbf{G} \\ 0 & \mathbf{I} & \mathbf{T}\mathbf{A}^{-1}\mathbf{G} - \mathbf{R} \\ 0 & 0 & \mathbf{I}
\end{bmatrix}
```

Let $\widetilde{\mathbf{A}}_1$ denote the approximation to $\mathbf{A}$ appearing in the Schur complement, and $\widetilde{\mathbf{A}}_2$ denote the approximation to $\mathbf{A}$ appearing in the upper triangular matrix. The approximate matrix $\widetilde{\mathbf{M}}$ is then:

```math
\widetilde{\mathbf{M}} =
\begin{bmatrix}
\mathbf{A} & 0 & 0 \\ -\mathbf{T} & \mathbf{I} & 0 \\ 0 & \mathbf{D} & \widetilde{\mathbf{S}}
\end{bmatrix}
\begin{bmatrix}
\mathbf{I} & 0 & \widetilde{\mathbf{A}}_2^{-1}\mathbf{G} \\ 0 & \mathbf{I} & \mathbf{T}\widetilde{\mathbf{A}}_2^{-1}\mathbf{G} - \mathbf{R} \\ 0 & 0 & \mathbf{I}
\end{bmatrix} \tag{16}
```

with the approximate Schur complement $\widetilde{\mathbf{S}}=-\mathbf{D}\mathbf{T}\widetilde{\mathbf{A}}_1^{-1}\mathbf{G}+\mathbf{D}\mathbf{R}$.

The error of this approximation is:

```math
\mathbf{E} = \mathbf{M} - \widetilde{\mathbf{M}} =
\begin{bmatrix}
0 & 0 & (\mathbf{I}-\mathbf{A}\widetilde{\mathbf{A}}_2^{-1})\mathbf{G} \\
0 & 0 & 0 \\
0 & 0 & \mathbf{D}\mathbf{T}(\widetilde{\mathbf{A}}_1^{-1}-\widetilde{\mathbf{A}}_2^{-1})\mathbf{G}
\end{bmatrix} \tag{17}
```

From this expression, it can be concluded that:

1. The momentum equation is unperturbed if $\widetilde{\mathbf{A}}_2 = \mathbf{A}$.
2. The Rhie-Chow interpolation is always unperturbed.
3. The continuity equation is unperturbed if $\widetilde{\mathbf{A}}_1 = \widetilde{\mathbf{A}}_2$.

The following sections describe how specific solvers construct the matrix decomposition and select $\widetilde{\mathbf{A}}_1$ and $\widetilde{\mathbf{A}}_2$ to satisfy these conditions.

### Fractional Step Method

Perot [5] demonstrated that the fractional step method (FSM) can be interpreted as an approximate block LU decomposition of the coupled matrix system. This perspective establishes the FSM as a member of the approximate block factorization preconditioner family.

Zang et al. [2] presented the FSM for collocated grids. Applied to the matrix system (13), the solution procedure consists of the following steps:

1. Solve $\mathbf{A}\mathbf{u}^* = \mathbf{r} + \mathbf{b}_\text{mom}$ for the intermediate velocity $\mathbf{u}^*$.
2. Compute the face-normal intermediate velocity: $U^* = \mathbf{T}\mathbf{u}^* + b_\text{interp}$.
3. Solve the pressure Poisson equation $\mathbf{D}\mathbf{G}^\text{st}p' = \mathbf{D}U^* + b_\text{cont}$ for $p'$.
4. Correct the velocity: $\mathbf{u}^{n+1} = \mathbf{u}^* - \mathbf{G}p'$.
5. Correct the face-normal velocity: $U^{n+1} = U^* - \mathbf{G}^\text{st}p'$.

The corresponding matrix decomposition is:

```math
\widetilde{\mathbf{M}} =
\begin{bmatrix}
\mathbf{A} & 0 & 0 \\ \mathbf{T} & -\mathbf{I} & 0 \\ 0 & \mathbf{D} & -\mathbf{D}\mathbf{G}^\text{st}
\end{bmatrix}
\begin{bmatrix} \mathbf{I} & 0 & \mathbf{G} \\ 0 & \mathbf{I} & \mathbf{G}^\text{st} \\ 0 & 0 & \mathbf{I}
\end{bmatrix} \tag{18}
```

This decomposition is easily invertible due to its simple approximate Schur complement $\widetilde{\mathbf{S}} = -\mathbf{D}\mathbf{G}^\text{st}$, which corresponds to a discrete Laplacian operator.

Comparing (18) with (16), the approximations to $\mathbf{A}$ are identified as:

```math
\widetilde{\mathbf{A}}_1 = \widetilde{\mathbf{A}}_2 = \mathbf{I} \tag{19}
```

The continuity equation remains unperturbed.

## References

1. D. Kim and H. Choi, A Second-Order Time-Accurate Finite Volume Method for Unsteady Incompressible Flow on Hybrid Unstructured Grids, _J. Comput. Phys._, 162, 411&ndash;428 (2000).
2. Y. Zang, R. L. Street, and J. R. Koseff, A non-staggered grid, fractional step method for time-dependent incompressible Navier–Stokes equations in curvilinear coordinates, _J. Comput. Phys._, 114, 18&ndash;33 (1994).
3. S. Armfield and R. Street, The pressure accuracy of fractional-step methods for the Navier-Stokes equations on staggered grids, _ANZIAM J._, 44, C20&ndash;C39 (2003).
4. H. Elman, V. E. Howle, J. Shadid, R. Shuttleworth, and R. Tuminaro, A taxonomy and comparison of parallel block multi-level preconditioners for the incompressible Navier–Stokes equations, _J. Comput. Phys._, 227, 1790&ndash;1808 (2008)
5. J. Perot, An analysis of the fractional step method, _J. Comput. Phys._, 108, 51&ndash;58 (1993).
