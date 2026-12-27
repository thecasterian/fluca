#include <fluca/private/flucafdimpl.h>
#include <fluca/private/meshimpl.h>

#define FLUCAFD_IBGHOST_MAX_TERMS  10    /* full quadratic in 3D */
#define FLUCAFD_IBGHOST_PIVOT_RTOL 1e-12 /* pivot below this times the largest entry: singular fit */
#define FLUCAFD_IBGHOST_GRAD_STEP  1e-3  /* step of the central difference of the body velocity, relative to the cell width */

typedef struct {
  PetscBool         neumann;                 /* wall condition: Dirichlet (body velocity) or Neumann */
  PetscBool         accel;                   /* Neumann: the datum is accel_scale (a_b . n), a_b the body acceleration */
  PetscScalar       accel_scale;             /* scale of the body acceleration datum */
  PetscInt          vel_comp;                /* Dirichlet: body velocity component */
  FlucaFDBCValueFn *fn;                      /* Neumann: n . grad u at the wall (NULL = zero) */
  void             *fn_ctx;                  /* user context for fn */
  FlucaFDBCValueFn *fn_dot;                  /* time derivative of fn (NULL = finite difference) */
  void             *fn_dot_ctx;              /* user context for fn_dot */
  PetscInt          nrec;                    /* owned ghost records of the Mesh */
  PetscReal (*w)[MESH_IB_MAX_NEIGHBORS + 1]; /* per record, in the Mesh's record order: weights of its fit nodes, then of the wall datum */
} FlucaFD_IBGhost;

/* Full quadratic monomials of y and their gradients: 1, y_d, then y_d y_e for d <= e */
static void Monomials_Private(PetscInt dim, const PetscReal y[], PetscReal f[], PetscReal g[][3], PetscInt *nterms)
{
  PetscInt n = 0, d, e, a;

  f[n] = 1.;
  for (a = 0; a < 3; ++a) g[n][a] = 0.;
  ++n;
  for (d = 0; d < dim; ++d, ++n) {
    f[n] = y[d];
    for (a = 0; a < 3; ++a) g[n][a] = a == d ? 1. : 0.;
  }
  for (d = 0; d < dim; ++d)
    for (e = d; e < dim; ++e, ++n) {
      f[n] = y[d] * y[e];
      for (a = 0; a < 3; ++a) g[n][a] = (a == d ? y[e] : 0.) + (a == e ? y[d] : 0.);
    }
  *nterms = n;
}

/* Scaled coordinate (x - x_i) / h */
static void Scale_Private(PetscInt dim, const PetscReal x[], const PetscReal xi[], PetscReal h, PetscReal y[])
{
  PetscInt d;

  for (d = 0; d < 3; ++d) y[d] = d < dim ? (x[d] - xi[d]) / h : 0.;
}

/* Solve A x = b (n x n, row major; A and b are overwritten) by Gaussian elimination with partial pivoting. The fit
   system needs pivoting: Phi^T Phi alone is singular when the nodes lie on two grid lines, as in a narrow gap between
   bodies, while the wall constraint still determines the fit. *ok is false when a pivot is below
   FLUCAFD_IBGHOST_PIVOT_RTOL times the largest entry of A. */
static void SolvePivoted_Private(PetscInt n, PetscReal A[], PetscReal b[], PetscReal x[], PetscBool *ok)
{
  PetscInt  i, j, k, p;
  PetscReal amax = 0., factor, t;

  *ok = PETSC_FALSE;
  for (i = 0; i < n * n; ++i) amax = PetscMax(amax, PetscAbsReal(A[i]));
  for (k = 0; k < n; ++k) {
    p = k;
    for (i = k + 1; i < n; ++i)
      if (PetscAbsReal(A[i * n + k]) > PetscAbsReal(A[p * n + k])) p = i;
    if (PetscAbsReal(A[p * n + k]) <= FLUCAFD_IBGHOST_PIVOT_RTOL * amax) return;
    if (p != k) {
      for (j = 0; j < n; ++j) {
        t            = A[k * n + j];
        A[k * n + j] = A[p * n + j];
        A[p * n + j] = t;
      }
      t    = b[k];
      b[k] = b[p];
      b[p] = t;
    }
    for (i = k + 1; i < n; ++i) {
      factor = A[i * n + k] / A[k * n + k];
      for (j = k; j < n; ++j) A[i * n + j] -= factor * A[k * n + j];
      b[i] -= factor * b[k];
    }
  }
  for (i = n - 1; i >= 0; --i) {
    x[i] = b[i];
    for (j = i + 1; j < n; ++j) x[i] -= A[i * n + j] * x[j];
    x[i] /= A[i * n + i];
  }
  *ok = PETSC_TRUE;
}

/* The ghost's smallest cell width */
static PetscErrorCode CellWidth_Private(FlucaFD fd, const MeshIBGhost *rec, PetscReal *h)
{
  const PetscInt        p[3]    = {rec->i, rec->j, rec->k};
  DMStagStencilLocation face[3] = {DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_BACK};
  PetscInt              d, q[3];
  PetscReal             lo[3], hi[3];

  PetscFunctionBegin;
  *h = PETSC_MAX_REAL;
  for (d = 0; d < fd->dim; ++d) {
    q[0] = p[0];
    q[1] = p[1];
    q[2] = p[2];
    PetscCall(MeshIBGetPointCoordinate_Internal(fd->mesh, face[d], q[0], q[1], q[2], lo));
    ++q[d];
    PetscCall(MeshIBGetPointCoordinate_Internal(fd->mesh, face[d], q[0], q[1], q[2], hi));
    *h = PetscMin(*h, hi[d] - lo[d]);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Weights of a ghost record: the equality-constrained least-squares quadratic q through the fit nodes, with q(x_w) = g
   (Dirichlet) or n . grad q(x_w) = g (Neumann), evaluated at the ghost centre: value = sum_k w_k u_k + w_b g. With Phi the
   monomials at the nodes and c the constraint row, solve [[Phi^T Phi, c], [c^T, 0]] [y; mu] = [phi(x_g); 0], then
   w = Phi y and w_b = mu. *ok is false when the system is singular. */
static PetscErrorCode ComputeWeights_Private(FlucaFD fd, const MeshIBGhost *rec, PetscReal w[], PetscBool *ok)
{
  FlucaFD_IBGhost *ibg = (FlucaFD_IBGhost *)fd->data;
  PetscInt         dim = fd->dim, m, n, a, b, d;
  PetscReal        xg[3], x[3], y[3], h;
  PetscReal        f[FLUCAFD_IBGHOST_MAX_TERMS], g[FLUCAFD_IBGHOST_MAX_TERMS][3], cst[FLUCAFD_IBGHOST_MAX_TERMS];
  PetscReal        Phi[MESH_IB_MAX_NEIGHBORS][FLUCAFD_IBGHOST_MAX_TERMS];
  PetscReal        K[(FLUCAFD_IBGHOST_MAX_TERMS + 1) * (FLUCAFD_IBGHOST_MAX_TERMS + 1)], rhs[FLUCAFD_IBGHOST_MAX_TERMS + 1], sol[FLUCAFD_IBGHOST_MAX_TERMS + 1];

  PetscFunctionBegin;
  PetscCall(CellWidth_Private(fd, rec, &h));
  PetscCall(MeshIBGetPointCoordinate_Internal(fd->mesh, DMSTAG_ELEMENT, rec->i, rec->j, rec->k, xg));

  /* Monomials at the fit nodes, whose coordinates carry the periodic shifts */
  m = 0;
  for (n = 0; n < rec->nnb; ++n) {
    PetscCall(MeshIBGetPointCoordinate_Internal(fd->mesh, DMSTAG_ELEMENT, rec->nb[n][0], rec->nb[n][1], rec->nb[n][2], x));
    Scale_Private(dim, x, rec->x_i, h, y);
    Monomials_Private(dim, y, Phi[n], g, &m);
  }
  /* Constraint row, in physical units so that mu multiplies the physical datum */
  Scale_Private(dim, rec->x_w, rec->x_i, h, y);
  Monomials_Private(dim, y, f, g, &m);
  for (a = 0; a < m; ++a) {
    if (!ibg->neumann) cst[a] = f[a];
    else {
      cst[a] = 0.;
      for (d = 0; d < dim; ++d) cst[a] += rec->normal[d] * g[a][d] / h;
    }
  }

  /* KKT system and its right-hand side */
  for (a = 0; a < m; ++a) {
    for (b = 0; b < m; ++b) {
      K[a * (m + 1) + b] = 0.;
      for (n = 0; n < rec->nnb; ++n) K[a * (m + 1) + b] += Phi[n][a] * Phi[n][b];
    }
    K[a * (m + 1) + m] = cst[a];
    K[m * (m + 1) + a] = cst[a];
  }
  K[m * (m + 1) + m] = 0.;
  Scale_Private(dim, xg, rec->x_i, h, y);
  Monomials_Private(dim, y, f, g, &m);
  for (a = 0; a < m; ++a) rhs[a] = f[a];
  rhs[m] = 0.;

  /* A singular system means a rank-deficient fit; the caller raises the error collectively */
  SolvePivoted_Private(m + 1, K, rhs, sol, ok);
  if (!*ok) PetscFunctionReturn(PETSC_SUCCESS);

  for (n = 0; n < rec->nnb; ++n) {
    w[n] = 0.;
    for (a = 0; a < m; ++a) w[n] += Phi[n][a] * sol[a];
  }
  w[rec->nnb] = sol[m];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDSetUp_IBGhost(FlucaFD fd)
{
  FlucaFD_IBGhost   *ibg = (FlucaFD_IBGhost *)fd->data;
  const MeshIBGhost *ghosts;
  MPI_Comm           comm;
  PetscInt           nb, r, key = PETSC_INT_MAX, N0, N1;
  PetscBool          ok;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)fd, &comm));
  PetscCheck(fd->input_loc == DMSTAG_ELEMENT && fd->output_loc == DMSTAG_ELEMENT, comm, PETSC_ERR_ARG_WRONGSTATE, "FLUCAFDIBGHOST requires element input and output locations");
  PetscCheck(fd->input_c == fd->output_c, comm, PETSC_ERR_ARG_WRONGSTATE, "FLUCAFDIBGHOST requires the same input and output component");
  PetscCheck(ibg->neumann || (ibg->vel_comp >= 0 && ibg->vel_comp < fd->dim), comm, PETSC_ERR_ARG_OUTOFRANGE, "Velocity component %" PetscInt_FMT " out of range [0, %" PetscInt_FMT ")", ibg->vel_comp, fd->dim);
  PetscCall(PetscFree(ibg->w));
  ibg->nrec        = 0;
  fd->gather_width = 0;
  PetscCall(MeshGetNumBodies(fd->mesh, &nb));
  if (!nb) PetscFunctionReturn(PETSC_SUCCESS);
  fd->gather_width = MESH_IB_GATHER_WIDTH;

  PetscCall(MeshIBGetNumGhosts_Internal(fd->mesh, &ibg->nrec));
  PetscCall(MeshIBGetGhosts_Internal(fd->mesh, &ghosts));
  PetscCall(PetscMalloc1(ibg->nrec, &ibg->w));
  N0 = fd->N[0];
  N1 = fd->dim > 1 ? fd->N[1] : 1;
  for (r = 0; r < ibg->nrec; ++r) {
    PetscCall(ComputeWeights_Private(fd, &ghosts[r], ibg->w[r], &ok));
    if (!ok) key = PetscMin(key, (ghosts[r].k * N1 + ghosts[r].j) * N0 + ghosts[r].i);
  }
  /* Every rank raises the error of the first failing ghost in global (k, j, i) order */
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &key, 1, MPIU_INT, MPI_MIN, comm));
  PetscCheck(key == PETSC_INT_MAX, comm, PETSC_ERR_USER, "rank-deficient ghost fit at (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ")", key % N0, (key / N0) % N1, key / (N0 * N1));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Fit node index, moved by a period into the local ghosted range when it lies outside it and its periodic image lies
   inside */
static PetscErrorCode WrapIndex_Private(FlucaFD fd, const PetscInt nb[], PetscInt q[])
{
  PetscInt d, gxs, gxm, gxe;

  PetscFunctionBegin;
  for (d = 0; d < 3; ++d) {
    q[d] = nb[d];
    if (d >= fd->dim || !fd->periodic[d]) continue;
    PetscCall(FlucaFDGetGhostCorners_Internal(fd, d, PETSC_FALSE, &gxs, &gxm, &gxe));
    if (q[d] < gxs && q[d] + fd->N[d] < gxs + gxm) q[d] += fd->N[d];
    else if (q[d] >= gxs + gxm && q[d] - fd->N[d] >= gxs) q[d] -= fd->N[d];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDGetStencilRaw_IBGhost(FlucaFD fd, PetscInt i, PetscInt j, PetscInt k, PetscBool pattern, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  FlucaFD_IBGhost    *ibg = (FlucaFD_IBGhost *)fd->data;
  const MeshIBGhost  *rec, *ghosts;
  const PetscReal    *w;
  PetscInt            n, q[3];
  MeshIBPointType     type;
  FlucaFDStencilPoint pt = {0};

  PetscFunctionBegin;
  *npoints = 0;
  PetscCall(MeshGetIBPointType(fd->mesh, DMSTAG_ELEMENT, i, j, k, &type)); /* FLUID everywhere when the Mesh has no bodies */
  if (type == MESH_IB_FLUID) PetscFunctionReturn(PETSC_SUCCESS);

  pt.loc = DMSTAG_ELEMENT;
  if (type == MESH_IB_SOLID) {
    /* Dirichlet: the body velocity at the cell centre; Neumann: no row */
    if (ibg->neumann) PetscFunctionReturn(PETSC_SUCCESS);
    pt.type          = FLUCAFD_STENCIL_IB;
    pt.i             = i;
    pt.j             = j;
    pt.k             = k;
    pt.c             = ibg->vel_comp;
    pt.boundary_face = -1;
    pt.v             = 1.;
    PetscCall(FlucaFDAddStencilPoint_Internal(&pt, npoints, points));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscCall(MeshIBGetGhost_Internal(fd->mesh, i, j, k, &rec));
  PetscCheck(rec, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "No ghost record at (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT "): FLUCAFDIBGHOST rows exist only at owned ghost cells, so use it as the outermost operator, a summand, or a FLUCAFDIBSELECT operand, not as an inner operand", i, j, k);
  PetscCall(MeshIBGetGhosts_Internal(fd->mesh, &ghosts));
  w       = ibg->w[rec - ghosts];
  pt.type = FLUCAFD_STENCIL_GRID;
  pt.c    = fd->input_c;
  for (n = 0; n < rec->nnb; ++n) {
    PetscCall(WrapIndex_Private(fd, rec->nb[n], q));
    pt.i = q[0];
    pt.j = q[1];
    pt.k = q[2];
    pt.v = w[n];
    PetscCall(FlucaFDAddStencilPoint_Internal(&pt, npoints, points));
  }
  pt.type          = FLUCAFD_STENCIL_IB;
  pt.i             = i;
  pt.j             = j;
  pt.k             = k;
  pt.c             = ibg->neumann ? fd->output_c : ibg->vel_comp;
  pt.boundary_face = 0;
  pt.src           = fd;
  pt.v             = w[rec->nnb];
  PetscCall(FlucaFDAddStencilPoint_Internal(&pt, npoints, points));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* g = accel_scale (a_b . n) at the wall intercept of rec, with a_b = dv_b/dt + (v_b . grad) v_b the Lagrangian
   acceleration of the ghost's body. grad v_b is a central difference with step FLUCAFD_IBGHOST_GRAD_STEP times the
   ghost's smallest cell width, exact for rigid motion up to rounding. */
static PetscErrorCode BodyAccelerationDatum_Private(FlucaFD fd, const MeshIBGhost *rec, PetscReal t, PetscScalar *g)
{
  FlucaFD_IBGhost *ibg = (FlucaFD_IBGhost *)fd->data;
  PetscInt         dim = fd->dim, d, e;
  PetscReal        h, xp[3], xm[3];
  PetscScalar      a[3], v[3], vp[3], vm[3];

  PetscFunctionBegin;
  PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, rec->body, t, rec->x_w, PETSC_TRUE, a));
  PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, rec->body, t, rec->x_w, PETSC_FALSE, v));
  PetscCall(CellWidth_Private(fd, rec, &h));
  h *= FLUCAFD_IBGHOST_GRAD_STEP;
  for (e = 0; e < dim; ++e) {
    for (d = 0; d < 3; ++d) xp[d] = xm[d] = rec->x_w[d];
    xp[e] += h;
    xm[e] -= h;
    PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, rec->body, t, xp, PETSC_FALSE, vp));
    PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, rec->body, t, xm, PETSC_FALSE, vm));
    for (d = 0; d < dim; ++d) a[d] += v[e] * (vp[d] - vm[d]) / (2. * h);
  }
  *g = 0.;
  for (d = 0; d < dim; ++d) *g += a[d] * rec->normal[d];
  *g *= ibg->accel_scale;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Wall datum g of the owned ghost cell (i, j, k), or its time derivative */
PetscErrorCode FlucaFDIBGhostEvaluateDatum_Internal(FlucaFD fd, PetscReal t, PetscInt i, PetscInt j, PetscInt k, PetscBool dot, PetscScalar *g)
{
  FlucaFD_IBGhost   *ibg = (FlucaFD_IBGhost *)fd->data;
  const MeshIBGhost *rec;
  PetscScalar        u[3], vp, vm;
  PetscReal          h;

  PetscFunctionBegin;
  PetscCall(MeshIBGetGhost_Internal(fd->mesh, i, j, k, &rec));
  PetscCheck(rec, PETSC_COMM_SELF, PETSC_ERR_PLIB, "No ghost record at (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ")", i, j, k);
  if (!ibg->neumann) {
    PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, rec->body, t, rec->x_w, dot, u));
    *g = u[ibg->vel_comp];
  } else if (ibg->accel) {
    if (!dot) PetscCall(BodyAccelerationDatum_Private(fd, rec, t, g));
    else {
      /* Scale step to avoid cancellation when |t| >> 1, as for domain boundary values */
      h = FLUCAFD_FD_DOT_STEP * (PetscAbsReal(t) > 1. ? PetscAbsReal(t) : 1.);
      PetscCall(BodyAccelerationDatum_Private(fd, rec, t + h, &vp));
      PetscCall(BodyAccelerationDatum_Private(fd, rec, t - h, &vm));
      *g = (vp - vm) / (2. * h);
    }
  } else if (!dot) {
    if (ibg->fn) PetscCall(ibg->fn(fd->dim, t, rec->x_w, ibg->fn_ctx, g));
    else *g = 0.;
  } else if (ibg->fn_dot) {
    PetscCall(ibg->fn_dot(fd->dim, t, rec->x_w, ibg->fn_dot_ctx, g));
  } else if (ibg->fn) {
    /* Scale step to avoid cancellation when |t| >> 1, as for domain boundary values */
    h = FLUCAFD_FD_DOT_STEP * (PetscAbsReal(t) > 1. ? PetscAbsReal(t) : 1.);
    PetscCall(ibg->fn(fd->dim, t + h, rec->x_w, ibg->fn_ctx, &vp));
    PetscCall(ibg->fn(fd->dim, t - h, rec->x_w, ibg->fn_ctx, &vm));
    *g = (vp - vm) / (2. * h);
  } else *g = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDView_IBGhost(FlucaFD fd, PetscViewer viewer)
{
  FlucaFD_IBGhost *ibg = (FlucaFD_IBGhost *)fd->data;
  PetscBool        isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (!isascii) PetscFunctionReturn(PETSC_SUCCESS);
  if (ibg->accel) PetscCall(PetscViewerASCIIPrintf(viewer, "  Wall condition: Neumann, body acceleration . n scaled by %g\n", (double)PetscRealPart(ibg->accel_scale)));
  else if (ibg->neumann) PetscCall(PetscViewerASCIIPrintf(viewer, "  Wall condition: Neumann%s\n", ibg->fn ? "" : " (zero)"));
  else PetscCall(PetscViewerASCIIPrintf(viewer, "  Wall condition: Dirichlet, body velocity component %" PetscInt_FMT "\n", ibg->vel_comp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDDestroy_IBGhost(FlucaFD fd)
{
  FlucaFD_IBGhost *ibg = (FlucaFD_IBGhost *)fd->data;

  PetscFunctionBegin;
  PetscCall(PetscFree(ibg->w));
  PetscCall(PetscFree(fd->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDCreate_IBGhost(FlucaFD fd)
{
  FlucaFD_IBGhost *ibg;

  PetscFunctionBegin;
  PetscCall(PetscNew(&ibg));
  ibg->neumann  = PETSC_FALSE;
  ibg->vel_comp = 0;

  fd->data               = (void *)ibg;
  fd->ops->setup         = FlucaFDSetUp_IBGhost;
  fd->ops->getstencilraw = FlucaFDGetStencilRaw_IBGhost;
  fd->ops->destroy       = FlucaFDDestroy_IBGhost;
  fd->ops->view          = FlucaFDView_IBGhost;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Ghost-cell extension of component c at cell centres: at an owned GHOST cell it outputs the value there of the
   least-squares quadratic fitted to the FLUID cells near the cell's image point, with the wall condition imposed
   exactly, as sum_k w_k u_k + w_b g. g is the wall datum, a FLUCAFD_STENCIL_IB point that FlucaFDApply() evaluates and
   FlucaFDGetOperator() skips. Dirichlet (the default) takes g from the body velocity component c; at SOLID cells it
   outputs that body velocity at the cell centre. FLUID rows are empty.
   Rows exist only at owned ghost cells: use it as the outermost operator, a summand, or a FLUCAFDIBSELECT operand, not
   as an inner operand. The extension of a field is Select(I, G, G) with I the identity; the system rows of a physical
   operator L are Select(L, Sum(I, Scale(G, -1)), Sum(I, Scale(G, -1))). */
PetscErrorCode FlucaFDIBGhostCreate(Mesh mesh, PetscInt c, FlucaFD *fd)
{
  MPI_Comm comm;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(mesh, MESH_CLASSID, 1);
  PetscAssertPointer(fd, 3);
  PetscCall(PetscObjectGetComm((PetscObject)mesh, &comm));
  PetscCall(FlucaFDCreate(comm, fd));
  PetscCall(FlucaFDSetType(*fd, FLUCAFDIBGHOST));
  PetscCall(FlucaFDSetMesh(*fd, mesh));
  PetscCall(FlucaFDSetInputLocation(*fd, DMSTAG_ELEMENT, c));
  PetscCall(FlucaFDSetOutputLocation(*fd, DMSTAG_ELEMENT, c));
  PetscCall(FlucaFDIBGhostSetDirichlet(*fd, c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Wall value: the body velocity component vel_comp */
PetscErrorCode FlucaFDIBGhostSetDirichlet(FlucaFD fd, PetscInt vel_comp)
{
  FlucaFD_IBGhost *ibg;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDIBGHOST);
  PetscValidLogicalCollectiveInt(fd, vel_comp, 2);
  PetscCheck(!fd->setupcalled, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Cannot change the wall condition after FlucaFDSetUp()");
  ibg           = (FlucaFD_IBGhost *)fd->data;
  ibg->neumann  = PETSC_FALSE;
  ibg->accel    = PETSC_FALSE;
  ibg->vel_comp = vel_comp;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Wall value of n . grad u, with n the unit wall normal pointing into the fluid: fn(x, t) at the wall intercept, zero
   when fn is NULL. fn_dot is its time derivative; NULL takes a finite difference, as for domain boundary values. */
PetscErrorCode FlucaFDIBGhostSetNeumann(FlucaFD fd, FlucaFDBCValueFn *fn, void *ctx, FlucaFDBCValueFn *fn_dot, void *dot_ctx)
{
  FlucaFD_IBGhost *ibg;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDIBGHOST);
  PetscCheck(!fd->setupcalled, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Cannot change the wall condition after FlucaFDSetUp()");
  ibg             = (FlucaFD_IBGhost *)fd->data;
  ibg->neumann    = PETSC_TRUE;
  ibg->accel      = PETSC_FALSE;
  ibg->fn         = fn;
  ibg->fn_ctx     = ctx;
  ibg->fn_dot     = fn_dot;
  ibg->fn_dot_ctx = dot_ctx;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Wall value of n . grad u: scale (a_b . n) at the wall intercept, with n the unit wall normal pointing into the fluid and
   a_b = dv_b/dt + (v_b . grad) v_b the Lagrangian acceleration of the ghost's body. With scale = -rho on the pressure,
   this is the wall-acceleration part of the normal momentum equation, dp/dn = -rho a_b . n. Before FlucaFDSetUp() it
   selects this wall condition; afterwards it is allowed only when this wall condition is selected, and then it changes
   only the scale, not the weights. */
PetscErrorCode FlucaFDIBGhostSetNeumannBodyAcceleration(FlucaFD fd, PetscScalar scale)
{
  FlucaFD_IBGhost *ibg;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDIBGHOST);
  PetscValidLogicalCollectiveScalar(fd, scale, 2);
  ibg = (FlucaFD_IBGhost *)fd->data;
  PetscCheck(!fd->setupcalled || ibg->accel, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Cannot change the wall condition after FlucaFDSetUp(); only the scale of a body acceleration wall condition may change");
  ibg->neumann     = PETSC_TRUE;
  ibg->accel       = PETSC_TRUE;
  ibg->accel_scale = scale;
  ibg->fn          = NULL;
  ibg->fn_ctx      = NULL;
  ibg->fn_dot      = NULL;
  ibg->fn_dot_ctx  = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}
