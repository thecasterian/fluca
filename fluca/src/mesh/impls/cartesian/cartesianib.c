#include <fluca/private/meshimpl.h>
#include <petscdmstag.h>

/* Sample every body added after MeshLoad() on every ghosted point of l->loc; keep the minimum and its body id */
static PetscErrorCode SampleLocation_Private(Mesh mesh, const MeshIBLocation *l, PetscScalar arr[])
{
  MeshIB          *ib       = &mesh->ib;
  const PetscReal *coord[3] = {NULL, NULL, NULL};
  PetscInt         n[3]     = {1, 1, 1};
  PetscReal       *phi;
  PetscInt         d, b, i, j, k, idx;
  PetscReal        p;

  PetscFunctionBegin;
  for (d = 0; d < mesh->dim; ++d) {
    n[d]     = ib->gn[d];
    coord[d] = ib->coord[d][MeshIBIsFaceInDir_Private(l->loc, d) ? 1 : 0];
  }
  PetscCall(PetscMalloc1(n[0] * n[1] * n[2], &phi));
  for (b = ib->nloaded; b < ib->nbodies; ++b) {
    PetscCall(IBBodySample_Internal(ib->bodies[b], mesh->dim, n, coord, phi));
    for (k = 0; k < n[2]; ++k)
      for (j = 0; j < n[1]; ++j)
        for (i = 0; i < n[0]; ++i) {
          PetscCall(MeshIBGetLocalIndex_Internal(mesh, l, ib->gx[0] + i, ib->gx[1] + j, ib->gx[2] + k, &idx));
          p = phi[(k * n[1] + j) * n[0] + i];
          if (b == 0 || p < PetscRealPart(arr[idx])) {
            arr[idx]         = p;
            ib->body_id[idx] = (int8_t)b;
          }
        }
  }
  PetscCall(PetscFree(phi));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Element-centre and face coordinates of every index in the dm_phi ghosted range of each direction. The owned product
   coordinates of mesh->dm (faces 0..N, centres 0..N-1) are gathered to every rank once; periodic directions repeat them
   shifted by whole periods, non-periodic ones extend them by the edge spacing. */
static PetscErrorCode GatherCoordinates_Private(Mesh mesh)
{
  MeshIB             *ib = &mesh->ib;
  MPI_Comm            comm;
  const PetscScalar **arr[3] = {NULL, NULL, NULL};
  PetscInt            x[3], m[3], slot_face, slot_elem, d, i, n, p, q, r, N;
  Vec                 v, all;
  VecScatter          scatter;
  const PetscScalar  *a;
  PetscReal           L, hlo, hhi;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)mesh, &comm));
  PetscCall(DMStagGetCorners(mesh->dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateArraysRead(mesh->dm, &arr[0], &arr[1], &arr[2]));
  PetscCall(DMStagGetProductCoordinateLocationSlot(mesh->dm, DMSTAG_LEFT, &slot_face));
  PetscCall(DMStagGetProductCoordinateLocationSlot(mesh->dm, DMSTAG_ELEMENT, &slot_elem));
  for (d = 0; d < mesh->dim; ++d) {
    N = ib->N[d];
    /* Entries 0..N: faces; N + 1 + i: centre i. Ranks that share a range in direction d insert the same values. The
       rank holding the last cell also holds face N, owned when non-periodic and a ghost when periodic. */
    PetscCall(VecCreateMPI(comm, PETSC_DECIDE, 2 * N + 1, &v));
    for (i = x[d]; i < x[d] + m[d]; ++i) {
      PetscCall(VecSetValue(v, i, arr[d][i][slot_face], INSERT_VALUES));
      PetscCall(VecSetValue(v, N + 1 + i, arr[d][i][slot_elem], INSERT_VALUES));
    }
    if (x[d] + m[d] == N) PetscCall(VecSetValue(v, N, arr[d][N][slot_face], INSERT_VALUES));
    PetscCall(VecAssemblyBegin(v));
    PetscCall(VecAssemblyEnd(v));
    PetscCall(VecScatterCreateToAll(v, &scatter, &all));
    PetscCall(VecScatterBegin(scatter, v, all, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(scatter, v, all, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecGetArrayRead(all, &a));
    PetscCall(PetscMalloc1(ib->gn[d], &ib->coord[d][0]));
    PetscCall(PetscMalloc1(ib->gn[d], &ib->coord[d][1]));
    ib->face_lo[d] = PetscRealPart(a[0]);
    ib->face_hi[d] = PetscRealPart(a[N]);
    L              = PetscRealPart(a[N] - a[0]);
    hlo            = PetscRealPart(a[1] - a[0]);
    hhi            = PetscRealPart(a[N] - a[N - 1]);
    for (n = 0; n < ib->gn[d]; ++n) {
      p = ib->gx[d] + n;
      if (ib->periodic[d]) {
        q                  = p >= 0 ? p / N : -((-p + N - 1) / N);
        r                  = p - q * N;
        ib->coord[d][1][n] = PetscRealPart(a[r]) + q * L;
        ib->coord[d][0][n] = PetscRealPart(a[N + 1 + r]) + q * L;
      } else {
        if (p < 0) ib->coord[d][1][n] = PetscRealPart(a[0]) + p * hlo;
        else if (p > N) ib->coord[d][1][n] = PetscRealPart(a[N]) + (p - N) * hhi;
        else ib->coord[d][1][n] = PetscRealPart(a[p]);
        if (p < 0) ib->coord[d][0][n] = PetscRealPart(a[N + 1]) + p * hlo;
        else if (p >= N) ib->coord[d][0][n] = PetscRealPart(a[2 * N]) + (p - N + 1) * hhi;
        else ib->coord[d][0][n] = PetscRealPart(a[N + 1 + p]);
      }
    }
    PetscCall(VecRestoreArrayRead(all, &a));
    PetscCall(VecScatterDestroy(&scatter));
    PetscCall(VecDestroy(&all));
    PetscCall(VecDestroy(&v));
  }
  PetscCall(DMStagRestoreProductCoordinateArraysRead(mesh->dm, &arr[0], &arr[1], &arr[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Least squares min |A c - b| by Householder QR; A (m x n, row major, m >= n) and b are overwritten. *ok is false when
   a column is (numerically) dependent on the previous ones. */
static PetscErrorCode LeastSquares_Private(PetscInt m, PetscInt n, PetscReal A[], PetscReal b[], PetscReal c[], PetscBool *ok)
{
  PetscInt  i, j, l;
  PetscReal norm, alpha, vtv, dot, amax = 0.;

  PetscFunctionBegin;
  *ok = PETSC_FALSE;
  if (m < n) PetscFunctionReturn(PETSC_SUCCESS);
  for (i = 0; i < m * n; ++i) amax = PetscMax(amax, PetscAbsReal(A[i]));
  for (j = 0; j < n; ++j) {
    norm = 0.;
    for (i = j; i < m; ++i) norm += A[i * n + j] * A[i * n + j];
    norm = PetscSqrtReal(norm);
    if (norm <= 1e-12 * amax) PetscFunctionReturn(PETSC_SUCCESS);
    alpha = A[j * n + j] > 0. ? -norm : norm;
    /* v = column j below the diagonal with v_j = A_jj - alpha, kept in place of the column */
    A[j * n + j] -= alpha;
    vtv = 0.;
    for (i = j; i < m; ++i) vtv += A[i * n + j] * A[i * n + j];
    for (l = j + 1; l < n; ++l) {
      dot = 0.;
      for (i = j; i < m; ++i) dot += A[i * n + j] * A[i * n + l];
      for (i = j; i < m; ++i) A[i * n + l] -= 2. * dot / vtv * A[i * n + j];
    }
    dot = 0.;
    for (i = j; i < m; ++i) dot += A[i * n + j] * b[i];
    for (i = j; i < m; ++i) b[i] -= 2. * dot / vtv * A[i * n + j];
    A[j * n + j] = alpha;
  }
  for (j = n - 1; j >= 0; --j) {
    c[j] = b[j];
    for (l = j + 1; l < n; ++l) c[j] -= A[j * n + l] * c[l];
    c[j] /= A[j * n + j];
  }
  *ok = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Full quadratic monomials of y and their gradients (either may be NULL): 1, y_d, then y_d y_e for d <= e */
static void Monomials_Private(PetscInt dim, const PetscReal y[], PetscReal f[], PetscReal g[][3], PetscInt *nterms)
{
  PetscInt n = 0, d, e, a;

  if (f) f[n] = 1.;
  if (g)
    for (a = 0; a < 3; ++a) g[n][a] = 0.;
  ++n;
  for (d = 0; d < dim; ++d, ++n) {
    if (f) f[n] = y[d];
    if (g)
      for (a = 0; a < 3; ++a) g[n][a] = a == d ? 1. : 0.;
  }
  for (d = 0; d < dim; ++d)
    for (e = d; e < dim; ++e, ++n) {
      if (f) f[n] = y[d] * y[e];
      if (g)
        for (a = 0; a < 3; ++a) g[n][a] = (a == d ? y[e] : 0.) + (a == e ? y[d] : 0.);
    }
  *nterms = n;
}

#define MESH_IB_FIT_MAX_POINTS (27 * MESH_IB_MAX_LOC)
#define MESH_IB_FIT_MAX_TERMS  10

/* Wall intercept and normal from a quadratic fit of the sampled phi at every on-grid location within index distance 1
   of the ghost g, projected by Newton from x_g. *ok is false when the fit is singular, Newton does not converge, or the
   root lies farther than 1.5 h_d from x_g along any axis d, h_d being the ghost cell's width along d. */
static PetscErrorCode FitIntercept_Private(Mesh mesh, const PetscInt g[], const PetscReal xg[], PetscReal hg, MeshIBGhost *rec, PetscBool *ok)
{
  const MeshIB *ib = &mesh->ib;
  PetscInt      n, m = 0, nc, off[3], q[3], d, it, idx;
  PetscReal     A[MESH_IB_FIT_MAX_POINTS * MESH_IB_FIT_MAX_TERMS], b[MESH_IB_FIT_MAX_POINTS], c[MESH_IB_FIT_MAX_TERMS], f[MESH_IB_FIT_MAX_TERMS], grad[MESH_IB_FIT_MAX_TERMS][3];
  PetscReal     x[3], y[3] = {0., 0., 0.}, P, gP[3], gg, tol, phimax = 0.;
  PetscBool     on, fitted;

  PetscFunctionBegin;
  *ok = PETSC_FALSE;
  Monomials_Private(mesh->dim, y, NULL, NULL, &nc);
  for (n = 0; n < ib->nloc; ++n)
    for (off[2] = mesh->dim > 2 ? -1 : 0; off[2] <= (mesh->dim > 2 ? 1 : 0); ++off[2])
      for (off[1] = -1; off[1] <= 1; ++off[1])
        for (off[0] = -1; off[0] <= 1; ++off[0]) {
          on = PETSC_TRUE;
          for (d = 0; d < 3; ++d) {
            q[d] = g[d] + (d < mesh->dim ? off[d] : 0);
            if (d < mesh->dim) {
              PetscBool o;

              PetscCall(MeshIBIsOnGrid_Internal(mesh, ib->locs[n].loc, d, q[d], &o));
              on = (PetscBool)(on && o);
            }
          }
          if (!on) continue;
          PetscCall(MeshIBGetLocalIndex_Internal(mesh, &ib->locs[n], q[0], q[1], q[2], &idx));
          PetscCall(MeshIBGetPointCoordinate_Internal(mesh, ib->locs[n].loc, q[0], q[1], q[2], x));
          for (d = 0; d < mesh->dim; ++d) y[d] = (x[d] - xg[d]) / hg;
          Monomials_Private(mesh->dim, y, &A[m * nc], NULL, &nc);
          b[m]   = PetscRealPart(ib->arr_phi[idx]);
          phimax = PetscMax(phimax, PetscAbsReal(b[m]));
          ++m;
        }
  PetscCall(LeastSquares_Private(m, nc, A, b, c, &fitted));
  if (!fitted) PetscFunctionReturn(PETSC_SUCCESS);

  tol = 1e-13 * phimax;
  for (d = 0; d < 3; ++d) y[d] = 0.;
  for (it = 0; it <= 20; ++it) {
    Monomials_Private(mesh->dim, y, f, grad, &nc);
    P  = 0.;
    gg = 0.;
    for (d = 0; d < 3; ++d) gP[d] = 0.;
    for (n = 0; n < nc; ++n) {
      P += c[n] * f[n];
      for (d = 0; d < mesh->dim; ++d) gP[d] += c[n] * grad[n][d];
    }
    for (d = 0; d < mesh->dim; ++d) gg += gP[d] * gP[d];
    if (PetscAbsReal(P) <= tol) break;
    if (it == 20 || gg == 0.) PetscFunctionReturn(PETSC_SUCCESS);
    for (d = 0; d < mesh->dim; ++d) y[d] -= P * gP[d] / gg;
  }
  if (gg == 0.) PetscFunctionReturn(PETSC_SUCCESS);
  for (d = 0; d < mesh->dim; ++d) {
    PetscReal hd = ib->coord[d][1][g[d] + 1 - ib->gx[d]] - ib->coord[d][1][g[d] - ib->gx[d]];

    if (PetscAbsReal(hg * y[d]) > 1.5 * hd) PetscFunctionReturn(PETSC_SUCCESS);
  }
  gg = PetscSqrtReal(gg);
  for (d = 0; d < mesh->dim; ++d) {
    rec->x_w[d]    = xg[d] + hg * y[d];
    rec->normal[d] = gP[d] / gg;
  }
  *ok = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Wall intercept at the nearest linear-root crossing toward a FLUID star neighbour; normal from the central-difference
   (one-sided at the domain edge) gradient of the element phi, or the sum of the fluid directions where that vanishes */
static PetscErrorCode FallbackIntercept_Private(Mesh mesh, const PetscInt g[], const PetscReal xg[], PetscReal phig, MeshIBGhost *rec, PetscBool *degenerate, PetscBool *found)
{
  const MeshIB         *ib   = &mesh->ib;
  const MeshIBLocation *elem = &ib->locs[0];
  PetscInt              d, s, q[3], idx;
  PetscReal             phin[2], xn[2][3], theta, dist, best = PETSC_MAX_REAL, norm = 0., dirs[3] = {0., 0., 0.};
  PetscBool             on;

  PetscFunctionBegin;
  for (d = 0; d < 3; ++d) rec->normal[d] = 0.;
  for (d = 0; d < mesh->dim; ++d) {
    for (s = 0; s < 2; ++s) {
      q[0] = g[0];
      q[1] = g[1];
      q[2] = g[2];
      q[d] += s ? 1 : -1;
      PetscCall(MeshIBIsOnGrid_Internal(mesh, DMSTAG_ELEMENT, d, q[d], &on));
      if (!on) q[d] = g[d];
      PetscCall(MeshIBGetLocalIndex_Internal(mesh, elem, q[0], q[1], q[2], &idx));
      phin[s] = PetscRealPart(ib->arr_phi[idx]);
      PetscCall(MeshIBGetPointCoordinate_Internal(mesh, DMSTAG_ELEMENT, q[0], q[1], q[2], xn[s]));
      if (!on || phin[s] < 0.) continue;
      dirs[d] += s ? 1. : -1.;
      theta = phig / (phig - phin[s]);
      dist  = theta * PetscAbsReal(xn[s][d] - xg[d]);
      if (dist < best) {
        best = dist;
        PetscCall(PetscArraycpy(rec->x_w, xg, 3));
        rec->x_w[d] = xg[d] + theta * (xn[s][d] - xg[d]);
      }
    }
    if (xn[1][d] > xn[0][d]) rec->normal[d] = (phin[1] - phin[0]) / (xn[1][d] - xn[0][d]);
    norm += rec->normal[d] * rec->normal[d];
  }
  *found      = (PetscBool)(best < PETSC_MAX_REAL);
  norm        = PetscSqrtReal(norm);
  *degenerate = (PetscBool)(norm < 1e-12);
  if (*degenerate) {
    for (d = 0; d < 3; ++d) rec->normal[d] = dirs[d];
    norm = 0.;
    for (d = 0; d < mesh->dim; ++d) norm += rec->normal[d] * rec->normal[d];
    norm = PetscSqrtReal(norm);
  }
  if (norm > 0.)
    for (d = 0; d < mesh->dim; ++d) rec->normal[d] /= norm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Per-ghost failures, raised collectively by BuildGhostRecords_Private */
#define MESH_IB_FAIL_THIN    0
#define MESH_IB_FAIL_FEW     1
#define MESH_IB_FAIL_IMAGE   2
#define MESH_IB_FAIL_NOFLUID 3
#define MESH_IB_FAIL_WIDTH   4

typedef struct {
  PetscReal dist;
  PetscInt  p[3];
} Candidate;

/* Nearer first, ties by (k, j, i) */
static PetscBool CandidateBefore_Private(const Candidate *a, const Candidate *b)
{
  if (a->dist != b->dist) return (PetscBool)(a->dist < b->dist);
  if (a->p[2] != b->p[2]) return (PetscBool)(a->p[2] < b->p[2]);
  if (a->p[1] != b->p[1]) return (PetscBool)(a->p[1] < b->p[1]);
  return (PetscBool)(a->p[0] < b->p[0]);
}

/* Fit nodes of a record: the nearest FLUID elements to x_i within index distance 2 of the cell containing x_i. Returns
   the number of candidates found, which may be below the minimum. *code is 0 on success, MESH_IB_FAIL_IMAGE when the
   image point lies too far, MESH_IB_FAIL_WIDTH when a fit node lies beyond the gather width. */
static PetscErrorCode FindFitNodes_Private(Mesh mesh, const PetscInt g[], MeshIBGhost *rec, PetscInt *ncand, PetscInt *code)
{
  const MeshIB         *ib   = &mesh->ib;
  const MeshIBLocation *elem = &ib->locs[0];
  PetscInt              c[3] = {0, 0, 0}, off[3], q[3], d, n, l, idx, reach = MESH_IB_GATHER_WIDTH - 2, nmax = mesh->dim == 2 ? 12 : MESH_IB_MAX_NEIGHBORS;
  PetscReal             x[3], lo, hi;
  PetscBool             on, found;
  Candidate             cand[125], t;

  PetscFunctionBegin;
  for (d = 0; d < mesh->dim; ++d) {
    found = PETSC_FALSE;
    /* An image point beyond a non-periodic domain takes the nearest in-domain cell; the local range holds no points
       beyond it */
    if (!ib->periodic[d] && rec->x_i[d] < ib->face_lo[d]) {
      c[d]  = 0;
      found = (PetscBool)(PetscAbsInt(g[d]) <= reach);
    } else if (!ib->periodic[d] && rec->x_i[d] >= ib->face_hi[d]) {
      c[d]  = ib->N[d] - 1;
      found = (PetscBool)(PetscAbsInt(ib->N[d] - 1 - g[d]) <= reach);
    }
    for (n = PetscMax(g[d] - reach, ib->gx[d]); n <= PetscMin(g[d] + reach, ib->gx[d] + ib->gn[d] - 2) && !found; ++n) {
      lo = ib->coord[d][1][n - ib->gx[d]];
      hi = ib->coord[d][1][n + 1 - ib->gx[d]];
      if (lo <= rec->x_i[d] && rec->x_i[d] < hi) {
        c[d]  = n;
        found = PETSC_TRUE;
      }
    }
    if (!found) {
      *code = MESH_IB_FAIL_IMAGE;
      PetscFunctionReturn(PETSC_SUCCESS);
    }
  }
  *code  = 0;
  *ncand = 0;
  for (off[2] = mesh->dim > 2 ? -2 : 0; off[2] <= (mesh->dim > 2 ? 2 : 0); ++off[2])
    for (off[1] = -2; off[1] <= 2; ++off[1])
      for (off[0] = -2; off[0] <= 2; ++off[0]) {
        on = PETSC_TRUE;
        for (d = 0; d < 3; ++d) {
          q[d] = c[d] + (d < mesh->dim ? off[d] : 0);
          if (d < mesh->dim) {
            PetscBool o;

            PetscCall(MeshIBIsOnGrid_Internal(mesh, DMSTAG_ELEMENT, d, q[d], &o));
            on = (PetscBool)(on && o);
          }
        }
        if (!on) continue;
        PetscCall(MeshIBGetLocalIndex_Internal(mesh, elem, q[0], q[1], q[2], &idx));
        if (PetscRealPart(ib->arr_phi[idx]) < 0.) continue;
        PetscCall(MeshIBGetPointCoordinate_Internal(mesh, DMSTAG_ELEMENT, q[0], q[1], q[2], x));
        t.dist = 0.;
        for (d = 0; d < 3; ++d) {
          t.p[d] = q[d];
          t.dist += (x[d] - rec->x_i[d]) * (x[d] - rec->x_i[d]);
        }
        /* Insertion sort */
        for (l = *ncand; l > 0 && CandidateBefore_Private(&t, &cand[l - 1]); --l) cand[l] = cand[l - 1];
        cand[l] = t;
        ++*ncand;
      }
  rec->nnb = PetscMin(*ncand, nmax);
  for (n = 0; n < rec->nnb; ++n)
    for (d = 0; d < 3; ++d) {
      rec->nb[n][d] = cand[n].p[d];
      if (PetscAbsInt(cand[n].p[d] - g[d]) > MESH_IB_GATHER_WIDTH) *code = MESH_IB_FAIL_WIDTH;
    }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Record the first failure of this rank: its global (k, j, i) key, the failure code, the ghost and one datum */
static void SetFail_Private(const MeshIB *ib, const PetscInt p[], PetscInt code, PetscInt info, PetscInt *key, PetscInt fail[])
{
  *key    = (p[2] * ib->N[1] + p[1]) * ib->N[0] + p[0];
  fail[0] = code;
  fail[1] = p[0];
  fail[2] = p[1];
  fail[3] = p[2];
  fail[4] = info;
}

/* One record per owned GHOST element. Every per-ghost failure (thin body, too few fit nodes, image point too far, and
   the internal checks) is raised collectively: every rank raises the error of the first failing ghost in global
   (k, j, i) order, so no rank is left waiting in the reduction. */
static PetscErrorCode BuildGhostRecords_Private(Mesh mesh)
{
  MeshIB         *ib   = &mesh->ib;
  MeshIBLocation *elem = &ib->locs[0];
  MPI_Comm        comm;
  PetscInt        s[3], e[3], m[3], p[3], q[3], d, side, idx, nidx, ncand, code, minfluid = mesh->dim == 2 ? 9 : 20;
  PetscInt        fail[5], key = PETSC_INT_MAX, gkey;
  PetscReal       xg[3], hg, phig;
  PetscBool       on, ok, degenerate, found, fluid[2];
  MeshIBPointType type;
  MeshIBGhost     rec, *grown;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)mesh, &comm));
  PetscCall(PetscHMapICreate(&ib->ghost_map));
  PetscCall(DMStagGetCorners(mesh->dm, &s[0], &s[1], &s[2], &m[0], &m[1], &m[2], NULL, NULL, NULL));
  for (d = 0; d < 3; ++d) {
    if (d >= mesh->dim) {
      s[d] = 0;
      m[d] = 1;
    }
    e[d] = s[d] + m[d];
  }
  for (d = 0; d < 5; ++d) fail[d] = PETSC_INT_MIN;
  /* The loops stop at the first failure */
  for (p[2] = s[2]; p[2] < e[2] && key == PETSC_INT_MAX; ++p[2])
    for (p[1] = s[1]; p[1] < e[1] && key == PETSC_INT_MAX; ++p[1])
      for (p[0] = s[0]; p[0] < e[0] && key == PETSC_INT_MAX; ++p[0]) {
        PetscCall(MeshIBClassify_Internal(mesh, elem, p[0], p[1], p[2], &type));
        if (type != MESH_IB_GHOST) continue;
        PetscCall(PetscMemzero(&rec, sizeof(rec)));
        rec.i = p[0];
        rec.j = p[1];
        rec.k = p[2];
        PetscCall(MeshIBGetLocalIndex_Internal(mesh, elem, p[0], p[1], p[2], &idx));
        phig     = PetscRealPart(ib->arr_phi[idx]);
        rec.body = (PetscInt)ib->body_id[idx];
        PetscCall(MeshIBGetPointCoordinate_Internal(mesh, DMSTAG_ELEMENT, p[0], p[1], p[2], xg));

        /* Intercept and normal; the ghost's smallest cell width scales the fit */
        hg = PETSC_MAX_REAL;
        for (d = 0; d < mesh->dim; ++d) hg = PetscMin(hg, ib->coord[d][1][p[d] + 1 - ib->gx[d]] - ib->coord[d][1][p[d] - ib->gx[d]]);
        degenerate = PETSC_FALSE;
        PetscCall(FitIntercept_Private(mesh, p, xg, hg, &rec, &ok));
        if (!ok) {
          rec.fallback = PETSC_TRUE;
          PetscCall(FallbackIntercept_Private(mesh, p, xg, phig, &rec, &degenerate, &found));
          if (!found) {
            SetFail_Private(ib, p, MESH_IB_FAIL_NOFLUID, 0, &key, fail);
            break;
          }
        }

        /* Thin check: fluid on both sides along axis a, with the wall facing that axis (|n_a| > 0.5, within about 60
           degrees of it) or no usable normal. A convex cusp of a curved body has |n_a| <= h / R, so bodies of radius two
           cells or more pass; slabs and plates within about 60 degrees of an axis are caught, while a plate thinner than
           two cells but more oblique than that passes undetected. */
        for (d = 0; d < mesh->dim; ++d) {
          for (side = 0; side < 2; ++side) {
            q[0] = p[0];
            q[1] = p[1];
            q[2] = p[2];
            q[d] += side ? 1 : -1;
            PetscCall(MeshIBIsOnGrid_Internal(mesh, DMSTAG_ELEMENT, d, q[d], &on));
            fluid[side] = PETSC_FALSE;
            if (!on) continue;
            PetscCall(MeshIBGetLocalIndex_Internal(mesh, elem, q[0], q[1], q[2], &nidx));
            fluid[side] = (PetscBool)(PetscRealPart(ib->arr_phi[nidx]) >= 0.);
          }
          if (fluid[0] && fluid[1] && (degenerate || PetscAbsReal(rec.normal[d]) > 0.5) && key == PETSC_INT_MAX) SetFail_Private(ib, p, MESH_IB_FAIL_THIN, d, &key, fail);
        }
        if (key < PETSC_INT_MAX) break;

        for (d = 0; d < mesh->dim; ++d) rec.x_i[d] = 2. * rec.x_w[d] - xg[d];
        PetscCall(FindFitNodes_Private(mesh, p, &rec, &ncand, &code));
        if (code) {
          SetFail_Private(ib, p, code, 0, &key, fail);
          break;
        }
        if (ncand < minfluid) {
          SetFail_Private(ib, p, MESH_IB_FAIL_FEW, ncand, &key, fail);
          break;
        }
        if (ib->nghost == ib->maxghost) {
          ib->maxghost = ib->maxghost ? 2 * ib->maxghost : 64;
          PetscCall(PetscMalloc1(ib->maxghost, &grown));
          if (ib->nghost) PetscCall(PetscArraycpy(grown, ib->ghosts, ib->nghost));
          PetscCall(PetscFree(ib->ghosts));
          ib->ghosts = grown;
        }
        PetscCall(PetscHMapISet(ib->ghost_map, idx, ib->nghost));
        ib->ghosts[ib->nghost++] = rec;
      }
  PetscCallMPI(MPIU_Allreduce(&key, &gkey, 1, MPIU_INT, MPI_MIN, comm));
  if (gkey == PETSC_INT_MAX) PetscFunctionReturn(PETSC_SUCCESS);
  if (key != gkey)
    for (d = 0; d < 5; ++d) fail[d] = PETSC_INT_MIN;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, fail, 5, MPIU_INT, MPI_MAX, comm));
  PetscCheck(fail[0] != MESH_IB_FAIL_THIN, comm, PETSC_ERR_SUP, "Ghost cell (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") has fluid on both sides along direction %" PetscInt_FMT ": bodies thinner than two cells are not supported", fail[1], fail[2], fail[3], fail[4]);
  PetscCheck(fail[0] != MESH_IB_FAIL_IMAGE, comm, PETSC_ERR_SUP, "Image point of ghost cell (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") lies more than %d cells away", fail[1], fail[2], fail[3], MESH_IB_GATHER_WIDTH - 2);
  PetscCheck(fail[0] != MESH_IB_FAIL_NOFLUID, comm, PETSC_ERR_PLIB, "Ghost cell (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") has no fluid star neighbour", fail[1], fail[2], fail[3]);
  PetscCheck(fail[0] != MESH_IB_FAIL_WIDTH, comm, PETSC_ERR_PLIB, "A fit node of ghost cell (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") is beyond the gather width", fail[1], fail[2], fail[3]);
  SETERRQ(comm, PETSC_ERR_SUP, "Ghost cell (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") has only %" PetscInt_FMT " fluid cells near its image point", fail[1], fail[2], fail[3], fail[4]);
}

/* dm_phi: the element and every face location, one dof each, whatever dofs the mesh DM has, with a box stencil of
   MESH_IB_GATHER_WIDTH so that ghost records read phi without communication. Fails when a rank owns fewer than
   MESH_IB_GATHER_WIDTH cells in a direction. */
PetscErrorCode MeshIBCreatePhiDM_Cartesian(Mesh mesh)
{
  MeshIB        *ib      = &mesh->ib;
  const PetscInt dof2[4] = {0, 1, 1, 0}, dof3[4] = {0, 0, 1, 1};
  PetscInt       nranks[3], d, r;
  const PetscInt *l[3];

  PetscFunctionBegin;
  PetscCheck(mesh->dim == 2 || mesh->dim == 3, PetscObjectComm((PetscObject)mesh), PETSC_ERR_SUP, "ghost-cell immersed boundary needs dimension 2 or 3");
  PetscCall(DMStagGetNumRanks(mesh->dm, &nranks[0], &nranks[1], &nranks[2]));
  PetscCall(DMStagGetOwnershipRanges(mesh->dm, &l[0], &l[1], &l[2]));
  for (d = 0; d < mesh->dim; ++d)
    for (r = 0; r < nranks[d]; ++r) PetscCheck(l[d][r] >= MESH_IB_GATHER_WIDTH, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_SIZ, "the immersed boundary gathers level-set values %d cells beyond each rank, so each rank needs at least %d cells in each direction; rank owns %" PetscInt_FMT " in direction %" PetscInt_FMT, MESH_IB_GATHER_WIDTH, MESH_IB_GATHER_WIDTH, l[d][r], d);
  PetscCall(FlucaDMStagCreateWide_Internal(mesh->dm, mesh->dim == 2 ? dof2 : dof3, MESH_IB_GATHER_WIDTH, &ib->dm_phi));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Body ids loaded by MeshLoad() into every ghosted entry; entries outside a non-periodic domain keep -1. The ids were
   validated collectively when they were read. */
static PetscErrorCode FillLoadedBodyIds_Private(Mesh mesh)
{
  MeshIB            *ib = &mesh->ib;
  Vec                body_local;
  const PetscScalar *arr;
  PetscInt           n, i;

  PetscFunctionBegin;
  PetscCall(DMGetLocalVector(ib->dm_phi, &body_local));
  PetscCall(VecSet(body_local, -1.));
  PetscCall(DMGlobalToLocal(ib->dm_phi, ib->body_loaded, INSERT_VALUES, body_local));
  PetscCall(VecGetLocalSize(body_local, &n));
  PetscCall(VecGetArrayRead(body_local, &arr));
  for (i = 0; i < n; ++i) ib->body_id[i] = (int8_t)PetscFloorReal(PetscRealPart(arr[i]) + 0.5);
  PetscCall(VecRestoreArrayRead(body_local, &arr));
  PetscCall(DMRestoreLocalVector(ib->dm_phi, &body_local));
  PetscCall(VecDestroy(&ib->body_loaded));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Every ghost entry that has an owner (in the domain, periodic images included) takes its owner's phi and body id, so a
   mesh set up from sampled bodies and one set up from loaded values classify identically. Entries outside a non-periodic
   domain have no owner and keep their values (DMGlobalToLocal leaves them untouched). */
static PetscErrorCode RefreshGhosts_Private(Mesh mesh)
{
  MeshIB            *ib = &mesh->ib;
  Vec                body_local, body_global;
  PetscScalar       *warr;
  const PetscScalar *arr;
  PetscInt           n, i;

  PetscFunctionBegin;
  PetscCall(DMLocalToGlobal(ib->dm_phi, ib->phi_local, INSERT_VALUES, ib->phi_global));
  PetscCall(DMGlobalToLocal(ib->dm_phi, ib->phi_global, INSERT_VALUES, ib->phi_local));

  PetscCall(DMGetLocalVector(ib->dm_phi, &body_local));
  PetscCall(DMGetGlobalVector(ib->dm_phi, &body_global));
  PetscCall(VecGetLocalSize(body_local, &n));
  PetscCall(VecGetArray(body_local, &warr));
  for (i = 0; i < n; ++i) warr[i] = (PetscScalar)ib->body_id[i];
  PetscCall(VecRestoreArray(body_local, &warr));
  PetscCall(DMLocalToGlobal(ib->dm_phi, body_local, INSERT_VALUES, body_global));
  PetscCall(DMGlobalToLocal(ib->dm_phi, body_global, INSERT_VALUES, body_local));
  PetscCall(VecGetArrayRead(body_local, &arr));
  for (i = 0; i < n; ++i) ib->body_id[i] = (int8_t)PetscFloorReal(PetscRealPart(arr[i]) + 0.5);
  PetscCall(VecRestoreArrayRead(body_local, &arr));
  PetscCall(DMRestoreGlobalVector(ib->dm_phi, &body_global));
  PetscCall(DMRestoreLocalVector(ib->dm_phi, &body_local));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode MeshSetUpIB_Cartesian(Mesh mesh)
{
  MeshIB                     *ib = &mesh->ib;
  PetscInt                    d, n, nlocal;
  DMBoundaryType              bt[3];
  PetscScalar                *arr;
  const DMStagStencilLocation faces[3] = {DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_BACK};

  PetscFunctionBegin;
  PetscCheck(mesh->dim == 2 || mesh->dim == 3, PetscObjectComm((PetscObject)mesh), PETSC_ERR_SUP, "ghost-cell immersed boundary needs dimension 2 or 3");
  for (n = 0; n < ib->nbodies; ++n) PetscCall(IBBodySetUp(ib->bodies[n]));

  /* Locations: the element and every face location; MeshLoad() creates dm_phi when it loads bodies */
  if (!ib->dm_phi) PetscCall(MeshIBCreatePhiDM_Cartesian(mesh));
  ib->nloc        = 0;
  ib->locs[0].loc = DMSTAG_ELEMENT;
  ++ib->nloc;
  for (d = 0; d < mesh->dim; ++d) ib->locs[ib->nloc++].loc = faces[d];
  for (n = 0; n < ib->nloc; ++n) PetscCall(DMStagGetLocationSlot(ib->dm_phi, ib->locs[n].loc, 0, &ib->locs[n].slot));

  /* Layout and coordinates */
  PetscCall(DMStagGetGhostCorners(ib->dm_phi, &ib->gx[0], &ib->gx[1], &ib->gx[2], &ib->gn[0], &ib->gn[1], &ib->gn[2]));
  PetscCall(DMStagGetEntriesPerElement(ib->dm_phi, &ib->epe));
  PetscCall(DMStagGetGlobalSizes(mesh->dm, &ib->N[0], &ib->N[1], &ib->N[2]));
  PetscCall(DMStagGetBoundaryTypes(mesh->dm, &bt[0], &bt[1], &bt[2]));
  for (d = 0; d < 3; ++d) {
    if (d >= mesh->dim) {
      ib->gx[d]       = 0;
      ib->gn[d]       = 1;
      ib->N[d]        = 1;
      ib->periodic[d] = PETSC_FALSE;
    } else ib->periodic[d] = bt[d] == DM_BOUNDARY_PERIODIC;
  }
  PetscCall(GatherCoordinates_Private(mesh));

  /* phi on every ghosted entry: loaded values first, then the bodies added after MeshLoad() sampled on top, then
     ghosts refreshed from their owners */
  PetscCall(DMCreateLocalVector(ib->dm_phi, &ib->phi_local));
  PetscCall(VecGetLocalSize(ib->phi_local, &nlocal));
  PetscCall(PetscMalloc1(nlocal, &ib->body_id));
  for (n = 0; n < nlocal; ++n) ib->body_id[n] = -1;
  PetscCall(VecSet(ib->phi_local, 1.));
  if (!ib->phi_global) {
    PetscCall(DMCreateGlobalVector(ib->dm_phi, &ib->phi_global));
    PetscCall(PetscObjectSetName((PetscObject)ib->phi_global, "LevelSet"));
  }
  if (ib->nloaded) {
    PetscCall(DMGlobalToLocal(ib->dm_phi, ib->phi_global, INSERT_VALUES, ib->phi_local));
    PetscCall(FillLoadedBodyIds_Private(mesh));
  }
  PetscCall(VecGetArray(ib->phi_local, &arr));
  for (n = 0; n < ib->nloc; ++n) PetscCall(SampleLocation_Private(mesh, &ib->locs[n], arr));
  PetscCall(VecRestoreArray(ib->phi_local, &arr));
  PetscCall(RefreshGhosts_Private(mesh));
  PetscCall(VecGetArrayRead(ib->phi_local, &ib->arr_phi));

  /* Records for owned ghost cells */
  PetscCall(BuildGhostRecords_Private(mesh));
  for (n = 0; n < ib->nbodies; ++n) PetscCall(IBBodyReleaseGeometry_Internal(ib->bodies[n]));
  PetscFunctionReturn(PETSC_SUCCESS);
}
