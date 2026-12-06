#include <fluca/private/flucafdimpl.h>
#include <fluca/private/meshimpl.h>
#include <petscdmda.h>

/* Build the spatial coordinate array for a boundary point */
static PetscErrorCode EvaluateBCCoordinate_Private(FlucaFD fd, PetscInt boundary_face, PetscInt i, PetscInt j, PetscInt k, PetscReal x[])
{
  PetscInt d, idx[FLUCAFD_MAX_DIM], dir;

  PetscFunctionBegin;
  idx[0] = i;
  idx[1] = j;
  idx[2] = k;
  dir    = boundary_face / 2;
  for (d = 0; d < fd->dim; ++d) {
    PetscInt            gxs, gxm, gxe, slot;
    PetscBool           use_face;
    const PetscScalar **arr_coord = fd->arr_coord[d];
    PetscScalar         h_prev, h_next, coord;
    PetscInt            first_face_idx, last_face_idx;
    PetscBool           periodic;
    PetscInt            gxs_face, gxm_face, gxe_face;

    use_face = (d == dir);
    slot     = use_face ? fd->slot_coord_prev : fd->slot_coord_elem;
    PetscCall(FlucaFDGetGhostCorners_Internal(fd, d, use_face, &gxs, &gxm, &gxe));

    periodic = fd->periodic[d];
    PetscCall(FlucaFDGetGhostCorners_Internal(fd, d, PETSC_TRUE, &gxs_face, &gxm_face, &gxe_face));
    first_face_idx = gxs_face;
    last_face_idx  = gxs_face + gxm_face - ((fd->is_last_rank[d] && !periodic) ? 0 : 1);
    h_prev         = arr_coord[first_face_idx + 1][fd->slot_coord_prev] - arr_coord[first_face_idx][fd->slot_coord_prev];
    h_next         = arr_coord[last_face_idx][fd->slot_coord_prev] - arr_coord[last_face_idx - 1][fd->slot_coord_prev];

    PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, idx[d], slot, gxs, gxm + gxe, h_prev, h_next, &coord));
    x[d] = PetscRealPart(coord);
  }
  for (d = fd->dim; d < FLUCAFD_MAX_DIM; ++d) x[d] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Domain boundary conditions that resolve the stencil of row (i, j, k): from the optional getboundaryconditions type
   method, else fd->bcs */
PetscErrorCode FlucaFDGetBoundaryConditions_Internal(FlucaFD fd, PetscInt i, PetscInt j, PetscInt k, const FlucaFDBoundaryCondition (**bcs)[2 * FLUCAFD_MAX_DIM])
{
  PetscFunctionBegin;
  if (fd->ops->getboundaryconditions) PetscUseTypeMethod(fd, getboundaryconditions, i, j, k, bcs);
  else *bcs = (const FlucaFDBoundaryCondition(*)[2 * FLUCAFD_MAX_DIM]) fd->bcs;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDEvaluateBCValue_Internal(FlucaFD fd, const FlucaFDBoundaryCondition bcs[][2 * FLUCAFD_MAX_DIM], PetscReal t, PetscInt component, PetscInt boundary_face, PetscInt i, PetscInt j, PetscInt k, PetscScalar *value)
{
  const FlucaFDBoundaryCondition *bc;

  PetscFunctionBegin;
  PetscCheck(component >= 0 && component < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "component %" PetscInt_FMT " out of range [0, %d)", component, FLUCAFD_MAX_COMPONENT);
  PetscCheck(boundary_face >= 0 && boundary_face < 2 * fd->dim, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "boundary_face %" PetscInt_FMT " out of range for %" PetscInt_FMT "D problem", boundary_face, fd->dim);
  bc = &bcs[component][boundary_face];
  if (bc->fn) {
    PetscReal x[FLUCAFD_MAX_DIM];

    PetscCall(EvaluateBCCoordinate_Private(fd, boundary_face, i, j, k, x));
    PetscCall(bc->fn(fd->dim, t, x, bc->fn_ctx, value));
  } else {
    *value = bc->value;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDEvaluateBCValueDot_Internal(FlucaFD fd, const FlucaFDBoundaryCondition bcs[][2 * FLUCAFD_MAX_DIM], PetscReal t, PetscInt component, PetscInt boundary_face, PetscInt i, PetscInt j, PetscInt k, PetscScalar *value)
{
  const FlucaFDBoundaryCondition *bc;

  PetscFunctionBegin;
  PetscCheck(component >= 0 && component < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "component %" PetscInt_FMT " out of range [0, %d)", component, FLUCAFD_MAX_COMPONENT);
  PetscCheck(boundary_face >= 0 && boundary_face < 2 * fd->dim, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "boundary_face %" PetscInt_FMT " out of range for %" PetscInt_FMT "D problem", boundary_face, fd->dim);
  bc = &bcs[component][boundary_face];
  if (bc->fn_dot) {
    PetscReal x[FLUCAFD_MAX_DIM];

    PetscCall(EvaluateBCCoordinate_Private(fd, boundary_face, i, j, k, x));
    PetscCall(bc->fn_dot(fd->dim, t, x, bc->fn_dot_ctx, value));
  } else if (bc->fn) {
    PetscReal   x[FLUCAFD_MAX_DIM], h;
    PetscScalar vp, vm;

    PetscCall(EvaluateBCCoordinate_Private(fd, boundary_face, i, j, k, x));
    /* Scale step to avoid cancellation when |t| >> 1 */
    h = FLUCAFD_FD_DOT_STEP * (PetscAbsReal(t) > 1.0 ? PetscAbsReal(t) : 1.0);
    PetscCall(bc->fn(fd->dim, t + h, x, bc->fn_ctx, &vp));
    PetscCall(bc->fn(fd->dim, t - h, x, bc->fn_ctx, &vm));
    *value = (vp - vm) / (2. * h);
  } else {
    *value = 0.;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDEvaluateIBValue_Internal(FlucaFD fd, PetscReal t, const FlucaFDStencilPoint *point, PetscBool dot, PetscScalar *value)
{
  PetscReal   x[3];
  PetscScalar u[3];
  PetscInt    body;

  PetscFunctionBegin;
  if (point->boundary_face == 0) {
    /* Wall datum of a ghost cell, from the FLUCAFDIBGHOST that made the point */
    PetscCheck(point->src, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Wall datum point at (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") has no source operator", point->i, point->j, point->k);
    PetscCall(FlucaFDIBGhostEvaluateDatum_Internal(point->src, t, point->i, point->j, point->k, dot, value));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCheck(point->boundary_face < 0, PETSC_COMM_SELF, PETSC_ERR_SUP, "Immersed-boundary point with boundary face %" PetscInt_FMT " is not supported", point->boundary_face);
  PetscCall(MeshIBGetPointCoordinate_Internal(fd->mesh, point->loc, point->i, point->j, point->k, x));
  PetscCall(MeshIBGetBodyId_Internal(fd->mesh, point->loc, point->i, point->j, point->k, &body));
  PetscCheck(point->c >= 0 && point->c < fd->dim, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Velocity component %" PetscInt_FMT " out of range [0, %" PetscInt_FMT ")", point->c, fd->dim);
  PetscCall(MeshIBEvaluateBodyVelocity_Internal(fd->mesh, body, t, x, dot, u));
  *value = u[point->c];
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDValidateOperand_Internal(FlucaFD parent, FlucaFD operand)
{
  PetscBool isselect;

  PetscFunctionBegin;
  PetscCheck(operand->setupcalled, PetscObjectComm((PetscObject)parent), PETSC_ERR_ARG_WRONGSTATE, "Operand FlucaFD is not set up. Call FlucaFDSetUp() on the operand first");
  PetscCheck(parent->mesh == operand->mesh, PetscObjectComm((PetscObject)parent), PETSC_ERR_ARG_INCOMP, "Operand FlucaFD is on a different Mesh than its parent");
  PetscCall(PetscObjectTypeCompare((PetscObject)operand, FLUCAFDIBSELECT, &isselect));
  PetscCheck(!isselect, PetscObjectComm((PetscObject)parent), PETSC_ERR_ARG_WRONG, "FLUCAFDIBSELECT must be the outermost operator, not an operand of another FlucaFD");
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDValidateStencilLocation_Internal(DMStagStencilLocation loc)
{
  PetscFunctionBegin;
  /* Only ELEMENT, LEFT, DOWN, BACK, and their combinations are allowed */
  switch (loc) {
  case DMSTAG_ELEMENT:
  case DMSTAG_LEFT:
  case DMSTAG_DOWN:
  case DMSTAG_BACK:
  case DMSTAG_DOWN_LEFT:
  case DMSTAG_BACK_LEFT:
  case DMSTAG_BACK_DOWN:
  case DMSTAG_BACK_DOWN_LEFT:
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Invalid stencil location %s; only ELEMENT, LEFT, DOWN, BACK, and their combinations are allowed", DMStagStencilLocations[loc]);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDUseFaceCoordinate_Internal(DMStagStencilLocation loc, PetscInt dir, PetscBool *use_face)
{
  PetscFunctionBegin;
  switch (dir) {
  case 0:
    /* Check for LEFT */
    *use_face = (loc == DMSTAG_LEFT || loc == DMSTAG_DOWN_LEFT || loc == DMSTAG_BACK_LEFT || loc == DMSTAG_BACK_DOWN_LEFT);
    break;
  case 1:
    /* Check for DOWN */
    *use_face = (loc == DMSTAG_DOWN || loc == DMSTAG_DOWN_LEFT || loc == DMSTAG_BACK_DOWN || loc == DMSTAG_BACK_DOWN_LEFT);
    break;
  case 2:
    /* Check for BACK */
    *use_face = (loc == DMSTAG_BACK || loc == DMSTAG_BACK_LEFT || loc == DMSTAG_BACK_DOWN || loc == DMSTAG_BACK_DOWN_LEFT);
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Invalid dir %" PetscInt_FMT, dir);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDGetCoordinate_Internal(const PetscScalar **arr_coord, PetscInt idx, PetscInt slot, PetscInt x, PetscInt n, PetscScalar h_prev, PetscScalar h_next, PetscScalar *coord)
{
  PetscFunctionBegin;
  if (x <= idx && idx < x + n) *coord = arr_coord[idx][slot];
  /* Before the local grid start; extrapolate using uniform grid with h_prev */
  else if (idx < x) *coord = arr_coord[x][slot] - (x - idx) * h_prev;
  /* After the local grid end; extrapolate using uniform grid with h_next */
  else *coord = arr_coord[x + n - 1][slot] + (idx - (x + n - 1)) * h_next;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDGetGhostCorners_Internal(FlucaFD fd, PetscInt dir, PetscBool use_face, PetscInt *gxs, PetscInt *gxm, PetscInt *gxe)
{
  PetscBool periodic;

  PetscFunctionBegin;
  periodic = fd->periodic[dir];
  *gxs     = fd->xs[dir] - ((fd->is_first_rank[dir] && !periodic) ? 0 : fd->stencil_width);
  *gxm     = fd->xm[dir] + ((fd->is_first_rank[dir] && !periodic) ? 0 : fd->stencil_width) + ((fd->is_last_rank[dir] && !periodic) ? 0 : fd->stencil_width);
  *gxe     = (fd->is_last_rank[dir] && use_face && !periodic) ? 1 : 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSolveLinearSystem_Internal(PetscInt n, PetscScalar A[], PetscScalar b[], PetscScalar x[])
{
  PetscInt    i, j, k;
  PetscScalar factor, sum;

  PetscFunctionBegin;
  /* Forward elimination */
  for (k = 0; k < n - 1; ++k) {
    PetscCheck(PetscAbs(A[k * n + k]) > FLUCAFD_ZERO_PIVOT_TOL, PETSC_COMM_SELF, PETSC_ERR_MAT_LU_ZRPVT, "Zero pivot encountered at row %" PetscInt_FMT " during forward elimination", k);
    for (i = k + 1; i < n; ++i) {
      factor = A[i * n + k] / A[k * n + k];
      for (j = k; j < n; ++j) A[i * n + j] -= factor * A[k * n + j];
      b[i] -= factor * b[k];
    }
  }
  /* Back substitution */
  for (i = n - 1; i >= 0; --i) {
    PetscCheck(PetscAbs(A[i * n + i]) > FLUCAFD_ZERO_PIVOT_TOL, PETSC_COMM_SELF, PETSC_ERR_MAT_LU_ZRPVT, "Zero pivot encountered at row %" PetscInt_FMT " during back substitution", i);
    sum = 0.;
    for (j = i + 1; j < n; ++j) sum += A[i * n + j] * x[j];
    x[i] = (b[i] - sum) / A[i * n + i];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscBool FlucaFDScaleRefsSame_Private(const FlucaFDStencilPoint *a, const FlucaFDStencilPoint *b)
{
  PetscInt s;

  if (a->nscales != b->nscales) return PETSC_FALSE;
  for (s = 0; s < a->nscales; s++) {
    const FlucaFDScaleRef *sa = &a->scales[s];
    const FlucaFDScaleRef *sb = &b->scales[s];

    if (sa->dim != sb->dim) return PETSC_FALSE;
    if (sa->i != sb->i || sa->j != sb->j || sa->k != sb->k) return PETSC_FALSE;
    /* Compare array pointer identity: same Vec local array means same scale Vec */
    if (sa->arr != sb->arr) return PETSC_FALSE;
  }
  return PETSC_TRUE;
}

static PetscBool FlucaFDTVDRefsSame_Private(const FlucaFDStencilPoint *a, const FlucaFDStencilPoint *b)
{
  if (a->ntvds != b->ntvds) return PETSC_FALSE;
  if (a->ntvds == 0) return PETSC_TRUE;
  if (a->tvds[0].role != b->tvds[0].role) return PETSC_FALSE;
  if (a->tvds[0].i != b->tvds[0].i || a->tvds[0].j != b->tvds[0].j || a->tvds[0].k != b->tvds[0].k) return PETSC_FALSE;
  if (a->tvds[0].fd_grad != b->tvds[0].fd_grad) return PETSC_FALSE;
  if (a->tvds[0].dir != b->tvds[0].dir) return PETSC_FALSE;
  if (a->tvds[0].limiter != b->tvds[0].limiter) return PETSC_FALSE;
  return PETSC_TRUE;
}

static PetscBool FlucaFDStencilPointsSame_Private(const FlucaFDStencilPoint *a, const FlucaFDStencilPoint *b)
{
  if (a->type != b->type) return PETSC_FALSE;
  switch (a->type) {
  case FLUCAFD_STENCIL_CONSTANT:
    return PETSC_TRUE;
  case FLUCAFD_STENCIL_BOUNDARY:
    if (!(a->i == b->i && a->j == b->j && a->k == b->k && a->c == b->c && a->loc == b->loc && a->boundary_face == b->boundary_face)) return PETSC_FALSE;
    if (!FlucaFDScaleRefsSame_Private(a, b)) return PETSC_FALSE;
    return FlucaFDTVDRefsSame_Private(a, b);
  case FLUCAFD_STENCIL_IB:
    if (!(a->i == b->i && a->j == b->j && a->k == b->k && a->c == b->c && a->loc == b->loc && a->boundary_face == b->boundary_face && a->src == b->src)) return PETSC_FALSE;
    if (!FlucaFDScaleRefsSame_Private(a, b)) return PETSC_FALSE;
    return FlucaFDTVDRefsSame_Private(a, b);
  case FLUCAFD_STENCIL_GRID:
    if (!(a->i == b->i && a->j == b->j && a->k == b->k && a->c == b->c && a->loc == b->loc)) return PETSC_FALSE;
    if (!FlucaFDScaleRefsSame_Private(a, b)) return PETSC_FALSE;
    return FlucaFDTVDRefsSame_Private(a, b);
  }
  return PETSC_FALSE;
}

PetscErrorCode FlucaFDAddStencilPoint_Internal(const FlucaFDStencilPoint *new_point, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  PetscInt  c;
  PetscBool found;

  PetscFunctionBegin;
  found = PETSC_FALSE;
  for (c = 0; c < *npoints; ++c) {
    if (FlucaFDStencilPointsSame_Private(&points[c], new_point)) {
      points[c].v += new_point->v;
      found = PETSC_TRUE;
      break;
    }
  }
  if (!found) {
    PetscCheck(*npoints < FLUCAFD_MAX_STENCIL_SIZE, PETSC_COMM_SELF, PETSC_ERR_SUP, "Resulting stencil is too large");
    points[*npoints] = *new_point;
    ++(*npoints);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode IsOffGrid_Private(FlucaFD fd, const FlucaFDStencilPoint *point, PetscInt *off_dir, PetscBool *is_low, PetscBool *is_off_grid)
{
  PetscInt  idx, gxs, gxm, gxe, d;
  PetscBool use_face_coord;

  PetscFunctionBegin;
  *is_off_grid = PETSC_FALSE;

  /* Only grid points can be off-grid */
  if (point->type != FLUCAFD_STENCIL_GRID) PetscFunctionReturn(PETSC_SUCCESS);

  for (d = 0; d < fd->dim; ++d) {
    switch (d) {
    case 0:
      idx = point->i;
      break;
    case 1:
      idx = point->j;
      break;
    case 2:
      idx = point->k;
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported dim");
    }
    PetscCall(FlucaFDUseFaceCoordinate_Internal(point->loc, d, &use_face_coord));
    PetscCall(FlucaFDGetGhostCorners_Internal(fd, d, use_face_coord, &gxs, &gxm, &gxe));
    /* With a gather DM the local range is as wide as the gather width, except at a non-periodic domain edge */
    if (fd->gather_width > fd->stencil_width) {
      PetscInt extra = fd->gather_width - fd->stencil_width;

      if (!(fd->is_first_rank[d] && !fd->periodic[d])) {
        gxs -= extra;
        gxm += extra;
      }
      if (!(fd->is_last_rank[d] && !fd->periodic[d])) gxm += extra;
    }

    if (idx < gxs) {
      *is_off_grid = PETSC_TRUE;
      *off_dir     = d;
      *is_low      = PETSC_TRUE;
      break;
    } else if (idx >= gxs + gxm + gxe) {
      *is_off_grid = PETSC_TRUE;
      *off_dir     = d;
      *is_low      = PETSC_FALSE;
      break;
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetStencilSizeForOffGridPoint_Private(FlucaFD fd, const FlucaFDStencilPoint *point, PetscInt dir, FlucaFDBoundaryConditionType bc_type, PetscInt *stencil_size)
{
  FlucaFDTermLink term;
  PetscInt        order, min_order;

  PetscFunctionBegin;
  min_order = PETSC_INT_MAX;
  for (term = fd->termlink; term; term = term->next)
    if (term->deriv_order[dir] != -1 && term->accu_order[dir] != PETSC_INT_MAX && term->input_loc == point->loc && term->input_c == point->c) {
      order     = term->deriv_order[dir] + term->accu_order[dir];
      min_order = PetscMin(order, min_order);
    }
  PetscCheck(min_order != PETSC_INT_MAX, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "Cannot find a term from the given stencil point");

  switch (bc_type) {
  case FLUCAFD_BC_NONE:
  case FLUCAFD_BC_DIRICHLET:
  case FLUCAFD_BC_NEUMANN:
    *stencil_size = min_order;
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported boundary condition type");
  }
  if (*stencil_size < 1) *stencil_size = 1;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode GetBoundaryStencilLocation_Private(DMStagStencilLocation ref_loc, PetscInt dir, DMStagStencilLocation *bnd_loc)
{
  PetscFunctionBegin;
  // clang-format off
  switch (dir) {
  case 0:
    /* Add LEFT */
    switch (ref_loc) {
    case DMSTAG_ELEMENT:        *bnd_loc = DMSTAG_LEFT;           break;
    case DMSTAG_LEFT:           *bnd_loc = DMSTAG_LEFT;           break;
    case DMSTAG_DOWN:           *bnd_loc = DMSTAG_DOWN_LEFT;      break;
    case DMSTAG_BACK:           *bnd_loc = DMSTAG_BACK_LEFT;      break;
    case DMSTAG_DOWN_LEFT:      *bnd_loc = DMSTAG_DOWN_LEFT;      break;
    case DMSTAG_BACK_LEFT:      *bnd_loc = DMSTAG_BACK_LEFT;      break;
    case DMSTAG_BACK_DOWN:      *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    case DMSTAG_BACK_DOWN_LEFT: *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    default: SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported DMStagStencilLocation");
    }
    break;
  case 1:
    /* Add DOWN */
    switch (ref_loc) {
    case DMSTAG_ELEMENT:        *bnd_loc = DMSTAG_DOWN;           break;
    case DMSTAG_LEFT:           *bnd_loc = DMSTAG_DOWN_LEFT;      break;
    case DMSTAG_DOWN:           *bnd_loc = DMSTAG_DOWN;           break;
    case DMSTAG_BACK:           *bnd_loc = DMSTAG_BACK_DOWN;      break;
    case DMSTAG_DOWN_LEFT:      *bnd_loc = DMSTAG_DOWN_LEFT;      break;
    case DMSTAG_BACK_LEFT:      *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    case DMSTAG_BACK_DOWN:      *bnd_loc = DMSTAG_BACK_DOWN;      break;
    case DMSTAG_BACK_DOWN_LEFT: *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    default: SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported DMStagStencilLocation");
    }
    break;
  case 2:
    /* Add BACK */
    switch (ref_loc) {
    case DMSTAG_ELEMENT:        *bnd_loc = DMSTAG_BACK;           break;
    case DMSTAG_LEFT:           *bnd_loc = DMSTAG_BACK_LEFT;      break;
    case DMSTAG_DOWN:           *bnd_loc = DMSTAG_BACK_DOWN;      break;
    case DMSTAG_BACK:           *bnd_loc = DMSTAG_BACK;           break;
    case DMSTAG_DOWN_LEFT:      *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    case DMSTAG_BACK_LEFT:      *bnd_loc = DMSTAG_BACK_LEFT;      break;
    case DMSTAG_BACK_DOWN:      *bnd_loc = DMSTAG_BACK_DOWN;      break;
    case DMSTAG_BACK_DOWN_LEFT: *bnd_loc = DMSTAG_BACK_DOWN_LEFT; break;
    default: SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported DMStagStencilLocation");
    }
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported direction");
  }
  // clang-format on
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Clear TVD refs on both points of a TVD pair sharing the same face position
   and direction. Raises an error if the pair (two matching points) is not found. */
static PetscErrorCode ClearTVDPair_Private(PetscInt npoints, FlucaFDStencilPoint points[], const FlucaFDTVDRef *ref)
{
  PetscInt p, found;

  PetscFunctionBegin;
  found = 0;
  for (p = 0; p < npoints; p++) {
    if (points[p].ntvds == 1 && points[p].tvds[0].dir == ref->dir && points[p].tvds[0].i == ref->i && points[p].tvds[0].j == ref->j && points[p].tvds[0].k == ref->k) {
      points[p].ntvds = 0;
      ++found;
    }
  }
  PetscCheck(found == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Expected TVD pair (2 matching points) but found %" PetscInt_FMT, found);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Replace the boundary point bnd_point, whose condition takes its value from the operator op, with op's stencil at that
   point scaled by the point's weight. op's own closure may leave boundary points: the host evaluates them with its own
   conditions, so those must equal op's */
static PetscErrorCode AppendBoundaryValueOperator_Private(FlucaFD fd, const FlucaFDBoundaryCondition bcs[][2 * FLUCAFD_MAX_DIM], FlucaFD op, const FlucaFDStencilPoint *bnd_point, PetscBool pattern, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  FlucaFDStencilPoint op_points[FLUCAFD_MAX_STENCIL_SIZE];
  FlucaFDStencilPoint new_point;
  PetscInt            op_npoints, p;
  PetscInt            c, f;
  const FlucaFDBoundaryCondition(*op_bcs)[2 * FLUCAFD_MAX_DIM];

  PetscFunctionBegin;
  PetscCheck(op->setupcalled, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Boundary value operator is not set up");
  /* Checked here too, not only when op is attached: op may have been given value operators after that */
  for (c = 0; c < FLUCAFD_MAX_COMPONENT; ++c)
    for (f = 0; f < 2 * FLUCAFD_MAX_DIM; ++f) PetscCheck(!op->bcs[c][f].op, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "A boundary value operator may not have boundary value operators itself");
  PetscCheck(op->output_loc == bnd_point->loc, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_INCOMP, "Boundary value operator outputs at %s, but the boundary point is at %s", DMStagStencilLocations[op->output_loc], DMStagStencilLocations[bnd_point->loc]);
  PetscCall(FlucaFDGetStencil_Internal(op, 0., bnd_point->i, bnd_point->j, bnd_point->k, pattern, &op_npoints, op_points));
  PetscCall(FlucaFDGetBoundaryConditions_Internal(op, bnd_point->i, bnd_point->j, bnd_point->k, &op_bcs));
  for (p = 0; p < op_npoints; ++p) {
    const FlucaFDStencilPoint *pt = &op_points[p];

    PetscCheck(pt->type == FLUCAFD_STENCIL_GRID || pt->type == FLUCAFD_STENCIL_BOUNDARY, PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "A boundary value operator may only have grid and boundary points");
    PetscCheck(pt->nscales == 0 && pt->ntvds == 0, PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "A boundary value operator may not have unresolved scale or TVD references");
    if (pt->type == FLUCAFD_STENCIL_BOUNDARY) {
      const FlucaFDBoundaryCondition *hb = &bcs[pt->c][pt->boundary_face], *ob = &op_bcs[pt->c][pt->boundary_face];

      PetscCheck(hb->type == ob->type && hb->value == ob->value && hb->fn == ob->fn && hb->fn_ctx == ob->fn_ctx, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_INCOMP, "Boundary condition of component %" PetscInt_FMT " on face %" PetscInt_FMT " differs between the host and its boundary value operator", pt->c, pt->boundary_face);
    }
    new_point         = *pt;
    new_point.v       = pt->v * bnd_point->v;
    new_point.nscales = bnd_point->nscales;
    PetscCall(PetscArraycpy(new_point.scales, bnd_point->scales, bnd_point->nscales));
    new_point.ntvds = 0;
    PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDRemoveOffGridPoints_Internal(FlucaFD fd, const FlucaFDBoundaryCondition bcs[][2 * FLUCAFD_MAX_DIM], PetscBool pattern, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  PetscInt       iter;
  const PetscInt max_iter = 100;

  PetscFunctionBegin;
  for (iter = 0; iter < max_iter; ++iter) {
    PetscInt  off_idx, off_dir, c;
    PetscBool is_low, is_off_grid;

    /* Find an off-grid point */
    off_idx = -1;
    for (c = 0; c < *npoints; ++c) {
      PetscCall(IsOffGrid_Private(fd, &points[c], &off_dir, &is_low, &is_off_grid));
      if (is_off_grid) {
        off_idx = c;
        break;
      }
    }
    if (off_idx < 0) break;

    /* Clear TVD refs on the off-grid point and its pair */
    if (points[off_idx].ntvds > 0) PetscCall(ClearTVDPair_Private(*npoints, points, &points[off_idx].tvds[0]));

    /* Process this off-grid point */
    {
      const FlucaFDStencilPoint    off_point = points[off_idx];
      FlucaFDBoundaryConditionType bc_type;
      const PetscScalar          **arr_coord;
      PetscBool                    periodic, use_face_coord;
      PetscInt                     coord_slot, stencil_size, gxs, gxm, gxe, first_face_idx, last_face_idx, off_grid_idx, start_idx, bnd_idx;
      PetscScalar                  h_prev, h_next, off_coord, bnd_coord, a_off;
      PetscScalar                  extrap_coords[FLUCAFD_MAX_STENCIL_SIZE];
      PetscScalar                  extrap_coeffs[FLUCAFD_MAX_STENCIL_SIZE];
      PetscScalar                  A[FLUCAFD_MAX_STENCIL_SIZE * FLUCAFD_MAX_STENCIL_SIZE];
      PetscScalar                  b[FLUCAFD_MAX_STENCIL_SIZE];
      FlucaFDStencilPoint          new_point = {0};
      PetscInt                     n, r;

      periodic = fd->periodic[off_dir];

      PetscCheck(off_point.c >= 0 && off_point.c < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Stencil point component %" PetscInt_FMT " out of range [0, %d)", off_point.c, FLUCAFD_MAX_COMPONENT);
      if (is_low && fd->is_first_rank[off_dir] && !periodic) bc_type = bcs[off_point.c][2 * off_dir].type;
      else if (!is_low && fd->is_last_rank[off_dir] && !periodic) bc_type = bcs[off_point.c][2 * off_dir + 1].type;
      else bc_type = FLUCAFD_BC_NONE;

      arr_coord = fd->arr_coord[off_dir];
      PetscCall(FlucaFDUseFaceCoordinate_Internal(off_point.loc, off_dir, &use_face_coord));
      coord_slot = use_face_coord ? fd->slot_coord_prev : fd->slot_coord_elem;

      PetscCall(GetStencilSizeForOffGridPoint_Private(fd, &off_point, off_dir, bc_type, &stencil_size));
      PetscCheck(stencil_size <= FLUCAFD_MAX_STENCIL_SIZE, PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Stencil size %" PetscInt_FMT " exceeds maximum %d", stencil_size, FLUCAFD_MAX_STENCIL_SIZE);

      /* Local grid info */
      PetscCall(FlucaFDGetGhostCorners_Internal(fd, off_dir, use_face_coord, &gxs, &gxm, &gxe));

      first_face_idx = gxs;
      last_face_idx  = gxs + gxm - ((fd->is_last_rank[off_dir] && !periodic) ? 0 : 1);
      h_prev         = arr_coord[first_face_idx + 1][fd->slot_coord_prev] - arr_coord[first_face_idx][fd->slot_coord_prev];
      h_next         = arr_coord[last_face_idx][fd->slot_coord_prev] - arr_coord[last_face_idx - 1][fd->slot_coord_prev];
      switch (off_dir) {
      case 0:
        off_grid_idx = off_point.i;
        break;
      case 1:
        off_grid_idx = off_point.j;
        break;
      case 2:
        off_grid_idx = off_point.k;
        break;
      default:
        SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported direction");
      }
      PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, off_grid_idx, coord_slot, gxs, gxm + gxe, h_prev, h_next, &off_coord));

      /* Remove the off-grid point from stencil */
      for (c = off_idx; c < *npoints - 1; ++c) points[c] = points[c + 1];
      --(*npoints);

      /* Handle based on BC type */
      switch (bc_type) {
      case FLUCAFD_BC_NONE:
        /* Extrapolate the value on the off-grid point using n consecutive on-grid points */
        start_idx = is_low ? gxs : (gxs + gxm + gxe - stencil_size);
        for (n = 0; n < stencil_size; ++n) PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, start_idx + n, coord_slot, gxs, gxm + gxe, h_prev, h_next, &extrap_coords[n]));

        /* Build and solve Vandermonde matrix */
        for (r = 0; r < stencil_size; ++r) {
          for (n = 0; n < stencil_size; ++n) A[r * stencil_size + n] = PetscPowScalarInt(extrap_coords[n] - off_coord, r);
          b[r] = (r == 0) ? 1. : 0.;
        }
        PetscCall(FlucaFDSolveLinearSystem_Internal(stencil_size, A, b, extrap_coeffs));

        /* Add on-grid points to stencil */
        for (n = 0; n < stencil_size; ++n) {
          new_point      = off_point;
          new_point.type = FLUCAFD_STENCIL_GRID;
          switch (off_dir) {
          case 0:
            new_point.i = start_idx + n;
            break;
          case 1:
            new_point.j = start_idx + n;
            break;
          case 2:
            new_point.k = start_idx + n;
            break;
          }
          new_point.v = off_point.v * extrap_coeffs[n];
          PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));
        }
        break;

      case FLUCAFD_BC_DIRICHLET:
        /* Extrapolate the value on the off-grid point using the boundary value and (n-1) consecutive on-grid points */
        start_idx = is_low ? gxs : (gxs + gxm + gxe - (stencil_size - 1));
        if (use_face_coord) {
          /* Remove duplicate */
          if (is_low) ++start_idx;
          else --start_idx;
        }
        bnd_idx = is_low ? 0 : fd->N[off_dir];
        PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, bnd_idx, fd->slot_coord_prev, gxs, gxm + gxe, h_prev, h_next, &bnd_coord));
        extrap_coords[0] = bnd_coord;
        for (n = 0; n < stencil_size - 1; ++n) PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, start_idx + n, coord_slot, gxs, gxm + gxe, h_prev, h_next, &extrap_coords[n + 1]));

        /* Build and solve Vandermonde matrix */
        for (r = 0; r < stencil_size; ++r) {
          for (n = 0; n < stencil_size; ++n) A[r * stencil_size + n] = PetscPowScalarInt(extrap_coords[n] - off_coord, r);
          b[r] = (r == 0) ? 1. : 0.;
        }
        PetscCall(FlucaFDSolveLinearSystem_Internal(stencil_size, A, b, extrap_coeffs));

        /* Add the boundary point to stencil (inherit scale refs from off_point, but not TVD refs) */
        new_point      = off_point;
        new_point.type = FLUCAFD_STENCIL_BOUNDARY;
        new_point.i    = (off_dir == 0) ? bnd_idx : off_point.i;
        new_point.j    = (off_dir == 1) ? bnd_idx : off_point.j;
        new_point.k    = (off_dir == 2) ? bnd_idx : off_point.k;
        PetscCall(GetBoundaryStencilLocation_Private(off_point.loc, off_dir, &new_point.loc));
        new_point.c             = off_point.c;
        new_point.boundary_face = 2 * off_dir + (is_low ? 0 : 1);
        new_point.v             = off_point.v * extrap_coeffs[0];
        new_point.ntvds         = 0;
        if (bcs[off_point.c][new_point.boundary_face].op) PetscCall(AppendBoundaryValueOperator_Private(fd, bcs, bcs[off_point.c][new_point.boundary_face].op, &new_point, pattern, npoints, points));
        else PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));

        /* Add on-grid points to stencil */
        for (n = 0; n < stencil_size - 1; ++n) {
          new_point      = off_point;
          new_point.type = FLUCAFD_STENCIL_GRID;
          switch (off_dir) {
          case 0:
            new_point.i = start_idx + n;
            break;
          case 1:
            new_point.j = start_idx + n;
            break;
          case 2:
            new_point.k = start_idx + n;
            break;
          }
          new_point.v = off_point.v * extrap_coeffs[n + 1];
          PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));
        }
        break;

      case FLUCAFD_BC_NEUMANN:
        /* Build FD stencil for first derivative on the boundary using n consecutive on-grid points */
        start_idx = is_low ? gxs : (gxs + gxm + gxe - (stencil_size - 1));
        bnd_idx   = is_low ? 0 : fd->N[off_dir];
        PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, bnd_idx, fd->slot_coord_prev, gxs, gxm + gxe, h_prev, h_next, &bnd_coord));
        extrap_coords[0] = off_coord;
        for (n = 0; n < stencil_size - 1; ++n) PetscCall(FlucaFDGetCoordinate_Internal(arr_coord, start_idx + n, coord_slot, gxs, gxm + gxe, h_prev, h_next, &extrap_coords[n + 1]));

        /* Build Vandermonde matrix for first derivative on the boundary */
        for (r = 0; r < stencil_size; ++r) {
          for (n = 0; n < stencil_size; ++n) A[r * stencil_size + n] = PetscPowScalarInt(extrap_coords[n] - bnd_coord, r);
          b[r] = (r == 1) ? 1. : 0.; /* First derivative */
        }
        /* Solve for FD coefficients: v'[bnd] = a_off*v[off] + a[0]*v[0] + ... */
        PetscCall(FlucaFDSolveLinearSystem_Internal(stencil_size, A, b, extrap_coeffs));
        a_off = extrap_coeffs[0];
        PetscCheck(PetscAbs(a_off) >= FLUCAFD_COEFF_ATOL, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_INCOMP, "Neumann BC coefficient for off-grid point is too small");

        /* v[off] = (v'[bnd] - a[0]*v[0] - ... ) / a_off */

        /* Add the boundary point to stencil (inherit scale refs from off_point, but not TVD refs) */
        new_point      = off_point;
        new_point.type = FLUCAFD_STENCIL_BOUNDARY;
        new_point.i    = (off_dir == 0) ? bnd_idx : off_point.i;
        new_point.j    = (off_dir == 1) ? bnd_idx : off_point.j;
        new_point.k    = (off_dir == 2) ? bnd_idx : off_point.k;
        PetscCall(GetBoundaryStencilLocation_Private(off_point.loc, off_dir, &new_point.loc));
        new_point.c             = off_point.c;
        new_point.boundary_face = 2 * off_dir + (is_low ? 0 : 1);
        new_point.v             = off_point.v / a_off;
        new_point.ntvds         = 0;
        if (bcs[off_point.c][new_point.boundary_face].op) PetscCall(AppendBoundaryValueOperator_Private(fd, bcs, bcs[off_point.c][new_point.boundary_face].op, &new_point, pattern, npoints, points));
        else PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));

        /* Add on-grid points to stencil */
        for (n = 0; n < stencil_size - 1; ++n) {
          new_point      = off_point;
          new_point.type = FLUCAFD_STENCIL_GRID;
          switch (off_dir) {
          case 0:
            new_point.i = start_idx + n;
            break;
          case 1:
            new_point.j = start_idx + n;
            break;
          case 2:
            new_point.k = start_idx + n;
            break;
          }
          new_point.v = -off_point.v * extrap_coeffs[n + 1] / a_off;
          PetscCall(FlucaFDAddStencilPoint_Internal(&new_point, npoints, points));
        }
        break;

      default:
        SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported boundary condition type");
      }
    }
  }

  PetscCheck(iter < max_iter, PetscObjectComm((PetscObject)fd), PETSC_ERR_CONV_FAILED, "Failed to remove all off-grid points after %" PetscInt_FMT " iterations", max_iter);
  PetscCall(FlucaFDRemoveZeroStencilPoints_Internal(pattern, npoints, points));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* With pattern true, the weights are not yet multiplied by their scales, so an absolute tolerance would not carry over
   to the scaled weights. Each weight is compared only with the weights under the same scale and TVD refs: those get the
   same factor, so their ratios do. */
PetscErrorCode FlucaFDRemoveZeroStencilPoints_Internal(PetscBool pattern, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  PetscScalar       v_abssum;
  PetscReal         group_abssum;
  PetscInt          npoints_new, c, d;
  PetscBool         remove[FLUCAFD_MAX_STENCIL_SIZE];
  const PetscScalar atol = FLUCAFD_COEFF_ATOL, rtol = FLUCAFD_COEFF_RTOL;

  PetscFunctionBegin;
  v_abssum = 0.;
  for (c = 0; c < *npoints; ++c) v_abssum += PetscAbs(points[c].v);
  for (c = 0; c < *npoints; ++c) {
    if (pattern) {
      group_abssum = 0.;
      for (d = 0; d < *npoints; ++d)
        if (FlucaFDScaleRefsSame_Private(&points[c], &points[d]) && FlucaFDTVDRefsSame_Private(&points[c], &points[d])) group_abssum += PetscAbs(points[d].v);
      remove[c] = points[c].v == 0. || PetscAbs(points[c].v) < PetscRealPart(rtol) * group_abssum;
    } else remove[c] = PetscAbs(points[c].v) < atol || PetscAbs(points[c].v / v_abssum) < rtol;
  }
  npoints_new = 0;
  for (c = 0; c < *npoints; ++c) {
    if (!remove[c]) {
      points[npoints_new] = points[c];
      ++npoints_new;
    }
  }
  *npoints = npoints_new;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDResolveScaleRefs_Internal(PetscInt npoints, FlucaFDStencilPoint points[])
{
  PetscInt               n, s;
  const FlucaFDScaleRef *ref;
  PetscScalar            val;

  PetscFunctionBegin;
  for (n = 0; n < npoints; n++) {
    for (s = 0; s < points[n].nscales; s++) {
      ref = &points[n].scales[s];
      /* Scale ref indices are set by GetStencilRaw_Scale at the evaluation position (i,j,k),
         which is always within the DMDA local array bounds. Off-grid scale ref positions
         are not yet handled (future work). */
      switch (ref->dim) {
      case 1:
        val = ((const PetscScalar *)ref->arr)[ref->i];
        break;
      case 2:
        val = ((const PetscScalar **)ref->arr)[ref->j][ref->i];
        break;
      case 3:
        val = ((const PetscScalar ***)ref->arr)[ref->k][ref->j][ref->i];
        break;
      default:
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported dim %" PetscInt_FMT " in scale ref", ref->dim);
      }
      points[n].v *= val;
    }
    points[n].nscales = 0;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode EvaluateGradient_Private(FlucaFD fd_grad, PetscReal t, PetscInt dim, PetscInt i, PetscInt j, PetscInt k, const void *arr_phi, PetscScalar *grad)
{
  FlucaFDStencilPoint grad_points[FLUCAFD_MAX_STENCIL_SIZE];
  PetscInt            ngrad, c;
  const FlucaFDBoundaryCondition(*bcs)[2 * FLUCAFD_MAX_DIM];

  PetscFunctionBegin;
  PetscCall(FlucaFDGetStencil(fd_grad, t, i, j, k, &ngrad, grad_points));
  PetscCall(FlucaFDGetBoundaryConditions_Internal(fd_grad, i, j, k, &bcs));
  *grad = 0.;
  for (c = 0; c < ngrad; c++) {
    switch (grad_points[c].type) {
    case FLUCAFD_STENCIL_GRID:
      switch (dim) {
      case 1:
        *grad += grad_points[c].v * ((const PetscScalar *)arr_phi)[grad_points[c].i];
        break;
      case 2:
        *grad += grad_points[c].v * ((const PetscScalar **)arr_phi)[grad_points[c].j][grad_points[c].i];
        break;
      case 3:
        *grad += grad_points[c].v * ((const PetscScalar ***)arr_phi)[grad_points[c].k][grad_points[c].j][grad_points[c].i];
        break;
      default:
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported dim");
      }
      break;
    case FLUCAFD_STENCIL_BOUNDARY: {
      PetscScalar bc_val;

      PetscCall(FlucaFDEvaluateBCValue_Internal(fd_grad, bcs, t, grad_points[c].c, grad_points[c].boundary_face, grad_points[c].i, grad_points[c].j, grad_points[c].k, &bc_val));
      *grad += grad_points[c].v * bc_val;
      break;
    }
    case FLUCAFD_STENCIL_CONSTANT:
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unexpected constant in gradient stencil");
    case FLUCAFD_STENCIL_IB:
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unexpected immersed-boundary point in gradient stencil");
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode ReadPhiValue_Private(PetscInt dim, const void *arr, PetscInt i, PetscInt j, PetscInt k, PetscScalar *val)
{
  PetscFunctionBegin;
  switch (dim) {
  case 1:
    *val = ((const PetscScalar *)arr)[i];
    break;
  case 2:
    *val = ((const PetscScalar **)arr)[j][i];
    break;
  case 3:
    *val = ((const PetscScalar ***)arr)[k][j][i];
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported dim %" PetscInt_FMT " in ReadPhiValue_Private", dim);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDResolveTVDRefs_Internal(PetscReal t, PetscInt npoints, FlucaFDStencilPoint points[])
{
  PetscInt             n;
  const FlucaFDTVDRef *ref;
  PetscScalar          mf;
  PetscInt             idx;
  PetscInt             i_fu, j_fu, k_fu;

  PetscFunctionBegin;
  for (n = 0; n < npoints; n++) {
    PetscScalar alpha, grad_fu, grad_fc, r, psi, phi_u, phi_d;
    PetscBool   is_upwind;
    PetscInt    i_u, j_u, k_u, i_d, j_d, k_d;

    if (points[n].ntvds != 1) continue;
    ref = &points[n].tvds[0];

    PetscCall(ReadPhiValue_Private(ref->fd_grad->dim, ref->arr_mf, ref->i, ref->j, ref->k, &mf));

    switch (ref->dir) {
    case FLUCAFD_X:
      idx = ref->i;
      break;
    case FLUCAFD_Y:
      idx = ref->j;
      break;
    case FLUCAFD_Z:
      idx = ref->k;
      break;
    default:
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "Unsupported TVD direction");
    }

    if (mf >= 0) {
      alpha = ref->alpha_plus[idx];
      i_fu  = (ref->dir == FLUCAFD_X) ? ref->i - 1 : ref->i;
      j_fu  = (ref->dir == FLUCAFD_Y) ? ref->j - 1 : ref->j;
      k_fu  = (ref->dir == FLUCAFD_Z) ? ref->k - 1 : ref->k;
      i_u   = (ref->dir == FLUCAFD_X) ? ref->i - 1 : ref->i;
      j_u   = (ref->dir == FLUCAFD_Y) ? ref->j - 1 : ref->j;
      k_u   = (ref->dir == FLUCAFD_Z) ? ref->k - 1 : ref->k;
      i_d   = ref->i;
      j_d   = ref->j;
      k_d   = ref->k;
    } else {
      alpha = ref->alpha_minus[idx];
      i_fu  = (ref->dir == FLUCAFD_X) ? ref->i + 1 : ref->i;
      j_fu  = (ref->dir == FLUCAFD_Y) ? ref->j + 1 : ref->j;
      k_fu  = (ref->dir == FLUCAFD_Z) ? ref->k + 1 : ref->k;
      i_u   = ref->i;
      j_u   = ref->j;
      k_u   = ref->k;
      i_d   = (ref->dir == FLUCAFD_X) ? ref->i - 1 : ref->i;
      j_d   = (ref->dir == FLUCAFD_Y) ? ref->j - 1 : ref->j;
      k_d   = (ref->dir == FLUCAFD_Z) ? ref->k - 1 : ref->k;
    }

    PetscCall(EvaluateGradient_Private(ref->fd_grad, t, ref->fd_grad->dim, i_fu, j_fu, k_fu, ref->arr_phi, &grad_fu));
    PetscCall(EvaluateGradient_Private(ref->fd_grad, t, ref->fd_grad->dim, ref->i, ref->j, ref->k, ref->arr_phi, &grad_fc));

    r   = (PetscAbsScalar(grad_fc) > FLUCAFD_TVD_GRAD_TOL) ? grad_fu / grad_fc : 1.;
    psi = ref->limiter(r);

    is_upwind = (mf >= 0 && ref->role == FLUCAFD_TVD_PREV) || (mf < 0 && ref->role == FLUCAFD_TVD_NEXT);
    if (is_upwind) {
      points[n].v *= 2.;
    } else {
      PetscCall(ReadPhiValue_Private(ref->fd_grad->dim, ref->arr_phi, i_u, j_u, k_u, &phi_u));
      PetscCall(ReadPhiValue_Private(ref->fd_grad->dim, ref->arr_phi, i_d, j_d, k_d, &phi_d));
      points[n].v *= 2. * alpha * psi * (phi_d - phi_u);
      points[n].type = FLUCAFD_STENCIL_CONSTANT;
    }
    points[n].ntvds = 0;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDTermLinkCreate_Internal(FlucaFDTermLink *term)
{
  FlucaFDTermLink t;
  PetscInt        d;

  PetscFunctionBegin;
  PetscCall(PetscNew(&t));
  for (d = 0; d < FLUCAFD_MAX_DIM; ++d) {
    t->deriv_order[d] = -1;
    t->accu_order[d]  = PETSC_INT_MAX;
  }
  t->input_loc = DMSTAG_ELEMENT;
  t->input_c   = 0;
  t->next      = NULL;
  *term        = t;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDTermLinkDuplicate_Internal(FlucaFDTermLink src, FlucaFDTermLink *dst)
{
  PetscInt d;

  PetscFunctionBegin;
  PetscCall(FlucaFDTermLinkCreate_Internal(dst));
  for (d = 0; d < FLUCAFD_MAX_DIM; ++d) {
    (*dst)->deriv_order[d] = src->deriv_order[d];
    (*dst)->accu_order[d]  = src->accu_order[d];
  }
  (*dst)->input_loc = src->input_loc;
  (*dst)->input_c   = src->input_c;
  (*dst)->next      = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDTermLinkAppend_Internal(FlucaFDTermLink *link, FlucaFDTermLink term)
{
  FlucaFDTermLink curr;

  PetscFunctionBegin;
  if (!*link) {
    *link = term;
  } else {
    curr = *link;
    while (curr->next) curr = curr->next;
    curr->next = term;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDTermInfoEqual_Private(FlucaFDTermLink a, FlucaFDTermLink b, PetscBool *equal)
{
  PetscInt d;

  PetscFunctionBegin;
  *equal = PETSC_TRUE;
  for (d = 0; d < FLUCAFD_MAX_DIM; ++d)
    if (a->deriv_order[d] != b->deriv_order[d] || a->accu_order[d] != b->accu_order[d]) *equal = PETSC_FALSE;
  if (a->input_loc != b->input_loc || a->input_c != b->input_c) *equal = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDTermLinkFind_Internal(FlucaFDTermLink link, FlucaFDTermLink term, PetscBool *found)
{
  FlucaFDTermLink t;
  PetscBool       equal;

  PetscFunctionBegin;
  *found = PETSC_FALSE;
  for (t = link; t; t = t->next) {
    PetscCall(FlucaFDTermInfoEqual_Private(t, term, &equal));
    if (equal) {
      *found = PETSC_TRUE;
      break;
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDTermLinkDestroy_Internal(FlucaFDTermLink *link)
{
  FlucaFDTermLink curr, next;

  PetscFunctionBegin;
  curr = *link;
  while (curr) {
    next = curr->next;
    PetscCall(PetscFree(curr));
    curr = next;
  }
  *link = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDCreateDMStagToDAScatter_Internal(DM stag, PetscInt dim, DMStagStencilLocation loc, PetscInt c, Vec vec, DM *da, Vec *vec_local, VecScatter *scatter)
{
  MPI_Comm               comm;
  ISLocalToGlobalMapping ltog;
  IS                     is_from, is_to;
  DMBoundaryType         bt[3];
  PetscInt               N[3], num_ranks[3], sw, epe, slot;
  PetscInt               gx[3], gn[3];
  PetscInt               da_N[3], da_gx[3], da_gn[3];
  PetscInt               n_local, n_valid, d, i, j, k, cnt;
  PetscInt              *stag_local, *stag_global, *da_local;
  const PetscInt        *l[3];
  PetscInt              *l_da[3] = {NULL, NULL, NULL};

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)stag, &comm));

  /* Query DMStag properties */
  PetscCall(DMStagGetGlobalSizes(stag, &N[0], &N[1], &N[2]));
  PetscCall(DMStagGetNumRanks(stag, &num_ranks[0], &num_ranks[1], &num_ranks[2]));
  PetscCall(DMStagGetOwnershipRanges(stag, &l[0], &l[1], &l[2]));
  PetscCall(DMStagGetBoundaryTypes(stag, &bt[0], &bt[1], &bt[2]));
  PetscCall(DMStagGetGhostCorners(stag, &gx[0], &gx[1], &gx[2], &gn[0], &gn[1], &gn[2]));
  PetscCall(DMStagGetStencilWidth(stag, &sw));
  PetscCall(DMStagGetEntriesPerElement(stag, &epe));
  PetscCall(DMStagGetLocationSlot(stag, loc, c, &slot));
  PetscCall(DMGetLocalToGlobalMapping(stag, &ltog));

  /* Create DMDA with matching topology, 1 DOF per point */
  for (d = 0; d < dim; d++) {
    PetscBool face;
    PetscInt  extra;

    PetscCall(FlucaFDUseFaceCoordinate_Internal(loc, d, &face));
    extra   = (face && bt[d] != DM_BOUNDARY_PERIODIC) ? 1 : 0;
    da_N[d] = N[d] + extra;
    PetscCall(PetscMalloc1(num_ranks[d], &l_da[d]));
    PetscCall(PetscArraycpy(l_da[d], l[d], num_ranks[d]));
    l_da[d][num_ranks[d] - 1] += extra;
  }

  switch (dim) {
  case 1:
    PetscCall(DMDACreate1d(comm, bt[0], da_N[0], 1, sw, l_da[0], da));
    break;
  case 2:
    PetscCall(DMDACreate2d(comm, bt[0], bt[1], DMDA_STENCIL_BOX, da_N[0], da_N[1], num_ranks[0], num_ranks[1], 1, sw, l_da[0], l_da[1], da));
    break;
  case 3:
    PetscCall(DMDACreate3d(comm, bt[0], bt[1], bt[2], DMDA_STENCIL_BOX, da_N[0], da_N[1], da_N[2], num_ranks[0], num_ranks[1], num_ranks[2], 1, sw, l_da[0], l_da[1], l_da[2], da));
    break;
  default:
    SETERRQ(comm, PETSC_ERR_SUP, "Unsupported dim %" PetscInt_FMT, dim);
  }
  PetscCall(DMSetUp(*da));
  for (d = 0; d < dim; d++) PetscCall(PetscFree(l_da[d]));

  /* Create local vector on DMDA */
  PetscCall(DMCreateLocalVector(*da, vec_local));

  /* Get DMDA ghost corners */
  PetscCall(DMDAGetGhostCorners(*da, &da_gx[0], &da_gx[1], &da_gx[2], &da_gn[0], &da_gn[1], &da_gn[2]));

  /* Build IS: for each DMDA ghost point, map DMStag local index of the target DOF to global index via l2g mapping */
  n_local = 1;
  for (d = 0; d < dim; d++) n_local *= da_gn[d];
  PetscCall(PetscMalloc1(n_local, &stag_local));
  PetscCall(PetscMalloc1(n_local, &stag_global));
  cnt = 0;
  switch (dim) {
  case 1:
    for (i = da_gx[0]; i < da_gx[0] + da_gn[0]; i++) stag_local[cnt++] = (i - gx[0]) * epe + slot;
    break;
  case 2:
    for (j = da_gx[1]; j < da_gx[1] + da_gn[1]; j++)
      for (i = da_gx[0]; i < da_gx[0] + da_gn[0]; i++) stag_local[cnt++] = ((j - gx[1]) * gn[0] + (i - gx[0])) * epe + slot;
    break;
  case 3:
    for (k = da_gx[2]; k < da_gx[2] + da_gn[2]; k++)
      for (j = da_gx[1]; j < da_gx[1] + da_gn[1]; j++)
        for (i = da_gx[0]; i < da_gx[0] + da_gn[0]; i++) stag_local[cnt++] = ((k - gx[2]) * gn[1] * gn[0] + (j - gx[1]) * gn[0] + (i - gx[0])) * epe + slot;
    break;
  default:
    break;
  }
  PetscCall(ISLocalToGlobalMappingApply(ltog, n_local, stag_local, stag_global));
  PetscCall(PetscFree(stag_local));

  /* Remove unmapped entries (-1) that arise when DMStag uses STAR stencil
     (whose L2G mapping excludes corner ghost points in 2D/3D). Build a
     matching DMDA local index array so the scatter targets correct positions
     in the full rectangular DMDA local vector. */
  PetscCall(PetscMalloc1(n_local, &da_local));
  n_valid = 0;
  for (i = 0; i < n_local; i++)
    if (stag_global[i] >= 0) {
      stag_global[n_valid] = stag_global[i];
      da_local[n_valid]    = i;
      n_valid++;
    }
  PetscCall(ISCreateGeneral(comm, n_valid, stag_global, PETSC_OWN_POINTER, &is_from));
  PetscCall(ISCreateGeneral(comm, n_valid, da_local, PETSC_OWN_POINTER, &is_to));

  /* Create VecScatter */
  PetscCall(VecScatterCreate(vec, is_from, *vec_local, is_to, scatter));
  PetscCall(ISDestroy(&is_from));
  PetscCall(ISDestroy(&is_to));
  PetscFunctionReturn(PETSC_SUCCESS);
}
