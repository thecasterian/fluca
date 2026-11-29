#include <fluca/private/nsimpl.h>

static PetscErrorCode BCAdapterFn_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  NS_BCAdapter *a = (NS_BCAdapter *)ctx;

  PetscFunctionBegin;
  PetscCall(a->fn(dim, t, x, a->comp, value, a->fn_ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode BCAdapterFnDot_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  NS_BCAdapter *a = (NS_BCAdapter *)ctx;

  PetscFunctionBegin;
  PetscCall(a->fn_dot(dim, t, x, a->comp, value, a->fn_dot_ctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* BCs of velocity component d from the Phys: Dirichlet on velocity faces; on outflow faces Neumann, with the value
   operator fd_outflow_div for the normal component and zero for the tangential ones */
static PetscErrorCode GetVelocityBCs_Private(NS ns, PetscInt d, FlucaFDBoundaryCondition bcs[])
{
  PhysBC   bc;
  PetscInt dim, f;
  DM       dm;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  for (f = 0; f < 2 * dim; f++) {
    PetscCall(PhysGetBoundaryCondition(ns->phys, f, &bc));
    if (bc.type == PHYS_BC_OUTFLOW) {
      bcs[f].type  = FLUCAFD_BC_NEUMANN;
      bcs[f].value = 0.;
      bcs[f].op    = d == f / 2 ? ns->fd_outflow_div : NULL;
      continue;
    }
    if (bc.type != PHYS_BC_VELOCITY) continue;
    bcs[f].type = FLUCAFD_BC_DIRICHLET;
    if (!bc.fn) {
      bcs[f].value = 0.;
      continue;
    }
    ns->bcadapters[d][f].fn         = bc.fn;
    ns->bcadapters[d][f].fn_dot     = bc.fn_dot;
    ns->bcadapters[d][f].fn_ctx     = bc.ctx;
    ns->bcadapters[d][f].fn_dot_ctx = bc.fn_dot_ctx;
    ns->bcadapters[d][f].comp       = d;
    bcs[f].fn                       = BCAdapterFn_Private;
    bcs[f].fn_ctx                   = &ns->bcadapters[d][f];
    bcs[f].fn_dot                   = bc.fn_dot ? BCAdapterFnDot_Private : NULL;
    bcs[f].fn_dot_ctx               = &ns->bcadapters[d][f];
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Velocity BCs of velocity component d, from the Phys, on fd. For the outflow-normal component, the BCs of the
   tangential components are set too: the outflow value operator reads them, and its boundary points are evaluated with
   fd's conditions */
PetscErrorCode NSSetVelocityBCs_Internal(NS ns, FlucaFD fd, PetscInt d)
{
  FlucaFDBoundaryCondition bcs[PHYS_MAX_FACES] = {{0}};
  PetscInt                 dim, c_vel, t;
  DM                       dm;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(GetVelocityBCs_Private(ns, d, bcs));
  PetscCall(FlucaFDSetBoundaryConditions(fd, c_vel + d, bcs));
  if (d != ns->outflow_dir) PetscFunctionReturn(PETSC_SUCCESS);
  for (t = 0; t < dim; t++) {
    FlucaFDBoundaryCondition tbcs[PHYS_MAX_FACES] = {{0}};

    if (t == d) continue;
    PetscCall(GetVelocityBCs_Private(ns, t, tbcs));
    PetscCall(FlucaFDSetBoundaryConditions(fd, c_vel + t, tbcs));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* A matrix on the Phys solution DM whose nonzero pattern is exactly what fill inserts into a MATPREALLOCATOR.
   The pattern is laid out as explicit zeros, so MatDuplicate() keeps it, and inserting outside it is an error. */
PetscErrorCode NSCreateMatrix_Internal(NS ns, PetscErrorCode (*fill)(NS, Mat, void *), void *ctx, Mat *A)
{
  ISLocalToGlobalMapping ltog;
  MatType                mtype;
  PetscInt               m;
  Mat                    prealloc;
  DM                     dm;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(DMGetMatType(dm, &mtype));
  PetscCall(DMStagGetEntries(dm, &m));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));

  PetscCall(MatCreate(PetscObjectComm((PetscObject)dm), &prealloc));
  PetscCall(MatSetType(prealloc, MATPREALLOCATOR));
  PetscCall(MatSetSizes(prealloc, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetLocalToGlobalMapping(prealloc, ltog, ltog));
  PetscCall(MatSetUp(prealloc));
  PetscCall(fill(ns, prealloc, ctx));
  PetscCall(MatAssemblyBegin(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(prealloc, MAT_FINAL_ASSEMBLY));

  PetscCall(MatCreate(PetscObjectComm((PetscObject)dm), A));
  PetscCall(MatSetSizes(*A, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(*A, mtype));
  PetscCall(MatSetLocalToGlobalMapping(*A, ltog, ltog));
  PetscCall(MatSetDM(*A, dm));
  PetscCall(MatPreallocatorPreallocate(prealloc, PETSC_TRUE, *A));
  PetscCall(MatDestroy(&prealloc));
  PetscCall(MatSetOption(*A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef struct {
  PetscInt n;
  FlucaFD *fds;
} NS_FDList;

/* fill for NSCreateMatrix_Internal(): the structural pattern of every operator in an NS_FDList */
static PetscErrorCode FillFDListPattern_Private(NS ns, Mat M, void *ctx)
{
  NS_FDList *list = (NS_FDList *)ctx;
  PetscInt   k;
  DM         dm;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  for (k = 0; k < list->n; ++k) PetscCall(FlucaFDGetOperatorPattern(list->fds[k], dm, dm, M));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The outflow value operator at the faces normal to e = outflow_dir: fd_outflow_div = -sum_t d(u_t)/dx_t, the
   interpolation of u_t to the face closing with u_t's homogeneous Neumann condition */
static PetscErrorCode CreateOutflowOperators_Private(NS ns)
{
  PetscInt dim, c_vel, c_U, e = ns->outflow_dir, t, n = 0;
  FlucaFD  terms[PHYS_MAX_DIM];
  FlucaFD  sum;
  DM       dm;
  Mesh     mesh;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  for (t = 0; t < dim; t++) {
    FlucaFD inner, outer;

    if (t == e) continue;
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 0, 2, DMSTAG_ELEMENT, c_vel + t, face_loc[e], c_U, &inner));
    PetscCall(FlucaFDSetUp(inner));
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)t, 1, 2, face_loc[e], c_U, face_loc[e], c_U, &outer));
    PetscCall(FlucaFDSetUp(outer));
    PetscCall(FlucaFDCompositionCreate(inner, outer, &terms[n]));
    PetscCall(FlucaFDSetUp(terms[n]));
    ++n;
    PetscCall(FlucaFDDestroy(&outer));
    PetscCall(FlucaFDDestroy(&inner));
  }
  PetscCall(FlucaFDSumCreate(n, terms, &sum));
  PetscCall(FlucaFDSetUp(sum));
  PetscCall(FlucaFDScaleCreateConstant(sum, -1., &ns->fd_outflow_div));
  for (t = 0; t < dim; t++)
    if (t != e) PetscCall(NSSetVelocityBCs_Internal(ns, ns->fd_outflow_div, t));
  PetscCall(FlucaFDSetUp(ns->fd_outflow_div));
  PetscCall(FlucaFDDestroy(&sum));
  for (t = 0; t < n; t++) PetscCall(FlucaFDDestroy(&terms[t]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The locally owned outflow faces and, for each, the weight a_b of the boundary value in the Dirichlet closure of the
   face-normal pressure derivative Gst there, read from its stencil */
static PetscErrorCode RecordOutflowFaces_Private(NS ns, FlucaFD Gst)
{
  DMStagStencil       row;
  FlucaFDStencilPoint points[64]; /* FLUCAFD_MAX_STENCIL_SIZE */
  PhysBC              bc;
  PetscBool           first[3], last[3];
  PetscInt            dim, c_U, e = ns->outflow_dir, N[3], xs[3], xm[3], lo[3], hi[3], s, n, np, p, i, k, idx[3];
  DM                  dm;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
  PetscCall(DMStagGetCorners(dm, &xs[0], &xs[1], &xs[2], &xm[0], &xm[1], &xm[2], NULL, NULL, NULL));
  PetscCall(DMStagGetIsFirstRank(dm, &first[0], &first[1], &first[2]));
  PetscCall(DMStagGetIsLastRank(dm, &last[0], &last[1], &last[2]));
  for (i = dim; i < 3; i++) {
    xs[i] = 0;
    xm[i] = 1;
  }
  /* Two passes: count, then fill */
  for (p = 0; p < 2; p++) {
    n = 0;
    for (s = 0; s < 2; s++) {
      PetscCall(PhysGetBoundaryCondition(ns->phys, 2 * e + s, &bc));
      if (bc.type != PHYS_BC_OUTFLOW || !(s == 0 ? first[e] : last[e])) continue;
      for (i = 0; i < 3; i++) {
        lo[i] = xs[i];
        hi[i] = xs[i] + xm[i];
      }
      lo[e] = s == 0 ? 0 : N[e];
      hi[e] = lo[e] + 1;
      for (idx[2] = lo[2]; idx[2] < hi[2]; idx[2]++) {
        for (idx[1] = lo[1]; idx[1] < hi[1]; idx[1]++) {
          for (idx[0] = lo[0]; idx[0] < hi[0]; idx[0]++) {
            if (p == 1) {
              row.loc = face_loc[e];
              row.c   = c_U;
              row.i   = idx[0];
              row.j   = idx[1];
              row.k   = idx[2];
              PetscCall(FlucaFDGetStencil(Gst, 0., row.i, row.j, row.k, &np, points));
              ns->outflow_faces[n] = row;
              ns->outflow_ab[n]    = 0.;
              for (k = 0; k < np; k++)
                if (points[k].type == FLUCAFD_STENCIL_BOUNDARY && points[k].boundary_face == 2 * e + s) ns->outflow_ab[n] += points[k].v;
            }
            n++;
          }
        }
      }
    }
    if (p == 0) PetscCall(PetscMalloc2(n, &ns->outflow_faces, n, &ns->outflow_ab));
  }
  ns->n_outflow = n;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* -R = (-T) G_c + G^st as an explicit matrix. G^st is the face-normal pressure derivative with a
   homogeneous Neumann BC on every velocity face, so its boundary-face rows are empty; the two-point
   -T has empty boundary-face rows too (its whole weight is on the boundary datum).
   On outflow faces G^st has the Dirichlet condition p'_b = 0: the closure is affine in p'_b, so the part a_b p'_b,
   which carries mu, is added by the type outside negR, which stays free of mu. There the -T of negR differs from
   fd_negT: it interpolates the pressure gradient G_c p', not a velocity, so it closes by extrapolation instead of the
   velocity's outflow condition. */
static PetscErrorCode CreateNegR_Private(NS ns)
{
  FlucaFDBoundaryCondition pbcs[PHYS_MAX_FACES] = {{0}};
  PhysBC                   bc;
  PetscInt                 dim, c_vel, c_p, c_U, e, f;
  PetscBool                outflow = (PetscBool)(ns->outflow_dir >= 0);
  Mat                      negTmat, Gmat, Gstmat;
  FlucaFD                  Gst[PHYS_MAX_DIM];
  FlucaFD                  negTR[PHYS_MAX_DIM]; /* -T of negR with an outflow face: fd_negT, extrapolating at the outflow faces */
  NS_FDList                lnegT, lG, lGst;
  DM                       dm;
  Mesh                     mesh;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  for (f = 0; f < 2 * dim; f++) {
    PetscCall(PhysGetBoundaryCondition(ns->phys, f, &bc));
    if (bc.type == PHYS_BC_OUTFLOW) {
      pbcs[f].type  = FLUCAFD_BC_DIRICHLET;
      pbcs[f].value = 0.;
      continue;
    }
    if (bc.type != PHYS_BC_VELOCITY) continue;
    pbcs[f].type  = FLUCAFD_BC_NEUMANN;
    pbcs[f].value = 0.;
  }
  for (e = 0; e < dim; e++) {
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 1, 2, DMSTAG_ELEMENT, c_p, face_loc[e], c_U, &Gst[e]));
    PetscCall(FlucaFDSetBoundaryConditions(Gst[e], c_p, pbcs));
    PetscCall(FlucaFDSetUp(Gst[e]));
  }
  if (outflow) {
    PetscCall(RecordOutflowFaces_Private(ns, Gst[ns->outflow_dir]));
    for (e = 0; e < dim; e++) {
      FlucaFDBoundaryCondition vbcs[PHYS_MAX_FACES] = {{0}};
      FlucaFD                  T;

      PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 0, 2, DMSTAG_ELEMENT, c_vel + e, face_loc[e], c_U, &T));
      PetscCall(FlucaFDSetUp(T));
      PetscCall(FlucaFDScaleCreateConstant(T, -1., &negTR[e]));
      PetscCall(FlucaFDGetBoundaryConditions(ns->fd_negT[e], c_vel + e, vbcs));
      for (f = 0; f < 2 * dim; f++) {
        PetscCall(PhysGetBoundaryCondition(ns->phys, f, &bc));
        if (bc.type == PHYS_BC_OUTFLOW) PetscCall(PetscMemzero(&vbcs[f], sizeof(vbcs[f])));
      }
      PetscCall(FlucaFDSetBoundaryConditions(negTR[e], c_vel + e, vbcs));
      PetscCall(FlucaFDSetUp(negTR[e]));
      PetscCall(FlucaFDDestroy(&T));
    }
  }
  lnegT.n   = dim;
  lnegT.fds = outflow ? negTR : ns->fd_negT;
  lG.n      = dim;
  lG.fds    = ns->fd_grad_p;
  lGst.n    = dim;
  lGst.fds  = Gst;
  PetscCall(NSCreateMatrix_Internal(ns, FillFDListPattern_Private, &lnegT, &negTmat));
  PetscCall(NSCreateMatrix_Internal(ns, FillFDListPattern_Private, &lG, &Gmat));
  PetscCall(NSCreateMatrix_Internal(ns, FillFDListPattern_Private, &lGst, &Gstmat));
  for (e = 0; e < dim; e++) {
    PetscCall(FlucaFDGetOperator(lnegT.fds[e], dm, dm, negTmat));
    PetscCall(FlucaFDGetOperator(ns->fd_grad_p[e], dm, dm, Gmat));
    PetscCall(FlucaFDGetOperator(Gst[e], dm, dm, Gstmat));
  }
  PetscCall(MatAssemblyBegin(negTmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(negTmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyBegin(Gmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Gmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyBegin(Gstmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Gstmat, MAT_FINAL_ASSEMBLY));
  PetscCall(MatMatMult(negTmat, Gmat, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &ns->negR));
  PetscCall(MatAXPY(ns->negR, 1., Gstmat, DIFFERENT_NONZERO_PATTERN));
  /* Drop the explicit zeros of the patterns and the entries that cancel, so negR holds its true stencil */
  PetscCall(MatEliminateZeros(ns->negR, PETSC_FALSE));
  PetscCall(MatDestroy(&Gstmat));
  PetscCall(MatDestroy(&Gmat));
  PetscCall(MatDestroy(&negTmat));
  for (e = 0; e < dim; e++) {
    if (outflow) PetscCall(FlucaFDDestroy(&negTR[e]));
    PetscCall(FlucaFDDestroy(&Gst[e]));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Operators of the continuous equations on the Phys solution DM; none carries a time step */
PetscErrorCode NSSetUpSpatialOperators_Internal(NS ns)
{
  PetscInt    dim, c_vel, c_U, c_p, d, e;
  PetscScalar mu;
  FlucaFD     ops[PHYS_MAX_DIM];
  DM          dm;
  Mesh        mesh;

  PetscFunctionBegin;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(PhysGetProperty(ns->phys, PHYS_PROPERTY_VISCOSITY, &mu));
  if (ns->outflow_dir >= 0) PetscCall(CreateOutflowOperators_Private(ns));

  /* fd_laplacian[d] = sum_e d/dx_e(-mu d(u_d)/dx_e); fd_negmu[d][e] is kept so the step can refresh mu */
  for (d = 0; d < dim; d++) {
    for (e = 0; e < dim; e++) {
      FlucaFD inner, outer;

      PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 1, 2, DMSTAG_ELEMENT, c_vel + d, face_loc[e], c_U, &inner));
      PetscCall(FlucaFDSetUp(inner));
      PetscCall(FlucaFDScaleCreateConstant(inner, -mu, &ns->fd_negmu[d][e]));
      PetscCall(FlucaFDSetUp(ns->fd_negmu[d][e]));
      PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 1, 2, face_loc[e], c_U, DMSTAG_ELEMENT, c_vel + d, &outer));
      PetscCall(FlucaFDSetUp(outer));
      PetscCall(FlucaFDCompositionCreate(ns->fd_negmu[d][e], outer, &ops[e]));
      PetscCall(FlucaFDSetUp(ops[e]));
      PetscCall(FlucaFDDestroy(&outer));
      PetscCall(FlucaFDDestroy(&inner));
    }
    PetscCall(FlucaFDSumCreate(dim, ops, &ns->fd_laplacian[d]));
    PetscCall(NSSetVelocityBCs_Internal(ns, ns->fd_laplacian[d], d));
    PetscCall(FlucaFDSetUp(ns->fd_laplacian[d]));
    for (e = 0; e < dim; e++) PetscCall(FlucaFDDestroy(&ops[e]));
  }

  /* fd_grad_p[d] = dp/dx_d; no BC, so FlucaFD closes it one-sided at walls */
  for (d = 0; d < dim; d++) {
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)d, 1, 2, DMSTAG_ELEMENT, c_p, DMSTAG_ELEMENT, c_vel + d, &ns->fd_grad_p[d]));
    PetscCall(FlucaFDSetUp(ns->fd_grad_p[d]));
  }

  /* fd_negT[e] = -(two-point interpolation of u_e to the faces normal to e) */
  for (e = 0; e < dim; e++) {
    FlucaFD T;

    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 0, 2, DMSTAG_ELEMENT, c_vel + e, face_loc[e], c_U, &T));
    PetscCall(FlucaFDSetUp(T));
    PetscCall(FlucaFDScaleCreateConstant(T, -1., &ns->fd_negT[e]));
    PetscCall(NSSetVelocityBCs_Internal(ns, ns->fd_negT[e], e));
    PetscCall(FlucaFDSetUp(ns->fd_negT[e]));
    PetscCall(FlucaFDDestroy(&T));
  }

  /* fd_D = sum_e d/dx_e(U_e) */
  for (e = 0; e < dim; e++) {
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)e, 1, 2, face_loc[e], c_U, DMSTAG_ELEMENT, c_p, &ops[e]));
    PetscCall(FlucaFDSetUp(ops[e]));
  }
  PetscCall(FlucaFDSumCreate(dim, ops, &ns->fd_D));
  PetscCall(FlucaFDSetUp(ns->fd_D));
  for (e = 0; e < dim; e++) PetscCall(FlucaFDDestroy(&ops[e]));

  PetscCall(CreateNegR_Private(ns));

  PetscCall(DMCreateGlobalVector(dm, &ns->zero));
  PetscCall(VecZeroEntries(ns->zero));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode NSDestroySpatialOperators_Internal(NS ns)
{
  PetscInt d, e;

  PetscFunctionBegin;
  for (d = 0; d < PHYS_MAX_DIM; d++) {
    for (e = 0; e < PHYS_MAX_DIM; e++) PetscCall(FlucaFDDestroy(&ns->fd_negmu[d][e]));
    PetscCall(FlucaFDDestroy(&ns->fd_laplacian[d]));
    PetscCall(FlucaFDDestroy(&ns->fd_grad_p[d]));
    PetscCall(FlucaFDDestroy(&ns->fd_negT[d]));
  }
  PetscCall(FlucaFDDestroy(&ns->fd_D));
  PetscCall(FlucaFDDestroy(&ns->fd_outflow_div));
  PetscCall(PetscFree2(ns->outflow_faces, ns->outflow_ab));
  ns->n_outflow = 0;
  PetscCall(MatDestroy(&ns->negR));
  PetscCall(VecDestroy(&ns->zero));
  PetscFunctionReturn(PETSC_SUCCESS);
}
