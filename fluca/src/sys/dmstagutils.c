#include <fluca/private/flucaimpl.h>

/* Local indices of every slot of the owned elements of dm, mapped to global indices */
static PetscErrorCode OwnedGlobalIndices_Private(DM dm, PetscInt *n, PetscInt **idx)
{
  ISLocalToGlobalMapping ltog;
  PetscInt               x[3], m[3], gx[3], gm[3], extra[3], epe, i, j, k, e, cnt = 0, *loc;

  PetscFunctionBegin;
  PetscCall(DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], &extra[0], &extra[1], &extra[2]));
  PetscCall(DMStagGetGhostCorners(dm, &gx[0], &gx[1], &gx[2], &gm[0], &gm[1], &gm[2]));
  PetscCall(DMStagGetEntriesPerElement(dm, &epe));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(PetscMalloc1(epe * (m[0] + extra[0]) * (m[1] + extra[1]) * (m[2] + extra[2]), &loc));
  PetscCall(PetscMalloc1(epe * (m[0] + extra[0]) * (m[1] + extra[1]) * (m[2] + extra[2]), idx));
  for (k = x[2]; k < x[2] + m[2] + extra[2]; ++k)
    for (j = x[1]; j < x[1] + m[1] + extra[1]; ++j)
      for (i = x[0]; i < x[0] + m[0] + extra[0]; ++i)
        for (e = 0; e < epe; ++e) loc[cnt++] = (((k - gx[2]) * gm[1] + (j - gx[1])) * gm[0] + (i - gx[0])) * epe + e;
  PetscCall(ISLocalToGlobalMappingApply(ltog, cnt, loc, *idx));
  PetscCall(PetscFree(loc));
  *n = cnt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Create a DMStag with the global layout of dm (same sizes, boundaries, rank counts, ownership ranges) but a box stencil of the given width */
PetscErrorCode FlucaDMStagCreateWide_Internal(DM dm, const PetscInt dof[4], PetscInt width, DM *wide)
{
  MPI_Comm        comm;
  PetscInt        dim, N[3], nranks[3], dofs[4], i, d;
  const PetscInt *l[3];
  DMBoundaryType  bt[3];
  PetscBool       same = PETSC_TRUE;

  PetscFunctionBegin;
  PetscCall(PetscObjectGetComm((PetscObject)dm, &comm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
  PetscCall(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
  PetscCall(DMStagGetNumRanks(dm, &nranks[0], &nranks[1], &nranks[2]));
  PetscCall(DMStagGetOwnershipRanges(dm, &l[0], &l[1], &l[2]));
  PetscCall(DMStagGetDOF(dm, &dofs[0], &dofs[1], &dofs[2], &dofs[3]));
  /* DMStag set-up fails with a box stencil whenever any rank owns fewer cells than the stencil width in any direction, periodic or not, on one rank or several */
  for (d = 0; d < dim; ++d)
    for (i = 0; i < nranks[d]; ++i) PetscCheck(l[d][i] >= width, comm, PETSC_ERR_ARG_SIZ, "needs at least %" PetscInt_FMT " cells per rank in each direction, rank owns %" PetscInt_FMT " in direction %" PetscInt_FMT, width, l[d][i], d);
  switch (dim) {
  case 1:
    PetscCall(DMStagCreate1d(comm, bt[0], N[0], dof[0], dof[1], DMSTAG_STENCIL_BOX, width, l[0], wide));
    break;
  case 2:
    PetscCall(DMStagCreate2d(comm, bt[0], bt[1], N[0], N[1], nranks[0], nranks[1], dof[0], dof[1], dof[2], DMSTAG_STENCIL_BOX, width, l[0], l[1], wide));
    break;
  case 3:
    PetscCall(DMStagCreate3d(comm, bt[0], bt[1], bt[2], N[0], N[1], N[2], nranks[0], nranks[1], nranks[2], dof[0], dof[1], dof[2], dof[3], DMSTAG_STENCIL_BOX, width, l[0], l[1], l[2], wide));
    break;
  default:
    SETERRQ(comm, PETSC_ERR_SUP, "Unsupported dimension %" PetscInt_FMT, dim);
  }
  PetscCall(DMSetUp(*wide));
  for (i = 0; i < 4; ++i) same = (PetscBool)(same && dof[i] == dofs[i]);
  if (same) {
    PetscInt *gi, *gw, n, nw;

    PetscCall(OwnedGlobalIndices_Private(dm, &n, &gi));
    PetscCall(OwnedGlobalIndices_Private(*wide, &nw, &gw));
    PetscCheck(n == nw, comm, PETSC_ERR_PLIB, "Wide DMStag owns %" PetscInt_FMT " local entries, the original %" PetscInt_FMT, nw, n);
    PetscCall(PetscArraycmp(gi, gw, n, &same));
    PetscCheck(same, comm, PETSC_ERR_PLIB, "Wide DMStag has a different global ordering than the original");
    PetscCall(PetscFree(gi));
    PetscCall(PetscFree(gw));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
