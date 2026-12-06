#include <flucasys.h>
#include <fluca/private/flucaimpl.h>
#include <petscdmstag.h>

static const char help[] = "Test FlucaDMStagCreateWide_Internal: a box-stencil copy of a star DMStag layout\n"
                           "Options:\n"
                           "  -dim <int> : spatial dimension, 2 or 3 (default: 2)\n"
                           "  -expect_error : print the error code and message of the helper instead of checking the layout\n"
                           "  (DMStag options such as -stag_grid_x and -stag_boundary_type_x set the grid)\n";

static char ErrMessage[PETSC_MAX_PATH_LEN];

static PetscErrorCode RecordErrorHandler_Private(MPI_Comm comm, int line, const char *fun, const char *file, PetscErrorCode n, PetscErrorType p, const char *mess, void *ctx)
{
  PetscFunctionBegin;
  PetscCall(PetscStrncpy(ErrMessage, mess ? mess : "", sizeof(ErrMessage)));
  PetscFunctionReturn(n);
}

/* Value written at an element and location: unique per (i, j, k, location) */
static PetscScalar Value_Private(PetscInt i, PetscInt j, PetscInt k, PetscInt l)
{
  return (PetscScalar)((((k * 100 + j) * 100 + i) * 8) + l + 1);
}

/* Location l is encoded in bits: bit 0 left, bit 1 down, bit 2 back; the element is 0 */
static const DMStagStencilLocation Locs2d[4] = {DMSTAG_ELEMENT, DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_DOWN_LEFT};
static const DMStagStencilLocation Locs3d[8] = {DMSTAG_ELEMENT, DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_DOWN_LEFT, DMSTAG_BACK, DMSTAG_BACK_LEFT, DMSTAG_BACK_DOWN, DMSTAG_BACK_DOWN_LEFT};

/* Whether a point of location l is stored at element index (i, j, k): the elements past the last cell hold only the lower faces and vertices */
static PetscBool Stored_Private(const PetscInt N[3], PetscInt i, PetscInt j, PetscInt k, PetscInt l)
{
  PetscInt idx[3] = {i, j, k}, d;

  for (d = 0; d < 3; ++d)
    if (idx[d] >= N[d] && !(l & (1 << d))) return PETSC_FALSE;
  return PETSC_TRUE;
}

int main(int argc, char **argv)
{
  DM        dm, wide;
  Vec       g, gw, lw;
  PetscInt  dim = 2, N[3] = {1, 1, 1}, dof[4], x[3], m[3], extra[3], i, j, k, l, nloc, sw;
  PetscBool expect_error = PETSC_FALSE;
  DMStagStencilType st;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-dim", &dim, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-expect_error", &expect_error, NULL));
  if (dim == 3) PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 8, 6, 5, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 1, 1, 1, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, NULL, &dm));
  else PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 8, 6, PETSC_DECIDE, PETSC_DECIDE, 1, 1, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
  PetscCall(DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]));

  if (expect_error) {
    PetscErrorCode ierr;

    PetscCall(PetscPushErrorHandler(RecordErrorHandler_Private, NULL));
    ierr = FlucaDMStagCreateWide_Internal(dm, dof, 5, &wide); /* expected to fail: the error is the result under test */
    PetscCall(PetscPopErrorHandler());
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "error code: %d\nmessage: %s\n", (int)ierr, ErrMessage));
  } else {
    PetscCall(FlucaDMStagCreateWide_Internal(dm, dof, 5, &wide));
    PetscCall(DMStagGetGlobalSizes(wide, &N[0], &N[1], &N[2]));
    PetscCall(DMStagGetStencilType(wide, &st));
    PetscCall(DMStagGetStencilWidth(wide, &sw));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "global sizes: %" PetscInt_FMT " %" PetscInt_FMT, N[0], N[1]));
    if (dim == 3) PetscCall(PetscPrintf(PETSC_COMM_WORLD, " %" PetscInt_FMT, N[2]));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "\n"));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "stencil: %s width %" PetscInt_FMT "\n", st == DMSTAG_STENCIL_BOX ? "box" : "other", sw));

    /* Write through dm, read through wide: the values agree only if both share one global layout */
    nloc = dim == 3 ? 8 : 4;
    PetscCall(DMCreateGlobalVector(dm, &g));
    PetscCall(DMCreateGlobalVector(wide, &gw));
    PetscCall(DMStagGetCorners(dm, &x[0], &x[1], &x[2], &m[0], &m[1], &m[2], &extra[0], &extra[1], &extra[2]));
    for (k = x[2]; k < x[2] + m[2] + extra[2]; ++k)
      for (j = x[1]; j < x[1] + m[1] + extra[1]; ++j)
        for (i = x[0]; i < x[0] + m[0] + extra[0]; ++i)
          for (l = 0; l < nloc; ++l) {
            DMStagStencil s;
            PetscScalar   v = Value_Private(i, j, k, l);

            if (!Stored_Private(N, i, j, k, l)) continue;
            s.i = i, s.j = j, s.k = k, s.c = 0, s.loc = dim == 3 ? Locs3d[l] : Locs2d[l];
            PetscCall(DMStagVecSetValuesStencil(dm, g, 1, &s, &v, INSERT_VALUES));
          }
    PetscCall(VecAssemblyBegin(g));
    PetscCall(VecAssemblyEnd(g));
    PetscCall(VecCopy(g, gw));
    PetscCall(DMGetLocalVector(wide, &lw));
    PetscCall(DMGlobalToLocal(wide, gw, INSERT_VALUES, lw));
    for (k = x[2]; k < x[2] + m[2] + extra[2]; ++k)
      for (j = x[1]; j < x[1] + m[1] + extra[1]; ++j)
        for (i = x[0]; i < x[0] + m[0] + extra[0]; ++i)
          for (l = 0; l < nloc; ++l) {
            DMStagStencil s;
            PetscScalar   v;

            if (!Stored_Private(N, i, j, k, l)) continue;
            s.i = i, s.j = j, s.k = k, s.c = 0, s.loc = dim == 3 ? Locs3d[l] : Locs2d[l];
            PetscCall(DMStagVecGetValuesStencil(wide, lw, 1, &s, &v));
            PetscCheck(PetscRealPart(v) == PetscRealPart(Value_Private(i, j, k, l)), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Value mismatch at element (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") location %" PetscInt_FMT, i, j, k, l);
          }
    PetscCall(DMRestoreLocalVector(wide, &lw));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "same global layout: yes\n"));
    PetscCall(VecDestroy(&gw));
    PetscCall(VecDestroy(&g));
    PetscCall(DMDestroy(&wide));
  }
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: layout_2d
    nsize: 1

  test:
    suffix: layout_3d
    nsize: 1
    args: -dim 3

  test:
    suffix: periodic_2d
    nsize: 1
    args: -stag_boundary_type_x periodic

  test:
    suffix: too_small
    nsize: 1
    args: -expect_error -stag_grid_x 4

TEST*/
