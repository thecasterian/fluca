#include <flucafd.h>
#include <flucasys.h>
#include <petscdmstag.h>

#include "fdtest.h"

static const char help[] = "Test boundary values given as a FlucaFD operator on the input\n"
                           "Options:\n"
                           "  -test_case <interior|corner|low|nonuniform|pattern|reject|at_points> : interpolate u to the x-faces with the Neumann value du/dx = -dv/dy\n"
                           "                                                        at the outlet, with the outlet on the right or on the left,\n"
                           "                                                        a nonzero wall value of v, a stretched x grid, or compare the\n"
                           "                                                        pattern of the operator with its values, or check that a\n"
                           "                                                        value operator on the host itself, on another Mesh, or\n"
                           "                                                        under a TVD operator is rejected, or evaluate the interior\n"
                           "                                                        case at the outlet faces only\n";

/* u = -(1 - 2y) x and v = vw + y (1 - y): div u = 0 */
static PetscErrorCode UExact_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  PetscFunctionBeginUser;
  *value = -(1. - 2. * x[1]) * x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SetField_Private(DM dm, PetscReal vw, Vec x)
{
  Vec                 xl;
  PetscScalar      ***arr;
  const PetscScalar **coord[3] = {NULL, NULL, NULL};
  PetscInt            xs, ys, xm, ym, i, j, ielem, iu, iv;

  PetscFunctionBeginUser;
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &coord[0], &coord[1], &coord[2]));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &ielem));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, 0, &iu));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, 1, &iv));
  PetscCall(DMGetLocalVector(dm, &xl));
  PetscCall(VecZeroEntries(xl));
  PetscCall(DMStagVecGetArray(dm, xl, &arr));
  for (j = ys; j < ys + ym; ++j)
    for (i = xs; i < xs + xm; ++i) {
      PetscReal xc = PetscRealPart(coord[0][i][ielem]), yc = PetscRealPart(coord[1][j][ielem]);

      arr[j][i][iu] = -(1. - 2. * yc) * xc;
      arr[j][i][iv] = vw + yc * (1. - yc);
    }
  PetscCall(DMStagVecRestoreArray(dm, xl, &arr));
  PetscCall(DMLocalToGlobal(dm, xl, INSERT_VALUES, x));
  PetscCall(DMRestoreLocalVector(dm, &xl));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &coord[0], &coord[1], &coord[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Stretch direction 0 to x_i = (i/N)^2, element centers at midpoints */
static PetscErrorCode StretchX_Private(DM dm)
{
  PetscScalar **arr[3] = {NULL, NULL, NULL};
  PetscInt      gx, gm, N, iprev, ielem, i;

  PetscFunctionBeginUser;
  PetscCall(DMStagGetGlobalSizes(dm, &N, NULL, NULL));
  PetscCall(DMStagGetGhostCorners(dm, &gx, NULL, NULL, &gm, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateArrays(dm, &arr[0], &arr[1], &arr[2]));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_LEFT, &iprev));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &ielem));
  for (i = gx; i < gx + gm; ++i) {
    arr[0][i][iprev] = ((PetscReal)i / N) * ((PetscReal)i / N);
    arr[0][i][ielem] = 0.5 * (((PetscReal)i / N) * ((PetscReal)i / N) + ((PetscReal)(i + 1) / N) * ((PetscReal)(i + 1) / N));
  }
  PetscCall(DMStagRestoreProductCoordinateArrays(dm, &arr[0], &arr[1], &arr[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Preallocate an AIJ matrix from the pattern (pattern true) or the values (pattern false) of fd */
static PetscErrorCode CreateFromPreallocator_Private(DM dm, FlucaFD fd, PetscBool pattern, Mat *A)
{
  Mat                    prealloc;
  ISLocalToGlobalMapping ltog;
  PetscInt               m;

  PetscFunctionBeginUser;
  PetscCall(DMStagGetEntries(dm, &m));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &prealloc));
  PetscCall(MatSetType(prealloc, MATPREALLOCATOR));
  PetscCall(MatSetSizes(prealloc, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetLocalToGlobalMapping(prealloc, ltog, ltog));
  PetscCall(MatSetUp(prealloc));
  if (pattern) PetscCall(FlucaFDGetOperatorPattern(fd, dm, dm, prealloc));
  else PetscCall(FlucaFDGetOperator(fd, dm, dm, prealloc));
  PetscCall(MatAssemblyBegin(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatCreate(PETSC_COMM_WORLD, A));
  PetscCall(MatSetSizes(*A, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(*A, MATAIJ));
  PetscCall(MatSetLocalToGlobalMapping(*A, ltog, ltog));
  PetscCall(MatPreallocatorPreallocate(prealloc, PETSC_TRUE, *A));
  PetscCall(MatDestroy(&prealloc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Print the entries of the pattern, then insert the operator's values into it: no entry may be added */
static PetscErrorCode ComparePatternWithValues_Private(DM dm, FlucaFD fd)
{
  Mat       A;
  MatInfo   info;
  PetscReal nz_before;

  PetscFunctionBeginUser;
  PetscCall(CreateFromPreallocator_Private(dm, fd, PETSC_TRUE, &A));
  PetscCall(MatSetOption(A, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
  PetscCall(MatGetInfo(A, MAT_GLOBAL_SUM, &info));
  nz_before = info.nz_used;
  PetscCall(FlucaFDGetOperator(fd, dm, dm, A));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatGetInfo(A, MAT_GLOBAL_SUM, &info));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pattern entries: before %.0f, after inserting the operator %.0f\n", (double)nz_before, (double)info.nz_used));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pattern covers values: %s\n", info.nz_used == nz_before ? "yes" : "no"));
  PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PrintRow_Private(FlucaFD fd, PetscInt i, PetscInt j)
{
  FlucaFDStencilPoint points[64];
  PetscInt            npoints;

  PetscFunctionBeginUser;
  PetscCall(FlucaFDGetStencil(fd, 0., i, j, 0, &npoints, points));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Row (%" PetscInt_FMT ", %" PetscInt_FMT "): %" PetscInt_FMT " points\n", i, j, npoints));
  PetscCall(PrintStencil(2, npoints, points));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PrintFaceValues_Private(DM dm, PetscInt i, Vec y)
{
  Vec            yl;
  PetscScalar ***arr;
  PetscInt       ileft, j;

  PetscFunctionBeginUser;
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_LEFT, 0, &ileft));
  PetscCall(DMGetLocalVector(dm, &yl));
  PetscCall(DMGlobalToLocal(dm, y, INSERT_VALUES, yl));
  PetscCall(DMStagVecGetArrayRead(dm, yl, &arr));
  for (j = 0; j < 4; ++j) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "u at x-face (%" PetscInt_FMT ", %" PetscInt_FMT "): %.6f\n", i, j, (double)PetscRealPart(arr[j][i][ileft])));
  PetscCall(DMStagVecRestoreArrayRead(dm, yl, &arr));
  PetscCall(DMRestoreLocalVector(dm, &yl));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The same values as PrintFaceValues_Private, evaluated at those faces only */
static PetscErrorCode PrintFaceValuesAtPoints_Private(DM dm, FlucaFD fd, PetscInt i, Vec x)
{
  DMStagStencil rows[4];
  PetscScalar   y[4];
  PetscInt      j;

  PetscFunctionBeginUser;
  for (j = 0; j < 4; ++j) {
    rows[j].loc = DMSTAG_LEFT;
    rows[j].i   = i;
    rows[j].j   = j;
    rows[j].k   = 0;
    rows[j].c   = 0;
  }
  PetscCall(FlucaFDApplyAtPoints(fd, 0., dm, x, 4, rows, y));
  for (j = 0; j < 4; ++j) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "u at x-face (%" PetscInt_FMT ", %" PetscInt_FMT "): %.6f\n", i, j, (double)PetscRealPart(y[j])));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* A value operator must not be its own host, must live on the host's Mesh, and is not supported under a TVD operator */
static PetscErrorCode TestReject_Private(DM dm, Mesh mesh, const FlucaFDBoundaryCondition ubcs[])
{
  FlucaFDBoundaryCondition bcs[4];
  DM                       dm2;
  Mesh                     mesh2;
  FlucaFD                  self, other, tvd;
  PetscErrorCode           ierr;

  PetscFunctionBeginUser;
  PetscCall(PetscArraycpy(bcs, ubcs, 4));
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 2, DMSTAG_ELEMENT, 0, DMSTAG_LEFT, 0, &self));
  bcs[1].op = self;
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetBoundaryConditions(self, 0, bcs); /* expected to fail: the error code is the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Value operator on its own host: %s\n", ierr ? "rejected" : "accepted"));
  PetscCall(FlucaFDDestroy(&self));

  PetscCall(DMStagCreateCompatibleDMStag(dm, 0, 1, 2, 0, &dm2));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm2, 0., 1., 0., 1., 0., 0.));
  PetscCall(MeshCartesianCreate(dm2, &mesh2));
  PetscCall(MeshSetUp(mesh2));
  PetscCall(FlucaFDDerivativeCreate(mesh2, FLUCAFD_X, 0, 2, DMSTAG_ELEMENT, 0, DMSTAG_LEFT, 0, &other));
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetBoundaryConditions(other, 0, ubcs); /* expected to fail: the error code is the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Value operator on another Mesh: %s\n", ierr ? "rejected" : "accepted"));
  PetscCall(FlucaFDDestroy(&other));
  PetscCall(MeshDestroy(&mesh2));
  PetscCall(DMDestroy(&dm2));

  PetscCall(FlucaFDSecondOrderTVDCreate(mesh, FLUCAFD_X, 0, 0, &tvd));
  PetscCall(FlucaFDSetBoundaryConditions(tvd, 0, ubcs));
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetUp(tvd); /* expected to fail: the error code is the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Value operator under a TVD operator: %s\n", ierr ? "rejected" : "accepted"));
  PetscCall(FlucaFDDestroy(&tvd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM                       dm;
  Mesh                     mesh;
  FlucaFD                  interp_v, dvdy, comp, op, host;
  FlucaFDBoundaryCondition vbcs[4] = {{0}}, ubcs[4] = {{0}};
  Vec                      x, y;
  char                     test_case[64] = "interior";
  PetscBool                low, pattern;
  PetscReal                vw;
  PetscInt                 outlet, inlet, ib;

  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-test_case", test_case, sizeof(test_case), NULL));
  low     = (PetscBool)!strcmp(test_case, "low");
  pattern = (PetscBool)!strcmp(test_case, "pattern");
  vw      = !strcmp(test_case, "corner") ? 0.5 : 0.;
  outlet  = low ? 0 : 1;
  inlet   = 1 - outlet;
  ib      = low ? 0 : 4;

  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 4, 4, PETSC_DECIDE, PETSC_DECIDE, 0, 1, 2, DMSTAG_STENCIL_BOX, 2, NULL, NULL, &dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 0.));
  if (!strcmp(test_case, "nonuniform")) PetscCall(StretchX_Private(dm));
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(MeshSetUp(mesh));

  /* v: Neumann 0 at the outlet, Dirichlet vw on the walls, Dirichlet 0 at the inlet (never reached) */
  vbcs[outlet].type = FLUCAFD_BC_NEUMANN;
  vbcs[inlet].type  = FLUCAFD_BC_DIRICHLET;
  vbcs[2].type      = FLUCAFD_BC_DIRICHLET;
  vbcs[2].value     = vw;
  vbcs[3].type      = FLUCAFD_BC_DIRICHLET;
  vbcs[3].value     = vw;

  /* op = -(d/dy) of v interpolated to the x-faces */
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 2, DMSTAG_ELEMENT, 1, DMSTAG_LEFT, 0, &interp_v));
  PetscCall(FlucaFDSetUp(interp_v));
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_Y, 1, 2, DMSTAG_LEFT, 0, DMSTAG_LEFT, 0, &dvdy));
  PetscCall(FlucaFDSetUp(dvdy));
  PetscCall(FlucaFDCompositionCreate(interp_v, dvdy, &comp));
  PetscCall(FlucaFDSetUp(comp));
  PetscCall(FlucaFDScaleCreateConstant(comp, -1., &op));
  PetscCall(FlucaFDSetBoundaryConditions(op, 1, vbcs));
  PetscCall(FlucaFDSetUp(op));

  /* host: u interpolated to the x-faces, with du/dx = op at the outlet and the exact u at the other x-face */
  ubcs[outlet].type = FLUCAFD_BC_NEUMANN;
  ubcs[outlet].op   = op;
  ubcs[inlet].type  = FLUCAFD_BC_DIRICHLET;
  ubcs[inlet].fn    = UExact_Private;
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 2, DMSTAG_ELEMENT, 0, DMSTAG_LEFT, 0, &host));
  PetscCall(FlucaFDSetBoundaryConditions(host, 0, ubcs));
  PetscCall(FlucaFDSetBoundaryConditions(host, 1, vbcs));
  PetscCall(FlucaFDSetUp(host));

  if (!strcmp(test_case, "reject")) {
    PetscCall(TestReject_Private(dm, mesh, ubcs));
  } else if (pattern) {
    PetscCall(ComparePatternWithValues_Private(dm, host));
  } else {
    PetscCall(PrintRow_Private(host, ib, !strcmp(test_case, "corner") ? 0 : 1));
    PetscCall(DMCreateGlobalVector(dm, &x));
    PetscCall(VecDuplicate(x, &y));
    PetscCall(SetField_Private(dm, vw, x));
    if (!strcmp(test_case, "at_points")) {
      PetscCall(PrintFaceValuesAtPoints_Private(dm, host, ib, x));
    } else {
      PetscCall(VecZeroEntries(y));
      PetscCall(FlucaFDApply(host, 0., dm, dm, x, y));
      PetscCall(PrintFaceValues_Private(dm, ib, y));
    }
    PetscCall(VecDestroy(&y));
    PetscCall(VecDestroy(&x));
  }

  PetscCall(FlucaFDDestroy(&host));
  PetscCall(FlucaFDDestroy(&op));
  PetscCall(FlucaFDDestroy(&comp));
  PetscCall(FlucaFDDestroy(&dvdy));
  PetscCall(FlucaFDDestroy(&interp_v));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
}

/*TEST

  test:
    suffix: reject
    nsize: 1
    args: -test_case reject

  test:
    suffix: interior
    nsize: 1
    args: -test_case interior

  test:
    suffix: corner
    nsize: 1
    args: -test_case corner

  test:
    suffix: low
    nsize: 1
    args: -test_case low

  test:
    suffix: nonuniform
    nsize: 1
    args: -test_case nonuniform

  test:
    suffix: pattern
    nsize: 1
    args: -test_case pattern

  test:
    suffix: at_points
    nsize: 1
    args: -test_case at_points

TEST*/
