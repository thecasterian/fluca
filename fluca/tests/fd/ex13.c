#include <flucafd.h>
#include <flucasys.h>
#include <petscdmstag.h>

static const char help[] = "Test FLUCAFDIBSELECT: a select must be the outermost operator and takes no boundary conditions\n"
                           "Options:\n"
                           "  -test_case <nested> : case to run\n";

/* Solid for x > 0.71875: element 6 of 8 is a ghost cell, element 7 is solid */
static PetscErrorCode Wall_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = 0.71875 - x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateMesh_Private(IBBodyLevelSetFn *fn, DM *dm, IBBody *body, Mesh *mesh)
{
  PetscFunctionBeginUser;
  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 8, 8, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, dm));
  PetscCall(DMSetUp(*dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(*dm, 0., 1., 0., 1., 0., 0.));
  PetscCall(MeshCartesianCreate(*dm, mesh));
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, body));
  PetscCall(IBBodySetType(*body, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(*body, fn, NULL));
  PetscCall(MeshAddBody(*mesh, *body));
  PetscCall(MeshSetUp(*mesh));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* d2/dx2 on elements with Dirichlet values on the left and right walls */
static PetscErrorCode CreateD2_Private(Mesh mesh, PetscScalar left, PetscScalar right, FlucaFD *fd)
{
  FlucaFDBoundaryCondition bcs[4] = {{0}};

  PetscFunctionBeginUser;
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 2, 2, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, fd));
  bcs[0].type  = FLUCAFD_BC_DIRICHLET;
  bcs[0].value = left;
  bcs[1].type  = FLUCAFD_BC_DIRICHLET;
  bcs[1].value = right;
  PetscCall(FlucaFDSetBoundaryConditions(*fd, 0, bcs));
  PetscCall(FlucaFDSetUp(*fd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* A select must be the outermost operator: setting up a sum over it fails */
static PetscErrorCode TestNested_Private(void)
{
  DM             dm;
  Mesh           mesh;
  IBBody         body;
  FlucaFD        op, sel, sum, bad;
  PetscErrorCode ierr;

  PetscFunctionBeginUser;
  PetscCall(CreateMesh_Private(Wall_Private, &dm, &body, &mesh));
  PetscCall(CreateD2_Private(mesh, 0., 0., &op));
  PetscCall(FlucaFDIBSelectCreate(op, NULL, NULL, &sel));
  PetscCall(FlucaFDSetUp(sel));
  PetscCall(FlucaFDSumCreate(1, &sel, &sum));
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetUp(sum); /* expected to fail: the error code is the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Sum over a select: %s\n", ierr ? "rejected" : "accepted"));

  {
    FlucaFDBoundaryCondition bcs[4] = {{0}};

    bcs[0].type  = FLUCAFD_BC_DIRICHLET;
    bcs[0].value = 1.;
    PetscCall(FlucaFDIBSelectCreate(op, NULL, NULL, &bad));
    PetscCall(FlucaFDSetBoundaryConditions(bad, 0, bcs));
  }
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetUp(bad); /* expected to fail: the error code is the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Boundary conditions on a select: %s\n", ierr ? "rejected" : "accepted"));

  PetscCall(FlucaFDDestroy(&bad));
  PetscCall(FlucaFDDestroy(&sum));
  PetscCall(FlucaFDDestroy(&sel));
  PetscCall(FlucaFDDestroy(&op));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  char      test_case[64] = "nested";
  PetscBool isnested;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-test_case", test_case, sizeof(test_case), NULL));
  PetscCall(PetscStrcmp(test_case, "nested", &isnested));
  if (isnested) PetscCall(TestNested_Private());
  else SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "Unknown -test_case %s", test_case);
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: nested
    nsize: 1
    args: -test_case nested

TEST*/
