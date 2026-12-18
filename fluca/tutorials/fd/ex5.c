#include <flucafd.h>
#include <flucasys.h>
#include <petscdmstag.h>
#include <petscksp.h>

static const char help[] = "Solve the 2D Poisson equation outside an immersed circle with the ghost-cell immersed boundary\n"
                           "Equation: d2u/dx2 + d2u/dy2 = f in the fluid, u = u_exact on the circle and on the domain walls\n"
                           "Domain: [0,1]x[0,1] minus the disk |x - c| < R\n"
                           "Exact solution: u = cos(2x) sin(3y) + x, so f = -13 cos(2x) sin(3y)\n"
                           "Options:\n"
                           "  -cx <real> : x coordinate of the circle centre (default: 0.51)\n"
                           "  -cy <real> : y coordinate of the circle centre (default: 0.47)\n"
                           "  -r <real>  : circle radius (default: 0.2)\n"
                           "  -sol_view flucacgns:<file> : write the grid, the level set and the solution to a CGNS file\n";

typedef struct {
  PetscReal c[2], R;
} Circle;

/* Manufactured solution and its Laplacian */
static PetscReal Exact(const PetscReal x[])
{ return PetscCosReal(2. * x[0]) * PetscSinReal(3. * x[1]) + x[0]; }
static PetscReal Source(const PetscReal x[])
{ return -13. * PetscCosReal(2. * x[0]) * PetscSinReal(3. * x[1]); }

/* Level set of the body: negative inside the circle, positive in the fluid, zero on the wall */
static PetscErrorCode CircleLevelSet(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  const Circle *circ = (const Circle *)ctx;

  PetscFunctionBeginUser;
  *phi = (x[0] - circ->c[0]) * (x[0] - circ->c[0]) + (x[1] - circ->c[1]) * (x[1] - circ->c[1]) - circ->R * circ->R;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The wall value of a Dirichlet FLUCAFDIBGHOST is component c of the body velocity. Here the "velocity" is just the
   scalar wall data: component 0 carries u_exact on the circle */
static PetscErrorCode WallValue(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = Exact(x);
  u[1] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Dirichlet values on the domain walls */
static PetscErrorCode DomainValue(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  PetscFunctionBeginUser;
  *value = Exact(x);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Build the system operator Select(L, I - G, I - G):
   - FLUID rows:  the Laplacian L u = d2u/dx2 + d2u/dy2;
   - GHOST rows:  u_g - G u = 0, where G u = sum_k w_k u_k + w_b g is the constrained least-squares extension of the
                  fluid values through the wall value g;
   - SOLID rows:  u - G u = 0, where G gives the wall data itself at a SOLID cell, which pins the cell to u_exact. */
static PetscErrorCode CreateSystemOperator(Mesh mesh, FlucaFD *sys)
{
  FlucaFD                  d2x, d2y, lap, ident, ghost, mghost, rows, ops[2];
  FlucaFDBoundaryCondition bcs[4] = {{0}};
  PetscInt                 f;

  PetscFunctionBeginUser;
  for (f = 0; f < 4; ++f) {
    bcs[f].type = FLUCAFD_BC_DIRICHLET;
    bcs[f].fn   = DomainValue;
  }

  /* Laplacian on cell centres with Dirichlet walls */
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 2, 2, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &d2x));
  PetscCall(FlucaFDSetBoundaryConditions(d2x, 0, bcs));
  PetscCall(FlucaFDSetUp(d2x));
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_Y, 2, 2, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &d2y));
  PetscCall(FlucaFDSetBoundaryConditions(d2y, 0, bcs));
  PetscCall(FlucaFDSetUp(d2y));
  ops[0] = d2x;
  ops[1] = d2y;
  PetscCall(FlucaFDSumCreate(2, ops, &lap));
  PetscCall(FlucaFDSetBoundaryConditions(lap, 0, bcs));
  PetscCall(FlucaFDSetUp(lap));

  /* Identity (the zeroth derivative) and the Dirichlet ghost extension of component 0 */
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 1, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &ident));
  PetscCall(FlucaFDSetUp(ident));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &ghost));
  PetscCall(FlucaFDIBGhostSetDirichlet(ghost, 0));
  PetscCall(FlucaFDSetUp(ghost));

  /* I - G */
  PetscCall(FlucaFDScaleCreateConstant(ghost, -1., &mghost));
  PetscCall(FlucaFDSetUp(mghost));
  ops[0] = ident;
  ops[1] = mghost;
  PetscCall(FlucaFDSumCreate(2, ops, &rows));
  PetscCall(FlucaFDSetUp(rows));

  /* Pick the operator per cell type: FLUID, GHOST, SOLID */
  PetscCall(FlucaFDIBSelectCreate(lap, rows, rows, sys));
  PetscCall(FlucaFDSetUp(*sys));

  PetscCall(FlucaFDDestroy(&rows));
  PetscCall(FlucaFDDestroy(&mghost));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(FlucaFDDestroy(&lap));
  PetscCall(FlucaFDDestroy(&d2y));
  PetscCall(FlucaFDDestroy(&d2x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Assemble the matrix of the linear part of sys. Ghost rows reach fit nodes up to five cells away, beyond the DM's
   star stencil, so the nonzero pattern comes from FlucaFDGetOperatorPattern() rather than DMCreateMatrix() */
static PetscErrorCode AssembleMatrix(FlucaFD sys, DM dm, Mat *A)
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
  PetscCall(FlucaFDGetOperatorPattern(sys, dm, dm, prealloc));
  PetscCall(MatAssemblyBegin(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(prealloc, MAT_FINAL_ASSEMBLY));

  PetscCall(MatCreate(PETSC_COMM_WORLD, A));
  PetscCall(MatSetSizes(*A, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(*A, MATAIJ));
  PetscCall(MatSetFromOptions(*A));
  PetscCall(MatSetLocalToGlobalMapping(*A, ltog, ltog));
  PetscCall(MatPreallocatorPreallocate(prealloc, PETSC_TRUE, *A));
  PetscCall(FlucaFDGetOperator(sys, dm, dm, *A));
  PetscCall(MatAssemblyBegin(*A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(*A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatDestroy(&prealloc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef enum {
  FILL_SOURCE, /* v = f at FLUID cells, 0 elsewhere */
  MEASURE_ERROR
} CellTask;

/* Loop over owned cells. FILL_SOURCE writes the source into v. MEASURE_ERROR reads the solution v and returns the
   maximum error over FLUID and over GHOST cells, and the global count of cells per type */
static PetscErrorCode VisitCells(Mesh mesh, DM dm, CellTask task, Vec v, PetscReal err[2], PetscInt counts[3])
{
  Vec                 lv;
  PetscScalar      ***arr;
  const PetscScalar **coord[2];
  PetscInt            s[2], n[2], i, j, slot, cslot;
  PetscReal           x[2], e;
  MeshIBPointType     type;

  PetscFunctionBeginUser;
  if (err) err[0] = err[1] = 0.;
  if (counts) counts[0] = counts[1] = counts[2] = 0;
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], NULL, &n[0], &n[1], NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, 0, &slot));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &cslot));
  PetscCall(DMGetLocalVector(dm, &lv));
  if (task == FILL_SOURCE) PetscCall(VecZeroEntries(lv));
  else PetscCall(DMGlobalToLocal(dm, v, INSERT_VALUES, lv));
  PetscCall(DMStagVecGetArray(dm, lv, &arr));
  for (j = s[1]; j < s[1] + n[1]; ++j)
    for (i = s[0]; i < s[0] + n[0]; ++i) {
      x[0] = PetscRealPart(coord[0][i][cslot]);
      x[1] = PetscRealPart(coord[1][j][cslot]);
      PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (counts) ++counts[type];
      if (task == FILL_SOURCE) {
        if (type == MESH_IB_FLUID) arr[j][i][slot] = Source(x);
      } else {
        e = PetscAbsReal(PetscRealPart(arr[j][i][slot]) - Exact(x));
        if (type == MESH_IB_FLUID) err[0] = PetscMax(err[0], e);
        else if (type == MESH_IB_GHOST) err[1] = PetscMax(err[1], e);
      }
    }
  PetscCall(DMStagVecRestoreArray(dm, lv, &arr));
  if (task == FILL_SOURCE) PetscCall(DMLocalToGlobal(dm, lv, INSERT_VALUES, v));
  PetscCall(DMRestoreLocalVector(dm, &lv));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  if (err) PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, err, 2, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD));
  if (counts) PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM     dm;
  Mesh   mesh;
  IBBody body;
  Circle circ = {
    {0.51, 0.47},
    0.2
  };
  const MeshField field = {"Solution", DMSTAG_ELEMENT, 0, 1};
  FlucaFD         sys;
  Mat             A;
  Vec             u, b, r0;
  KSP             ksp;
  PetscInt        N, counts[3];
  PetscReal       err[2];

  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));

  /* Options */
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-cx", &circ.c[0], NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-cy", &circ.c[1], NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-r", &circ.R, NULL));

  /* Cell-centred grid on the unit square. Every rank needs at least 5 cells in each direction: the ghost-cell fit
     reads values up to 5 cells away through a wide copy of this DM */
  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 32, 32, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 0.));

  /* The mesh with one immersed circle. MeshSetUp() classifies cells as FLUID, GHOST or SOLID and builds a record per
     ghost cell: wall point, normal, image point and fit nodes */
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &body));
  PetscCall(IBBodySetType(body, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(body, CircleLevelSet, &circ));
  PetscCall(IBBodySetVelocityFunction(body, WallValue, NULL, NULL));
  PetscCall(MeshAddBody(mesh, body));
  PetscCall(MeshSetUp(mesh));

  /* Operator and matrix */
  PetscCall(CreateSystemOperator(mesh, &sys));
  PetscCall(AssembleMatrix(sys, dm, &A));

  /* The operator is affine: sys(u) = A u + r0, where r0 = sys(0) collects the domain wall values and the circle wall
     values. Solve A u = b - r0 with b = f at FLUID cells and 0 at GHOST and SOLID cells */
  PetscCall(MeshCreateGlobalVector(mesh, 1, &field, &u)); /* VecView() writes it to CGNS as field "Solution" */
  PetscCall(DMCreateGlobalVector(dm, &b));
  PetscCall(DMCreateGlobalVector(dm, &r0));
  PetscCall(VisitCells(mesh, dm, FILL_SOURCE, b, NULL, counts));
  PetscCall(VecZeroEntries(u));
  PetscCall(VecZeroEntries(r0)); /* FlucaFDApply() adds to its output */
  PetscCall(FlucaFDApply(sys, 0., dm, dm, u, r0));
  PetscCall(VecAXPY(b, -1., r0));

  /* Ghost rows make A nonsymmetric; GMRES is the default */
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetTolerances(ksp, 1e-12, PETSC_CURRENT, PETSC_CURRENT, 1000));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, u));

  /* Report */
  PetscCall(VisitCells(mesh, dm, MEASURE_ERROR, u, err, NULL));
  PetscCall(DMStagGetGlobalSizes(dm, &N, NULL, NULL));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Grid %" PetscInt_FMT "x%" PetscInt_FMT ", h = %g\n", N, N, (double)(1. / N)));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Cells: %" PetscInt_FMT " fluid, %" PetscInt_FMT " ghost, %" PetscInt_FMT " solid\n", counts[MESH_IB_FLUID], counts[MESH_IB_GHOST], counts[MESH_IB_SOLID]));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Max error: fluid %g, ghost %g\n", (double)err[0], (double)err[1]));
  PetscCall(VecViewFromOptions(u, NULL, "-sol_view"));

  /* Cleanup in reverse creation order */
  PetscCall(KSPDestroy(&ksp));
  PetscCall(VecDestroy(&r0));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&u));
  PetscCall(MatDestroy(&A));
  PetscCall(FlucaFDDestroy(&sys));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));

  PetscCall(FlucaFinalize());
}

/*TEST

  test:
    suffix: default
    nsize: 1

  test:
    suffix: fine
    nsize: 1
    args: -stag_grid_x 64 -stag_grid_y 64

  test:
    suffix: offset
    nsize: 1
    args: -cx 0.4 -cy 0.6 -r 0.15 -ksp_converged_reason

TEST*/
