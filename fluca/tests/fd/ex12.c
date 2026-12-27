#include <flucafd.h>
#include <flucasys.h>
#include <fluca/private/meshimpl.h>
#include <petscdmstag.h>

static const char help[] = "Test FLUCAFDIBGHOST: the ghost-cell extension Select(I, G, G) reproduces quadratic fields at ghost cells\n"
                           "Options:\n"
                           "  -case <dirichlet_zero|dirichlet_rotating|neumann|sphere3d|edge|periodic|periodic_wrap|twocircles|prealloc|accel_rotating|accel_translating> : body, wall condition and field\n"
                           "  (DMStag options such as -stag_boundary_type_x set the grid)\n";

#define OMEGA 1.3

/* Quadratic level sets: phi = |x - c|^2 - R^2 */
typedef struct {
  PetscReal c[3], R;
} Quadric;

static const Quadric circle = {
  {0.51, 0.47, 0.},
  0.3
};
static const Quadric sphere = {
  {0.51, 0.47, 0.53},
  0.3
};
/* Cut by the bottom wall. Its centre lies below the wall: a centre above it makes the normals at the contact line point
   into the wall, and those ghosts then find fewer fluid cells near their (clamped) image points than set-up requires */
static const Quadric edgecircle = {
  {0.51, -0.05, 0.},
  0.25
};
static const Quadric percircle = {
  {0.02, 0.47, 0.},
  0.2
};
/* Its left side lies on the periodic boundary x = 0: fit nodes of the ghosts there lie beyond the DM halo, past the
   boundary */
static const Quadric wrapcircle = {
  {0.2, 0.47, 0.},
  0.2
};
static const Quadric twocircs[2] = {
  {{0.27, 0.5, 0.}, 0.2},
  {{0.73, 0.5, 0.}, 0.2}
};

static PetscReal QuadricValue_Private(PetscInt dim, const PetscReal x[], const Quadric *q)
{
  PetscReal phi = -q->R * q->R;
  PetscInt  d;

  for (d = 0; d < dim; ++d) phi += (x[d] - q->c[d]) * (x[d] - q->c[d]);
  return phi;
}

static PetscErrorCode Quadric_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = QuadricValue_Private(dim, x, (const Quadric *)ctx);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Quadric periodic in x with period 1: the nearest of the copies shifted by -1, 0 and 1 */
static PetscReal PeriodicValue_Private(PetscInt dim, const PetscReal x[], const Quadric *q)
{
  PetscReal y[3], phi, best = PETSC_MAX_REAL;
  PetscInt  s;

  for (s = -1; s <= 1; ++s) {
    y[0] = x[0] + s;
    y[1] = x[1];
    y[2] = x[2];
    phi  = QuadricValue_Private(dim, y, q);
    best = PetscMin(best, phi);
  }
  return best;
}

static PetscErrorCode Periodic_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = PeriodicValue_Private(dim, x, (const Quadric *)ctx);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Rigid rotation about the circle centre */
static PetscErrorCode Rotation_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = -OMEGA * (x[1] - circle.c[1]);
  u[1] = OMEGA * (x[0] - circle.c[0]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

#define ACCEL_OMEGA 1.
#define ACCEL_SCALE -1.
#define ACCEL_TIME  0.5

/* Rigid rotation about the origin, v = Omega (-y, x): a_b = -Omega^2 x */
static PetscErrorCode OriginRotation_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = -ACCEL_OMEGA * x[1];
  u[1] = ACCEL_OMEGA * x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Translation v = (t, 0): a_b = (1, 0) */
static PetscErrorCode Translation_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = t;
  u[1] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode UnitValue_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  PetscFunctionBeginUser;
  *value = 1.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscReal TwoCirclesField_Private(const PetscReal x[])
{ return x[0] * x[0] - x[1] + 0.3 * x[0] * x[1]; }

static PetscErrorCode TwoCirclesVelocity_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = TwoCirclesField_Private(x);
  u[1] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscReal Pressure_Private(const PetscReal x[])
{ return x[0] * x[0] + 0.5 * x[0] * x[1] - x[1] + 0.2; }

/* n . grad p with n the unit normal of the circle, pointing into the fluid */
static PetscErrorCode PressureNormalDerivative_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  PetscReal n[2], len;

  PetscFunctionBeginUser;
  len    = PetscSqrtReal((x[0] - circle.c[0]) * (x[0] - circle.c[0]) + (x[1] - circle.c[1]) * (x[1] - circle.c[1]));
  n[0]   = (x[0] - circle.c[0]) / len;
  n[1]   = (x[1] - circle.c[1]) / len;
  *value = n[0] * (2. * x[0] + 0.5 * x[1]) + n[1] * (0.5 * x[0] - 1.);
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef enum {
  CASE_DIRICHLET_ZERO,
  CASE_DIRICHLET_ROTATING,
  CASE_NEUMANN,
  CASE_SPHERE3D,
  CASE_EDGE,
  CASE_PERIODIC,
  CASE_PERIODIC_WRAP,
  CASE_TWOCIRCLES,
  CASE_PREALLOC,
  CASE_ACCEL_ROTATING,
  CASE_ACCEL_TRANSLATING,
} TestCase;
static const char *const TestCases[] = {"dirichlet_zero", "dirichlet_rotating", "neumann", "sphere3d", "edge", "periodic", "periodic_wrap", "twocircles", "prealloc", "accel_rotating", "accel_translating", "TestCase", "CASE_", NULL};

/* The analytic field of each case */
static PetscReal Field_Private(TestCase tc, PetscInt dim, const PetscReal x[])
{
  switch (tc) {
  case CASE_DIRICHLET_ROTATING:
    return -OMEGA * (x[1] - circle.c[1]);
  case CASE_NEUMANN:
    return Pressure_Private(x);
  case CASE_SPHERE3D:
    return QuadricValue_Private(dim, x, &sphere);
  case CASE_EDGE:
    return QuadricValue_Private(dim, x, &edgecircle);
  case CASE_PERIODIC:
    return PeriodicValue_Private(dim, x, &percircle);
  case CASE_PERIODIC_WRAP:
    return PeriodicValue_Private(dim, x, &wrapcircle);
  case CASE_TWOCIRCLES:
    return TwoCirclesField_Private(x);
  default:
    return QuadricValue_Private(dim, x, &circle);
  }
}

static PetscErrorCode AddBody_Private(Mesh mesh, IBBodyLevelSetFn *fn, const void *ctx, IBBodyVelocityFn *vel)
{
  IBBody body;

  PetscFunctionBeginUser;
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &body));
  PetscCall(IBBodySetType(body, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(body, fn, (void *)ctx));
  if (vel) PetscCall(IBBodySetVelocityFunction(body, vel, NULL, NULL));
  PetscCall(MeshAddBody(mesh, body));
  PetscCall(IBBodyDestroy(&body));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Element centre of (i, j, k) */
static void CellCentre_Private(PetscInt dim, const PetscScalar **coord[], PetscInt slot, PetscInt i, PetscInt j, PetscInt k, PetscReal x[])
{
  x[0] = PetscRealPart(coord[0][i][slot]);
  x[1] = PetscRealPart(coord[1][j][slot]);
  x[2] = dim > 2 ? PetscRealPart(coord[2][k][slot]) : 0.;
}

/* Fill u with the field at every owned cell; with y, instead check y against the field at every owned GHOST cell and
   count them */
static PetscErrorCode FieldLoop_Private(TestCase tc, Mesh mesh, DM dm, Vec u, Vec y, PetscInt *nghost)
{
  Vec                 v;
  const PetscScalar **coord[3] = {NULL, NULL, NULL};
  PetscScalar        *arr;
  PetscInt            dim, s[3] = {0, 0, 0}, m[3] = {1, 1, 1}, p[3], cslot, idx;
  PetscReal           x[3], f, err;
  MeshIBPointType     type;
  DMStagStencil       st;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], &s[2], &m[0], &m[1], &m[2], NULL, NULL, NULL));
  if (dim < 3) {
    s[2] = 0;
    m[2] = 1;
  }
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &coord[0], &coord[1], &coord[2]));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &cslot));
  PetscCall(DMGetLocalVector(dm, &v));
  if (y) PetscCall(DMGlobalToLocal(dm, y, INSERT_VALUES, v));
  else PetscCall(VecZeroEntries(v));
  PetscCall(VecGetArray(v, &arr));
  *nghost = 0;
  for (p[2] = s[2]; p[2] < s[2] + m[2]; ++p[2])
    for (p[1] = s[1]; p[1] < s[1] + m[1]; ++p[1])
      for (p[0] = s[0]; p[0] < s[0] + m[0]; ++p[0]) {
        CellCentre_Private(dim, coord, cslot, p[0], p[1], p[2], x);
        f      = Field_Private(tc, dim, x);
        st.loc = DMSTAG_ELEMENT;
        st.i   = p[0];
        st.j   = p[1];
        st.k   = p[2];
        st.c   = 0;
        PetscCall(DMStagStencilToIndexLocal(dm, dim, 1, &st, &idx));
        if (!y) {
          arr[idx] = f;
          continue;
        }
        PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, p[0], p[1], p[2], &type));
        if (type != MESH_IB_GHOST) continue;
        ++*nghost;
        err = PetscAbsReal(PetscRealPart(arr[idx]) - f);
        PetscCheck(err < 1e-10, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Ghost (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT "): extension %g, field %g, error %g", p[0], p[1], p[2], (double)PetscRealPart(arr[idx]), (double)f, (double)err);
      }
  PetscCall(VecRestoreArray(v, &arr));
  if (!y) PetscCall(DMLocalToGlobal(dm, v, INSERT_VALUES, u));
  PetscCall(DMRestoreLocalVector(dm, &v));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &coord[0], &coord[1], &coord[2]));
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

/* The pattern and the assembled operator have the same nonzeros, and the operator's values add no entry to the pattern */
static PetscErrorCode ComparePattern_Private(DM dm, FlucaFD fd)
{
  Mat       Apattern, Avalue;
  MatInfo   info;
  PetscReal nz_pattern, nz_value, nz_after;

  PetscFunctionBeginUser;
  PetscCall(CreateFromPreallocator_Private(dm, fd, PETSC_TRUE, &Apattern));
  PetscCall(CreateFromPreallocator_Private(dm, fd, PETSC_FALSE, &Avalue));
  PetscCall(MatGetInfo(Apattern, MAT_GLOBAL_SUM, &info));
  nz_pattern = info.nz_used;
  PetscCall(MatGetInfo(Avalue, MAT_GLOBAL_SUM, &info));
  nz_value = info.nz_used;
  PetscCall(MatSetOption(Apattern, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
  PetscCall(FlucaFDGetOperator(fd, dm, dm, Apattern));
  PetscCall(MatAssemblyBegin(Apattern, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Apattern, MAT_FINAL_ASSEMBLY));
  PetscCall(MatGetInfo(Apattern, MAT_GLOBAL_SUM, &info));
  nz_after = info.nz_used;
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "nonzeros: pattern %.0f, operator %.0f\n", (double)nz_pattern, (double)nz_value));
  PetscCheck(nz_pattern == nz_value && nz_after == nz_pattern, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Pattern (%.0f, %.0f after inserting the operator) differs from the operator (%.0f)", (double)nz_pattern, (double)nz_after, (double)nz_value);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pattern equals operator: yes\n"));
  PetscCall(MatDestroy(&Avalue));
  PetscCall(MatDestroy(&Apattern));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The body acceleration datum g of every owned GHOST cell equals g_exact = ACCEL_SCALE (a_b . n) at its wall intercept.
   Applied to zero, a Neumann G gives w_b g at a ghost; the same G with the unit datum gives w_b, so g is their ratio. */
static PetscErrorCode CheckAcceleration_Private(TestCase tc, Mesh mesh, DM dm)
{
  FlucaFD            accel, unit;
  Vec                zero, ya, yu, la, lu;
  const PetscScalar *aa, *au;
  const MeshIBGhost *ghosts, *rec;
  PetscInt           dim, nrec, r, idx, nghost;
  PetscReal          t, g, gex, err;
  DMStagStencil      st;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  t = tc == CASE_ACCEL_TRANSLATING ? ACCEL_TIME : 0.;
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &accel));
  PetscCall(FlucaFDIBGhostSetNeumannBodyAcceleration(accel, ACCEL_SCALE));
  PetscCall(FlucaFDSetUp(accel));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &unit));
  PetscCall(FlucaFDIBGhostSetNeumann(unit, UnitValue_Private, NULL, NULL, NULL));
  PetscCall(FlucaFDSetUp(unit));
  PetscCall(DMCreateGlobalVector(dm, &zero));
  PetscCall(DMCreateGlobalVector(dm, &ya));
  PetscCall(DMCreateGlobalVector(dm, &yu));
  PetscCall(FlucaFDApply(accel, t, dm, dm, zero, ya));
  PetscCall(FlucaFDApply(unit, t, dm, dm, zero, yu));
  PetscCall(DMGetLocalVector(dm, &la));
  PetscCall(DMGetLocalVector(dm, &lu));
  PetscCall(DMGlobalToLocal(dm, ya, INSERT_VALUES, la));
  PetscCall(DMGlobalToLocal(dm, yu, INSERT_VALUES, lu));
  PetscCall(VecGetArrayRead(la, &aa));
  PetscCall(VecGetArrayRead(lu, &au));
  PetscCall(MeshIBGetNumGhosts_Internal(mesh, &nrec));
  PetscCall(MeshIBGetGhosts_Internal(mesh, &ghosts));
  for (r = 0; r < nrec; ++r) {
    rec    = &ghosts[r];
    st.loc = DMSTAG_ELEMENT;
    st.i   = rec->i;
    st.j   = rec->j;
    st.k   = rec->k;
    st.c   = 0;
    PetscCall(DMStagStencilToIndexLocal(dm, dim, 1, &st, &idx));
    g = PetscRealPart(aa[idx]) / PetscRealPart(au[idx]);
    if (tc == CASE_ACCEL_ROTATING) gex = ACCEL_SCALE * (-ACCEL_OMEGA * ACCEL_OMEGA * (rec->x_w[0] * rec->normal[0] + rec->x_w[1] * rec->normal[1]));
    else gex = ACCEL_SCALE * rec->normal[0];
    err = PetscAbsReal(g - gex);
    PetscCheck(err <= 1e-10, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Ghost (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT "): datum %g, exact %g, error %g", rec->i, rec->j, rec->k, (double)g, (double)gex, (double)err);
  }
  PetscCall(VecRestoreArrayRead(lu, &au));
  PetscCall(VecRestoreArrayRead(la, &aa));
  PetscCall(DMRestoreLocalVector(dm, &lu));
  PetscCall(DMRestoreLocalVector(dm, &la));
  nghost = nrec;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &nghost, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost cells: %" PetscInt_FMT "\n", nghost));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "body acceleration data exact: yes\n"));
  PetscCall(VecDestroy(&yu));
  PetscCall(VecDestroy(&ya));
  PetscCall(VecDestroy(&zero));
  PetscCall(FlucaFDDestroy(&unit));
  PetscCall(FlucaFDDestroy(&accel));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM       dm;
  Mesh     mesh;
  FlucaFD  ident, ghost, ext;
  Vec      u, y;
  TestCase tc = CASE_DIRICHLET_ZERO;
  PetscInt nghost;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscOptionsBegin(PETSC_COMM_WORLD, NULL, "FLUCAFDIBGHOST test", NULL);
  PetscCall(PetscOptionsEnum("-case", "Test case", NULL, TestCases, (PetscEnum)tc, (PetscEnum *)&tc, NULL));
  PetscOptionsEnd();

  if (tc == CASE_SPHERE3D) PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 16, 16, 16, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, NULL, &dm));
  else PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 32, 32, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 1.));
  PetscCall(MeshCartesianCreate(dm, &mesh));
  switch (tc) {
  case CASE_DIRICHLET_ROTATING:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &circle, Rotation_Private));
    break;
  case CASE_SPHERE3D:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &sphere, NULL));
    break;
  case CASE_EDGE:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &edgecircle, NULL));
    break;
  case CASE_PERIODIC:
    PetscCall(AddBody_Private(mesh, Periodic_Private, &percircle, NULL));
    break;
  case CASE_PERIODIC_WRAP:
    PetscCall(AddBody_Private(mesh, Periodic_Private, &wrapcircle, NULL));
    break;
  case CASE_TWOCIRCLES:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &twocircs[0], TwoCirclesVelocity_Private));
    PetscCall(AddBody_Private(mesh, Quadric_Private, &twocircs[1], TwoCirclesVelocity_Private));
    break;
  case CASE_ACCEL_ROTATING:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &circle, OriginRotation_Private));
    break;
  case CASE_ACCEL_TRANSLATING:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &circle, Translation_Private));
    break;
  default:
    PetscCall(AddBody_Private(mesh, Quadric_Private, &circle, NULL));
  }
  PetscCall(MeshSetFromOptions(mesh));
  PetscCall(MeshSetUp(mesh));

  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 1, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &ident));
  PetscCall(FlucaFDSetUp(ident));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &ghost));
  if (tc == CASE_NEUMANN) PetscCall(FlucaFDIBGhostSetNeumann(ghost, PressureNormalDerivative_Private, NULL, NULL, NULL));
  PetscCall(FlucaFDSetUp(ghost));
  PetscCall(FlucaFDIBSelectCreate(ident, ghost, ghost, &ext));
  PetscCall(FlucaFDSetUp(ext));

  if (tc == CASE_PREALLOC) PetscCall(ComparePattern_Private(dm, ext));
  else if (tc == CASE_ACCEL_ROTATING || tc == CASE_ACCEL_TRANSLATING) PetscCall(CheckAcceleration_Private(tc, mesh, dm));
  else {
    PetscCall(DMCreateGlobalVector(dm, &u));
    PetscCall(DMCreateGlobalVector(dm, &y));
    PetscCall(FieldLoop_Private(tc, mesh, dm, u, NULL, &nghost));
    PetscCall(VecZeroEntries(y));
    PetscCall(FlucaFDApply(ext, 0., dm, dm, u, y));
    PetscCall(FieldLoop_Private(tc, mesh, dm, u, y, &nghost));
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &nghost, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost cells: %" PetscInt_FMT "\n", nghost));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost values exact: yes\n"));
    PetscCall(VecDestroy(&y));
    PetscCall(VecDestroy(&u));
  }

  PetscCall(FlucaFDDestroy(&ext));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: dirichlet_zero
    nsize: 1
    args: -case dirichlet_zero

  test:
    suffix: dirichlet_aniso
    nsize: 1
    args: -case dirichlet_zero -stag_grid_y 64

  test:
    suffix: dirichlet_rotating
    nsize: 1
    args: -case dirichlet_rotating

  test:
    suffix: dirichlet_rotating_par
    nsize: 1
    args: -case dirichlet_rotating -stag_grid_x 64 -stag_grid_y 64
    output_file: output/ex12_dirichlet_rotating_par.out

  test:
    suffix: neumann
    nsize: 1
    args: -case neumann

  test:
    suffix: sphere3d
    nsize: 1
    args: -case sphere3d

  test:
    suffix: sphere3d_aniso
    nsize: 1
    args: -case sphere3d -stag_grid_z 32

  test:
    suffix: edge
    nsize: 1
    args: -case edge

  test:
    suffix: periodic
    nsize: 1
    args: -case periodic -stag_boundary_type_x periodic

  test:
    suffix: periodic_par
    nsize: 1
    args: -case periodic -stag_boundary_type_x periodic -stag_grid_x 64 -stag_grid_y 64
    output_file: output/ex12_periodic_par.out

  test:
    suffix: periodic_wrap
    nsize: 1
    args: -case periodic_wrap -stag_boundary_type_x periodic

  test:
    suffix: twocircles
    nsize: 1
    args: -case twocircles

  test:
    suffix: prealloc
    nsize: 1
    args: -case prealloc

  test:
    suffix: accel_rotating
    nsize: 1
    args: -case accel_rotating

  test:
    suffix: accel_translating
    nsize: 1
    args: -case accel_translating

TEST*/
