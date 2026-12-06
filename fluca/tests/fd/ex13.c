#include <flucafd.h>
#include <flucasys.h>
#include <petscdmstag.h>

static const char help[] = "Test FLUCAFDIBSELECT with FLUCAFDIBGHOST: the extension, the system rows, per-type boundary conditions and composition rules\n"
                           "Options:\n"
                           "  -test_case <extension|system_rows|matrix_vs_apply|matrix_vs_apply_rotating|bc_per_type|nested|ghost_in_composition|linear_walls> : case to run\n";

#define OMEGA 1.3

/* Quadratic level sets: phi = |x - c|^2 - R^2 */
typedef struct {
  PetscReal c[2], R;
} Quadric;

static const Quadric circle = {
  {0.51, 0.47},
  0.3
};
/* Cut by the bottom wall; its centre lies below the wall */
static const Quadric edgecircle = {
  {0.51, -0.05},
  0.25
};

static PetscErrorCode Quadric_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  const Quadric *q = (const Quadric *)ctx;

  PetscFunctionBeginUser;
  *phi = (x[0] - q->c[0]) * (x[0] - q->c[0]) + (x[1] - q->c[1]) * (x[1] - q->c[1]) - q->R * q->R;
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

/* The analytic field: the x component of the rotating body velocity */
static PetscReal Field_Private(const PetscReal x[])
{ return -OMEGA * (x[1] - circle.c[1]); }

/* A 32x32 mesh with one circle; vel may be NULL for a body at rest */
static PetscErrorCode CreateCircleMesh_Private(const Quadric *q, IBBodyVelocityFn *vel, DM *dm, IBBody *body, Mesh *mesh)
{
  PetscFunctionBeginUser;
  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 32, 32, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, dm));
  PetscCall(DMSetFromOptions(*dm));
  PetscCall(DMSetUp(*dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(*dm, 0., 1., 0., 1., 0., 0.));
  PetscCall(MeshCartesianCreate(*dm, mesh));
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, body));
  PetscCall(IBBodySetType(*body, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(*body, Quadric_Private, (void *)q));
  if (vel) PetscCall(IBBodySetVelocityFunction(*body, vel, NULL, NULL));
  PetscCall(MeshAddBody(*mesh, *body));
  PetscCall(MeshSetUp(*mesh));
  PetscFunctionReturn(PETSC_SUCCESS);
}

typedef enum {
  VISIT_FILL,
  VISIT_EXTENSION,
  VISIT_RESIDUAL
} VisitMode;

/* Visit every owned cell. FILL sets u to the field at FLUID cells and to a sentinel at GHOST and SOLID cells, so that
   the fit can only read FLUID cells. EXTENSION checks y = E u: FLUID unchanged, SOLID the body velocity, GHOST the
   field. RESIDUAL checks that y is zero at GHOST and SOLID cells. counts holds the global number of cells per type. */
static PetscErrorCode Visit_Private(Mesh mesh, DM dm, VisitMode mode, Vec u, Vec y, PetscInt counts[3])
{
  Vec                 lu, ly;
  const PetscScalar **coord[2];
  const PetscScalar  *au = NULL, *ay = NULL;
  PetscScalar        *aw = NULL;
  PetscInt            s[2], m[2], p[2], cslot, idx, t;
  PetscReal           x[2], f, err, tol;
  MeshIBPointType     type;
  DMStagStencil       st;

  PetscFunctionBeginUser;
  for (t = 0; t < 3; ++t) counts[t] = 0;
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], NULL, &m[0], &m[1], NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &cslot));
  PetscCall(DMGetLocalVector(dm, &lu));
  PetscCall(DMGetLocalVector(dm, &ly));
  if (mode == VISIT_FILL) {
    PetscCall(VecZeroEntries(lu));
    PetscCall(VecGetArray(lu, &aw));
  } else if (mode == VISIT_EXTENSION) {
    PetscCall(DMGlobalToLocal(dm, u, INSERT_VALUES, lu));
    PetscCall(VecGetArrayRead(lu, &au));
  }
  if (mode != VISIT_FILL) {
    PetscCall(DMGlobalToLocal(dm, y, INSERT_VALUES, ly));
    PetscCall(VecGetArrayRead(ly, &ay));
  }
  for (p[1] = s[1]; p[1] < s[1] + m[1]; ++p[1])
    for (p[0] = s[0]; p[0] < s[0] + m[0]; ++p[0]) {
      x[0]   = PetscRealPart(coord[0][p[0]][cslot]);
      x[1]   = PetscRealPart(coord[1][p[1]][cslot]);
      f      = Field_Private(x);
      st.loc = DMSTAG_ELEMENT;
      st.i   = p[0];
      st.j   = p[1];
      st.k   = 0;
      st.c   = 0;
      PetscCall(DMStagStencilToIndexLocal(dm, 2, 1, &st, &idx));
      PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, p[0], p[1], 0, &type));
      ++counts[type];
      switch (mode) {
      case VISIT_FILL:
        aw[idx] = type == MESH_IB_FLUID ? f : 1e6;
        break;
      case VISIT_EXTENSION:
        /* FLUID rows are unchanged exactly; SOLID rows hold the body velocity, GHOST rows the fitted field */
        if (type == MESH_IB_FLUID) PetscCheck(ay[idx] == au[idx], PETSC_COMM_SELF, PETSC_ERR_PLIB, "Fluid cell (%" PetscInt_FMT ", %" PetscInt_FMT ") changed by the extension", p[0], p[1]);
        else {
          tol = type == MESH_IB_SOLID ? 1e-12 : 1e-10;
          err = PetscAbsReal(PetscRealPart(ay[idx]) - f);
          PetscCheck(err < tol, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s cell (%" PetscInt_FMT ", %" PetscInt_FMT "): extension %g, field %g, error %g", MeshIBPointTypes[type], p[0], p[1], (double)PetscRealPart(ay[idx]), (double)f, (double)err);
        }
        break;
      case VISIT_RESIDUAL:
        if (type == MESH_IB_FLUID) break;
        err = PetscAbsScalar(ay[idx]);
        PetscCheck(err < 1e-12, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s row (%" PetscInt_FMT ", %" PetscInt_FMT ") residual %g", MeshIBPointTypes[type], p[0], p[1], (double)err);
        break;
      }
    }
  if (mode == VISIT_FILL) {
    PetscCall(VecRestoreArray(lu, &aw));
    PetscCall(DMLocalToGlobal(dm, lu, INSERT_VALUES, u));
  } else if (mode == VISIT_EXTENSION) PetscCall(VecRestoreArrayRead(lu, &au));
  if (mode != VISIT_FILL) PetscCall(VecRestoreArrayRead(ly, &ay));
  PetscCall(DMRestoreLocalVector(dm, &ly));
  PetscCall(DMRestoreLocalVector(dm, &lu));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* d2/dx2 or d2/dy2 on elements with Dirichlet values on the walls of that direction */
static PetscErrorCode CreateD2Dir_Private(Mesh mesh, FlucaFDDirection dir, PetscScalar lo, PetscScalar hi, FlucaFD *fd)
{
  FlucaFDBoundaryCondition bcs[4] = {{0}};
  PetscInt                 f      = dir == FLUCAFD_X ? 0 : 2;

  PetscFunctionBeginUser;
  PetscCall(FlucaFDDerivativeCreate(mesh, dir, 2, 2, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, fd));
  bcs[f].type      = FLUCAFD_BC_DIRICHLET;
  bcs[f].value     = lo;
  bcs[f + 1].type  = FLUCAFD_BC_DIRICHLET;
  bcs[f + 1].value = hi;
  PetscCall(FlucaFDSetBoundaryConditions(*fd, 0, bcs));
  PetscCall(FlucaFDSetUp(*fd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The extension E = Select(I, G, G) and the system operator Select(L, I - G, I - G), with the Dirichlet ghost row G */
static PetscErrorCode CreateOperators_Private(Mesh mesh, FlucaFD *ident, FlucaFD *ghost, FlucaFD *ext, FlucaFD *sys)
{
  FlucaFD lap, mg, rows, ops[2];

  PetscFunctionBeginUser;
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 1, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, ident));
  PetscCall(FlucaFDSetUp(*ident));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, ghost));
  PetscCall(FlucaFDSetUp(*ghost));
  PetscCall(FlucaFDIBSelectCreate(*ident, *ghost, *ghost, ext));
  PetscCall(FlucaFDSetUp(*ext));

  PetscCall(FlucaFDScaleCreateConstant(*ghost, -1., &mg));
  PetscCall(FlucaFDSetUp(mg));
  ops[0] = *ident;
  ops[1] = mg;
  PetscCall(FlucaFDSumCreate(2, ops, &rows));
  PetscCall(FlucaFDSetUp(rows));
  PetscCall(CreateD2Dir_Private(mesh, FLUCAFD_X, 0., 0., &lap));
  PetscCall(FlucaFDIBSelectCreate(lap, rows, rows, sys));
  PetscCall(FlucaFDSetUp(*sys));
  PetscCall(FlucaFDDestroy(&lap));
  PetscCall(FlucaFDDestroy(&rows));
  PetscCall(FlucaFDDestroy(&mg));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* E u keeps FLUID cells, gives SOLID cells the body velocity and GHOST cells the fitted field, from FLUID inputs only */
static PetscErrorCode TestExtension_Private(void)
{
  DM       dm;
  Mesh     mesh;
  IBBody   body;
  FlucaFD  ident, ghost, ext, sys;
  Vec      u, y;
  PetscInt counts[3];

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&circle, Rotation_Private, &dm, &body, &mesh));
  PetscCall(CreateOperators_Private(mesh, &ident, &ghost, &ext, &sys));
  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMCreateGlobalVector(dm, &y));
  PetscCall(Visit_Private(mesh, dm, VISIT_FILL, u, NULL, counts));
  PetscCall(VecZeroEntries(y));
  PetscCall(FlucaFDApply(ext, 0., dm, dm, u, y));
  PetscCall(Visit_Private(mesh, dm, VISIT_EXTENSION, u, y, counts));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "fluid cells: %" PetscInt_FMT "\nghost cells: %" PetscInt_FMT "\nsolid cells: %" PetscInt_FMT "\n", counts[MESH_IB_FLUID], counts[MESH_IB_GHOST], counts[MESH_IB_SOLID]));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "extension ok: yes\n"));
  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&u));
  PetscCall(FlucaFDDestroy(&sys));
  PetscCall(FlucaFDDestroy(&ext));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The system operator applied to E u is zero at every GHOST and SOLID row */
static PetscErrorCode TestSystemRows_Private(void)
{
  DM       dm;
  Mesh     mesh;
  IBBody   body;
  FlucaFD  ident, ghost, ext, sys;
  Vec      u, eu, r;
  PetscInt counts[3];

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&circle, Rotation_Private, &dm, &body, &mesh));
  PetscCall(CreateOperators_Private(mesh, &ident, &ghost, &ext, &sys));
  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMCreateGlobalVector(dm, &eu));
  PetscCall(DMCreateGlobalVector(dm, &r));
  PetscCall(Visit_Private(mesh, dm, VISIT_FILL, u, NULL, counts));
  PetscCall(VecZeroEntries(eu));
  PetscCall(FlucaFDApply(ext, 0., dm, dm, u, eu));
  PetscCall(VecZeroEntries(r));
  PetscCall(FlucaFDApply(sys, 0., dm, dm, eu, r));
  PetscCall(Visit_Private(mesh, dm, VISIT_RESIDUAL, NULL, r, counts));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost and solid residuals zero: yes\n"));
  PetscCall(VecDestroy(&r));
  PetscCall(VecDestroy(&eu));
  PetscCall(VecDestroy(&u));
  PetscCall(FlucaFDDestroy(&sys));
  PetscCall(FlucaFDDestroy(&ext));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The assembled extension times u equals the matrix-free apply minus the apply-time wall datum, the apply of the zero
   vector; the datum vanishes for a body at rest and is nonzero for a rotating one */
static PetscErrorCode TestMatrixVsApply_Private(PetscBool rotating)
{
  DM                     dm;
  Mesh                   mesh;
  IBBody                 body;
  FlucaFD                ident, ghost, ext, sys;
  Vec                    u, y, y0, ym;
  Mat                    prealloc, A;
  ISLocalToGlobalMapping ltog;
  PetscInt               m, counts[3];
  PetscReal              nrm, nrm0;

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&circle, rotating ? Rotation_Private : NULL, &dm, &body, &mesh));
  PetscCall(CreateOperators_Private(mesh, &ident, &ghost, &ext, &sys));
  PetscCall(DMStagGetEntries(dm, &m));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &prealloc));
  PetscCall(MatSetType(prealloc, MATPREALLOCATOR));
  PetscCall(MatSetSizes(prealloc, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetLocalToGlobalMapping(prealloc, ltog, ltog));
  PetscCall(MatSetUp(prealloc));
  PetscCall(FlucaFDGetOperatorPattern(ext, dm, dm, prealloc));
  PetscCall(MatAssemblyBegin(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(prealloc, MAT_FINAL_ASSEMBLY));
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, m, m, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetType(A, MATAIJ));
  PetscCall(MatSetLocalToGlobalMapping(A, ltog, ltog));
  PetscCall(MatPreallocatorPreallocate(prealloc, PETSC_TRUE, A));
  PetscCall(FlucaFDGetOperator(ext, dm, dm, A));
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMCreateGlobalVector(dm, &y));
  PetscCall(DMCreateGlobalVector(dm, &y0));
  PetscCall(DMCreateGlobalVector(dm, &ym));
  PetscCall(Visit_Private(mesh, dm, VISIT_FILL, u, NULL, counts));
  PetscCall(VecZeroEntries(y));
  PetscCall(FlucaFDApply(ext, 0., dm, dm, u, y));
  PetscCall(VecZeroEntries(y0)); /* FlucaFDApply() adds to y0 */
  PetscCall(VecSet(ym, 0.));
  PetscCall(FlucaFDApply(ext, 0., dm, dm, ym, y0));
  PetscCall(MatMult(A, u, ym));
  PetscCall(VecAXPY(ym, 1., y0));
  PetscCall(VecAXPY(ym, -1., y));
  PetscCall(VecNorm(ym, NORM_INFINITY, &nrm));
  PetscCall(VecNorm(y0, NORM_INFINITY, &nrm0));
  PetscCheck(nrm < 1e-12, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Matrix and apply differ by %g", (double)nrm);
  PetscCheck(rotating == (nrm0 > 1e-3), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Wall datum has norm %g", (double)nrm0);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "matrix matches apply: yes\n"));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "wall datum nonzero: %s\n", nrm0 > 1e-3 ? "yes" : "no"));

  PetscCall(VecDestroy(&ym));
  PetscCall(VecDestroy(&y0));
  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&u));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&prealloc));
  PetscCall(FlucaFDDestroy(&sys));
  PetscCall(FlucaFDDestroy(&ext));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The FLUID and GHOST operands differ in their wall values: applied to zero, each row on the bottom wall yields its own
   operand's value. The ghost operand is G + d2/dy2, a sum over the ghost row. The body is cut by the bottom wall, so
   ghost cells lie on the row j = 0. */
static PetscErrorCode TestBCPerType_Private(void)
{
  DM              dm;
  Mesh            mesh;
  IBBody          body;
  FlucaFD         fluid, d2ghost, ghost, ghostrow, sel, ops[2];
  Vec             x, y, y_local;
  DMStagStencil   pos;
  PetscScalar     val;
  PetscReal       vals[32]  = {0};
  PetscInt        types[32] = {0}, i, n = 32, ncheck = 0;
  MeshIBPointType type;
  PetscInt        s[2], m[2];

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&edgecircle, NULL, &dm, &body, &mesh));
  PetscCall(CreateD2Dir_Private(mesh, FLUCAFD_Y, 1., 3., &fluid));
  PetscCall(CreateD2Dir_Private(mesh, FLUCAFD_Y, 2., 4., &d2ghost));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &ghost));
  PetscCall(FlucaFDSetUp(ghost));
  ops[0] = ghost;
  ops[1] = d2ghost;
  PetscCall(FlucaFDSumCreate(2, ops, &ghostrow));
  {
    /* A sum resolves its boundary points with its own conditions, not its operands' */
    FlucaFDBoundaryCondition bcs[4] = {{0}};

    bcs[2].type  = FLUCAFD_BC_DIRICHLET;
    bcs[2].value = 2.;
    bcs[3].type  = FLUCAFD_BC_DIRICHLET;
    bcs[3].value = 4.;
    PetscCall(FlucaFDSetBoundaryConditions(ghostrow, 0, bcs));
  }
  PetscCall(FlucaFDSetUp(ghostrow));
  PetscCall(FlucaFDIBSelectCreate(fluid, ghostrow, NULL, &sel));
  PetscCall(FlucaFDSetUp(sel));

  PetscCall(DMCreateGlobalVector(dm, &x));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(VecZeroEntries(x));
  PetscCall(VecZeroEntries(y)); /* FlucaFDApply() adds to y */
  PetscCall(FlucaFDApply(sel, 0., dm, dm, x, y));
  PetscCall(DMGetLocalVector(dm, &y_local));
  PetscCall(DMGlobalToLocal(dm, y, INSERT_VALUES, y_local));
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], NULL, &m[0], &m[1], NULL, NULL, NULL, NULL));
  pos.loc = DMSTAG_ELEMENT;
  pos.j   = 0;
  pos.k   = 0;
  pos.c   = 0;
  if (s[1] == 0) {
    for (i = s[0]; i < s[0] + m[0]; ++i) {
      pos.i = i;
      PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, i, 0, 0, &type));
      PetscCall(DMStagVecGetValuesStencil(dm, y_local, 1, &pos, &val));
      vals[i]  = PetscRealPart(val);
      types[i] = type;
    }
  }
  PetscCall(DMRestoreLocalVector(dm, &y_local));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, vals, n, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, types, n, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Select applied to zero along j = 0 (fluid walls 1, 3; ghost walls 2, 4):\n"));
  for (i = 0; i < n; ++i) {
    if (i != 0 && i != n - 1 && types[i] == MESH_IB_FLUID) continue;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "  i = %" PetscInt_FMT " %-7s %g\n", i, MeshIBPointTypes[types[i]], (double)vals[i]));
    ++ncheck;
  }
  PetscCheck(ncheck > 2, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "No ghost cell on the bottom wall row");

  /* The select reads its operands' conditions live: a wall value set after set-up takes effect */
  {
    FlucaFDBoundaryCondition bcs[4] = {{0}};

    bcs[2].type  = FLUCAFD_BC_DIRICHLET;
    bcs[2].value = 7.;
    bcs[3].type  = FLUCAFD_BC_DIRICHLET;
    bcs[3].value = 3.;
    PetscCall(FlucaFDSetBoundaryConditions(fluid, 0, bcs));
  }
  PetscCall(VecZeroEntries(y)); /* FlucaFDApply() adds to y */
  PetscCall(FlucaFDApply(sel, 0., dm, dm, x, y));
  PetscCall(DMGetLocalVector(dm, &y_local));
  PetscCall(DMGlobalToLocal(dm, y, INSERT_VALUES, y_local));
  vals[0] = 0.;
  if (s[1] == 0 && s[0] == 0) {
    pos.i = 0;
    PetscCall(DMStagVecGetValuesStencil(dm, y_local, 1, &pos, &val));
    vals[0] = PetscRealPart(val);
  }
  PetscCall(DMRestoreLocalVector(dm, &y_local));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, vals, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "After setting the fluid bottom wall to 7:\n  i = 0 %g\n", (double)vals[0]));

  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&x));
  PetscCall(FlucaFDDestroy(&sel));
  PetscCall(FlucaFDDestroy(&ghostrow));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&d2ghost));
  PetscCall(FlucaFDDestroy(&fluid));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* An IBGHOST stencil exists only at owned ghost rows: a composition over it is rejected at set-up */
/* The linear field u = x + 2y, used as wall data on the domain walls and on the body */
static PetscErrorCode Linear_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar *value)
{
  PetscFunctionBeginUser;
  *value = x[0] + 2. * x[1];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode LinearBody_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  PetscCall(Linear_Private(dim, t, x, ctx, &u[0]));
  u[1] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Select(L, I - G, I - G) with L = d2/dx2 + d2/dy2 and the linear field as Dirichlet data on every wall reproduces the
   linear field on every row: each operand closes its domain walls with its own stencil, not with the lowest order of
   all the select's operands (the identity) */
static PetscErrorCode TestLinearWalls_Private(void)
{
  DM                       dm;
  Mesh                     mesh;
  IBBody                   body;
  FlucaFD                  d2[2], lap, ident, ghost, mg, rows, sys, ops[2];
  FlucaFDBoundaryCondition bcs[4] = {{0}};
  Vec                      u, y, lu;
  PetscScalar           ***arr;
  const PetscScalar      **coord[2];
  PetscInt                 s[2], m[2], i, j, slot, cslot, f;
  PetscReal                x[2], nrm;

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&circle, LinearBody_Private, &dm, &body, &mesh));
  for (f = 0; f < 4; ++f) {
    bcs[f].type = FLUCAFD_BC_DIRICHLET;
    bcs[f].fn   = Linear_Private;
  }
  for (i = 0; i < 2; ++i) {
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)i, 2, 2, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &d2[i]));
    PetscCall(FlucaFDSetBoundaryConditions(d2[i], 0, bcs));
    PetscCall(FlucaFDSetUp(d2[i]));
  }
  PetscCall(FlucaFDSumCreate(2, d2, &lap));
  PetscCall(FlucaFDSetBoundaryConditions(lap, 0, bcs));
  PetscCall(FlucaFDSetUp(lap));
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 1, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &ident));
  PetscCall(FlucaFDSetUp(ident));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &ghost));
  PetscCall(FlucaFDSetUp(ghost));
  PetscCall(FlucaFDScaleCreateConstant(ghost, -1., &mg));
  PetscCall(FlucaFDSetUp(mg));
  ops[0] = ident;
  ops[1] = mg;
  PetscCall(FlucaFDSumCreate(2, ops, &rows));
  PetscCall(FlucaFDSetUp(rows));
  PetscCall(FlucaFDIBSelectCreate(lap, rows, rows, &sys));
  PetscCall(FlucaFDSetUp(sys));

  /* u = x + 2y at every cell, then y = sys(u) must vanish on every row */
  PetscCall(DMCreateGlobalVector(dm, &u));
  PetscCall(DMCreateGlobalVector(dm, &y));
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], NULL, &m[0], &m[1], NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, 0, &slot));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &cslot));
  PetscCall(DMGetLocalVector(dm, &lu));
  PetscCall(DMStagVecGetArray(dm, lu, &arr));
  for (j = s[1]; j < s[1] + m[1]; ++j)
    for (i = s[0]; i < s[0] + m[0]; ++i) {
      x[0] = PetscRealPart(coord[0][i][cslot]);
      x[1] = PetscRealPart(coord[1][j][cslot]);
      PetscCall(Linear_Private(2, 0., x, NULL, &arr[j][i][slot]));
    }
  PetscCall(DMStagVecRestoreArray(dm, lu, &arr));
  PetscCall(DMLocalToGlobal(dm, lu, INSERT_VALUES, u));
  PetscCall(DMRestoreLocalVector(dm, &lu));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &coord[0], &coord[1], NULL));
  PetscCall(VecZeroEntries(y));
  PetscCall(FlucaFDApply(sys, 0., dm, dm, u, y));
  PetscCall(VecNorm(y, NORM_INFINITY, &nrm));
  PetscCheck(nrm < 1e-9, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Linear field not reproduced: residual %g", (double)nrm);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "linear field reproduced on all rows: yes\n"));

  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&u));
  PetscCall(FlucaFDDestroy(&sys));
  PetscCall(FlucaFDDestroy(&rows));
  PetscCall(FlucaFDDestroy(&mg));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(FlucaFDDestroy(&lap));
  for (i = 0; i < 2; ++i) PetscCall(FlucaFDDestroy(&d2[i]));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TestGhostInComposition_Private(void)
{
  DM             dm;
  Mesh           mesh;
  IBBody         body;
  FlucaFD        ident, ghost, comp;
  PetscErrorCode ierr;
  const char    *text, *specific;

  PetscFunctionBeginUser;
  PetscCall(CreateCircleMesh_Private(&circle, Rotation_Private, &dm, &body, &mesh));
  PetscCall(FlucaFDDerivativeCreate(mesh, FLUCAFD_X, 0, 1, DMSTAG_ELEMENT, 0, DMSTAG_ELEMENT, 0, &ident));
  PetscCall(FlucaFDSetUp(ident));
  PetscCall(FlucaFDIBGhostCreate(mesh, 0, &ghost));
  PetscCall(FlucaFDSetUp(ghost));
  PetscCall(FlucaFDCompositionCreate(ghost, ident, &comp));
  PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
  ierr = FlucaFDSetUp(comp); /* expected to fail: the error code and message are the result under test */
  PetscCall(PetscPopErrorHandler());
  PetscCheck(ierr, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "FlucaFDSetUp() was expected to fail");
  PetscCall(PetscErrorMessage(ierr, &text, &specific));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "error code: %d\nerror message: %s\n", (int)ierr, specific));
  PetscCall(FlucaFDDestroy(&comp));
  PetscCall(FlucaFDDestroy(&ghost));
  PetscCall(FlucaFDDestroy(&ident));
  PetscCall(IBBodyDestroy(&body));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Solid for x > 0.71875: element 6 of 8 is a ghost cell, element 7 is solid */
static PetscErrorCode Wall_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = 0.71875 - x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateWallMesh_Private(IBBodyLevelSetFn *fn, DM *dm, IBBody *body, Mesh *mesh)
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
static PetscErrorCode CreateWallD2_Private(Mesh mesh, PetscScalar left, PetscScalar right, FlucaFD *fd)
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
  PetscCall(CreateWallMesh_Private(Wall_Private, &dm, &body, &mesh));
  PetscCall(CreateWallD2_Private(mesh, 0., 0., &op));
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
  char      test_case[64] = "extension";
  PetscBool is[8];

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-test_case", test_case, sizeof(test_case), NULL));
  PetscCall(PetscStrcmp(test_case, "extension", &is[0]));
  PetscCall(PetscStrcmp(test_case, "system_rows", &is[1]));
  PetscCall(PetscStrcmp(test_case, "matrix_vs_apply", &is[2]));
  PetscCall(PetscStrcmp(test_case, "bc_per_type", &is[3]));
  PetscCall(PetscStrcmp(test_case, "nested", &is[4]));
  PetscCall(PetscStrcmp(test_case, "ghost_in_composition", &is[5]));
  PetscCall(PetscStrcmp(test_case, "matrix_vs_apply_rotating", &is[6]));
  PetscCall(PetscStrcmp(test_case, "linear_walls", &is[7]));
  if (is[0]) PetscCall(TestExtension_Private());
  else if (is[1]) PetscCall(TestSystemRows_Private());
  else if (is[2]) PetscCall(TestMatrixVsApply_Private(PETSC_FALSE));
  else if (is[6]) PetscCall(TestMatrixVsApply_Private(PETSC_TRUE));
  else if (is[3]) PetscCall(TestBCPerType_Private());
  else if (is[4]) PetscCall(TestNested_Private());
  else if (is[5]) PetscCall(TestGhostInComposition_Private());
  else if (is[7]) PetscCall(TestLinearWalls_Private());
  else SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "Unknown -test_case %s", test_case);
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: extension
    nsize: 1
    args: -test_case extension

  test:
    suffix: system_rows
    nsize: 1
    args: -test_case system_rows

  test:
    suffix: matrix_vs_apply
    nsize: 1
    args: -test_case matrix_vs_apply

  test:
    suffix: matrix_vs_apply_par
    nsize: 1
    args: -test_case matrix_vs_apply -stag_grid_x 64 -stag_grid_y 64
    output_file: output/ex13_matrix_vs_apply_par.out

  test:
    suffix: matrix_vs_apply_rotating
    nsize: 1
    args: -test_case matrix_vs_apply_rotating

  test:
    suffix: bc_per_type
    nsize: 1
    args: -test_case bc_per_type

  test:
    suffix: nested
    nsize: 1
    args: -test_case nested

  test:
    suffix: ghost_in_composition
    nsize: 1
    args: -test_case ghost_in_composition

  test:
    suffix: linear_walls
    nsize: 1
    args: -test_case linear_walls

TEST*/
