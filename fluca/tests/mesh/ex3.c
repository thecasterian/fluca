#include <flucamesh.h>
#include <flucasys.h>
#include <fluca/private/meshimpl.h>
#include <petscdmstag.h>

static const char help[] = "Test Mesh immersed-boundary classification (FLUID, GHOST, SOLID) and ghost records from level-set bodies\n"
                           "Options:\n"
                           "  -case <circle2d|sphere3d|twocircles|wall|square|none|thin|too_small> : geometry (default: circle2d)\n"
                           "  (DMStag options such as -stag_grid_x set the grid)\n";

/* Quadratic level sets: phi = |x - c|^2 - R^2 reproduces exactly under a quadratic fit */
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
static const Quadric twocircs[2] = {
  {{0.27, 0.5, 0.}, 0.2},
  {{0.73, 0.5, 0.}, 0.2}
};

static PetscErrorCode Quadric_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  const Quadric *q = (const Quadric *)ctx;
  PetscInt       d;

  PetscFunctionBeginUser;
  *phi = -q->R * q->R;
  for (d = 0; d < dim; ++d) *phi += (x[d] - q->c[d]) * (x[d] - q->c[d]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Solid for x > 0.71875 */
static PetscErrorCode Wall_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = 0.71875 - x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Square with corner kinks */
static PetscErrorCode Square_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = PetscMax(PetscAbsReal(x[0] - 0.5), PetscAbsReal(x[1] - 0.5)) - 0.25;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Slab thinner than two cells */
static PetscErrorCode Thin_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  PetscFunctionBeginUser;
  *phi = PetscAbsReal(x[0] - 0.5) - 0.01;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode AddLevelSetBody_Private(Mesh mesh, IBBodyLevelSetFn *fn, const void *ctx)
{
  IBBody body;

  PetscFunctionBeginUser;
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &body));
  PetscCall(IBBodySetType(body, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(body, fn, (void *)ctx));
  PetscCall(MeshAddBody(mesh, body));
  PetscCall(IBBodyDestroy(&body));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Owned index range of a location (faces normal to d include the last face on the last rank) */
static PetscErrorCode GetOwnedRange_Private(DM dm, DMStagStencilLocation loc, PetscInt s[], PetscInt e[])
{
  PetscInt dim, m[3], ne[3], d;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], &s[2], &m[0], &m[1], &m[2], &ne[0], &ne[1], &ne[2]));
  for (d = 0; d < 3; ++d) {
    if (d >= dim) {
      s[d] = 0;
      e[d] = 1;
    } else e[d] = s[d] + m[d] + (MeshIBIsFaceInDir_Private(loc, d) ? ne[d] : 0);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Global counts per type; faces are checked to be FLUID iff an adjacent on-grid cell is FLUID, elements to carry a
   record iff they are GHOST */
static PetscErrorCode PrintCounts_Private(Mesh mesh, DMStagStencilLocation loc, PetscInt fdir)
{
  DM                 dm;
  PetscInt           dim, N[3], s[3], e[3], p[3], q[3], side, cnt[3] = {0, 0, 0};
  PetscBool          periodic, any;
  DMBoundaryType     bt[3];
  MeshIBPointType    type, adj;
  const MeshIBGhost *g;

  PetscFunctionBeginUser;
  PetscCall(MeshGetDM(mesh, &dm));
  PetscCall(MeshGetDimension(mesh, &dim));
  PetscCall(DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]));
  PetscCall(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
  PetscCall(GetOwnedRange_Private(dm, loc, s, e));
  for (p[2] = s[2]; p[2] < e[2]; ++p[2])
    for (p[1] = s[1]; p[1] < e[1]; ++p[1])
      for (p[0] = s[0]; p[0] < e[0]; ++p[0]) {
        PetscCall(MeshGetIBPointType(mesh, loc, p[0], p[1], p[2], &type));
        ++cnt[type];
        if (fdir < 0) {
          PetscCall(MeshIBGetGhost_Internal(mesh, p[0], p[1], p[2], &g));
          PetscCheck((type == MESH_IB_GHOST) == (g != NULL), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Element (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") is %s but has%s a ghost record", p[0], p[1], p[2], MeshIBPointTypes[type], g ? "" : " no");
          continue;
        }
        PetscCheck(type != MESH_IB_GHOST, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Face classified GHOST");
        periodic = (PetscBool)(bt[fdir] == DM_BOUNDARY_PERIODIC);
        any      = PETSC_FALSE;
        for (side = -1; side <= 0; ++side) {
          q[0] = p[0];
          q[1] = p[1];
          q[2] = p[2];
          q[fdir] += side;
          if (!periodic && (q[fdir] < 0 || q[fdir] >= N[fdir])) continue;
          PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, q[0], q[1], q[2], &adj));
          if (adj == MESH_IB_FLUID) any = PETSC_TRUE;
        }
        PetscCheck((type == MESH_IB_FLUID) == any, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Face (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT ") is %s, adjacent fluid cell: %s", p[0], p[1], p[2], MeshIBPointTypes[type], any ? "yes" : "no");
      }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, cnt, 3, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: fluid %" PetscInt_FMT ", ghost %" PetscInt_FMT ", solid %" PetscInt_FMT "\n", DMStagStencilLocations[loc], cnt[0], cnt[1], cnt[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Global record and fallback counts and nnb range (max reduced as the min of -nnb); with q, check every intercept and normal against the quadric */
static PetscErrorCode PrintRecords_Private(Mesh mesh, const Quadric *q)
{
  PetscInt           dim, n, r, d, cnt[2], range[2] = {PETSC_INT_MAX, PETSC_INT_MAX};
  const MeshIBGhost *ghosts;
  PetscReal          xg[3], foot[3], nrm[3], len, ew, en;

  PetscFunctionBeginUser;
  PetscCall(MeshGetDimension(mesh, &dim));
  PetscCall(MeshIBGetNumGhosts_Internal(mesh, &n));
  PetscCall(MeshIBGetGhosts_Internal(mesh, &ghosts));
  cnt[0] = n;
  cnt[1] = 0;
  for (r = 0; r < n; ++r) {
    if (ghosts[r].fallback) ++cnt[1];
    range[0] = PetscMin(range[0], ghosts[r].nnb);
    range[1] = PetscMin(range[1], -ghosts[r].nnb);
    if (!q) continue;
    PetscCall(MeshIBGetPointCoordinate_Internal(mesh, DMSTAG_ELEMENT, ghosts[r].i, ghosts[r].j, ghosts[r].k, xg));
    len = 0.;
    for (d = 0; d < dim; ++d) len += (xg[d] - q->c[d]) * (xg[d] - q->c[d]);
    len = PetscSqrtReal(len);
    ew  = 0.;
    en  = 0.;
    for (d = 0; d < dim; ++d) {
      nrm[d]  = (xg[d] - q->c[d]) / len;
      foot[d] = q->c[d] + q->R * nrm[d];
      ew += (ghosts[r].x_w[d] - foot[d]) * (ghosts[r].x_w[d] - foot[d]);
      en += (ghosts[r].normal[d] - nrm[d]) * (ghosts[r].normal[d] - nrm[d]);
    }
    PetscCheck(PetscSqrtReal(ew) < 1e-12 && PetscSqrtReal(en) < 1e-12, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Ghost (%" PetscInt_FMT ", %" PetscInt_FMT ", %" PetscInt_FMT "): intercept error %g, normal error %g", ghosts[r].i, ghosts[r].j, ghosts[r].k, (double)PetscSqrtReal(ew), (double)PetscSqrtReal(en));
  }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, cnt, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, range, 2, MPIU_INT, MPI_MIN, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost records %" PetscInt_FMT ", fallback %" PetscInt_FMT "\n", cnt[0], cnt[1]));
  if (cnt[0]) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "nnb: min %" PetscInt_FMT ", max %" PetscInt_FMT "\n", range[0], -range[1]));
  if (q) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "intercepts exact: yes\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM             dm;
  Mesh           mesh;
  char           cs[64] = "circle2d";
  PetscBool      iscircle, is3d, istwo, iswall, issquare, isnone, isthin, istoosmall;
  PetscInt       nb, dim;
  PetscErrorCode ierr;
  const char    *text;
  const char    *specific;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-case", cs, sizeof(cs), NULL));
  PetscCall(PetscStrcmp(cs, "circle2d", &iscircle));
  PetscCall(PetscStrcmp(cs, "sphere3d", &is3d));
  PetscCall(PetscStrcmp(cs, "twocircles", &istwo));
  PetscCall(PetscStrcmp(cs, "wall", &iswall));
  PetscCall(PetscStrcmp(cs, "square", &issquare));
  PetscCall(PetscStrcmp(cs, "none", &isnone));
  PetscCall(PetscStrcmp(cs, "thin", &isthin));
  PetscCall(PetscStrcmp(cs, "too_small", &istoosmall));
  PetscCheck(iscircle || is3d || istwo || iswall || issquare || isnone || isthin || istoosmall, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG, "Unknown -case %s", cs);

  if (is3d) PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 16, 16, 16, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, NULL, &dm));
  else PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 32, 32, PETSC_DECIDE, PETSC_DECIDE, 0, 1, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 1.));
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(MeshGetDimension(mesh, &dim));

  if (iscircle || istoosmall) PetscCall(AddLevelSetBody_Private(mesh, Quadric_Private, &circle));
  else if (is3d) PetscCall(AddLevelSetBody_Private(mesh, Quadric_Private, &sphere));
  else if (istwo) {
    PetscCall(AddLevelSetBody_Private(mesh, Quadric_Private, &twocircs[0]));
    PetscCall(AddLevelSetBody_Private(mesh, Quadric_Private, &twocircs[1]));
  } else if (iswall) PetscCall(AddLevelSetBody_Private(mesh, Wall_Private, NULL));
  else if (issquare) PetscCall(AddLevelSetBody_Private(mesh, Square_Private, NULL));
  else if (isthin) PetscCall(AddLevelSetBody_Private(mesh, Thin_Private, NULL));
  PetscCall(MeshSetFromOptions(mesh));

  if (isthin || istoosmall) {
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
    ierr = MeshSetUp(mesh); /* expected to fail: the error message is the result under test */
    PetscCall(PetscPopErrorHandler());
    PetscCheck(ierr, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "MeshSetUp() was expected to fail");
    PetscCall(PetscErrorMessage(ierr, &text, &specific));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "MeshSetUp error: %s\n", specific));
  } else {
    PetscCall(MeshSetUp(mesh));
    PetscCall(MeshGetNumBodies(mesh, &nb));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "bodies: %" PetscInt_FMT "\n", nb));
    PetscCall(PrintCounts_Private(mesh, DMSTAG_ELEMENT, -1));
    PetscCall(PrintCounts_Private(mesh, DMSTAG_LEFT, 0));
    PetscCall(PrintCounts_Private(mesh, DMSTAG_DOWN, 1));
    if (dim == 3) PetscCall(PrintCounts_Private(mesh, DMSTAG_BACK, 2));
    PetscCall(PrintRecords_Private(mesh, iscircle ? &circle : is3d ? &sphere : NULL));
  }

  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: circle2d
    nsize: 1
    args: -case circle2d

  test:
    suffix: circle2d_aniso
    nsize: 1
    args: -case circle2d -stag_grid_y 96

  test:
    suffix: sphere3d
    nsize: 1
    args: -case sphere3d

  test:
    suffix: twocircles
    nsize: 1
    args: -case twocircles

  test:
    suffix: wall
    nsize: 1
    args: -case wall

  test:
    suffix: square
    nsize: 1
    args: -case square

  test:
    suffix: none
    nsize: 1
    args: -case none

  test:
    suffix: thin
    nsize: 1
    args: -case thin -stag_grid_x 31

  test:
    suffix: too_small
    nsize: 1
    args: -case too_small -stag_grid_x 4

TEST*/
