#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>

static const char help[] = "2D circular Couette flow between two immersed cylinders (ghost-cell immersed boundary)\n"
                           "Domain [-1, 1]^2 with no-slip walls. Inner cylinder r < R1 = 0.3 rotates at Omega = 1; outer body r > R2 = 0.8\n"
                           "is at rest, so the fluid is the annulus R1 < r < R2. rho = 1, mu = 0.015 (Re = rho Omega R1 (R2 - R1) / mu = 10).\n"
                           "Exact solution: u_theta = a r + b / r with a = -Omega R1^2 / (R2^2 - R1^2), b = Omega R1^2 R2^2 / (R2^2 - R1^2),\n"
                           "p = rho (a^2 r^2 / 2 + 2 a b ln r - b^2 / (2 r^2)) + const.\n"
                           "Printed after the run (L1 is the mean over the cells, Linf the maximum):\n"
                           "  velocity error |u - u_exact| in the band (FLUID cells with a GHOST star neighbour) and the interior (other FLUID)\n"
                           "  mean-removed pressure error over FLUID cells\n"
                           "  odd-even amplitude rms((p_{i+1} - 2 p_i + p_{i-1}) / 4) along x, three FLUID cells, 0.36 < r < 0.74\n"
                           "  max change of u and p over FLUID cells during the last step\n"
                           "  pinned-row residual [(I - G_N) p]_k, the mass leak through the walls\n"
                           "Options:\n"
                           "  -stag_grid_x <int>, -stag_grid_y <int> : grid cells per direction (default: 32 x 32)\n"
                           "  -from_rest                             : start from rest instead of the exact solution (default: false)\n"
                           "  -ns_time_step_size <real>, -ns_max_time <real>, -ns_max_steps <int> : time stepping (default: 0.02, unlimited, unlimited; at least one of max time and max steps is required)\n";

typedef struct {
  PetscReal R1, R2, Omega, rho, mu, a, b;
  Phys      phys;
  Mesh      mesh;
  Vec       prev;   /* solution at the previous monitor call */
  PetscReal du, dp; /* max change of u and p over FLUID cells during the last step */
} AppCtx;

/* Inner body: phi = r - R1, negative inside the cylinder */
static PetscErrorCode InnerLevelSet_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  AppCtx *app = (AppCtx *)ctx;

  PetscFunctionBeginUser;
  *phi = PetscSqrtReal(x[0] * x[0] + x[1] * x[1]) - app->R1;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Outer body: phi = R2 - r, negative outside the outer cylinder; the Mesh takes the minimum of the two */
static PetscErrorCode OuterLevelSet_Private(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  AppCtx *app = (AppCtx *)ctx;

  PetscFunctionBeginUser;
  *phi = app->R2 - PetscSqrtReal(x[0] * x[0] + x[1] * x[1]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Rigid rotation of the inner cylinder: u = Omega (-y, x) */
static PetscErrorCode InnerVelocity_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  AppCtx *app = (AppCtx *)ctx;

  PetscFunctionBeginUser;
  u[0] = -app->Omega * x[1];
  u[1] = app->Omega * x[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode InnerVelocityDot_Private(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  PetscFunctionBeginUser;
  u[0] = 0.;
  u[1] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Exact velocity (u, v) and pressure at x */
static void Exact_Private(const AppCtx *app, const PetscReal x[], PetscReal u[], PetscReal *p)
{
  PetscReal r = PetscSqrtReal(x[0] * x[0] + x[1] * x[1]), ut = app->a * r + app->b / r;

  u[0] = -ut * x[1] / r;
  u[1] = ut * x[0] / r;
  *p   = app->rho * (0.5 * app->a * app->a * r * r + 2. * app->a * app->b * PetscLogReal(r) - 0.5 * app->b * app->b / (r * r));
}

/* The exact solution at FLUID cells and faces, zero elsewhere; NS extends the state to the GHOST cells at step 0 */
static PetscErrorCode FillExact_Private(AppCtx *app, Vec X)
{
  DM                  dm;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscInt            c_vel, c_U, c_p, xs, ys, xm, ym, nx, ny, se, sl, i, j, d;
  MeshIBPointType     type;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(app->phys, &dm));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecZeroEntries(X));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, &nx, &ny, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &se));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_LEFT, &sl));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  for (j = ys; j < ys + ym + ny; ++j) {
    for (i = xs; i < xs + xm + nx; ++i) {
      PetscReal     x[2], u[2], p;
      PetscScalar   val;
      DMStagStencil st;

      st.i = i;
      st.j = j;
      st.k = 0;
      /* Faces normal to x (LEFT) and y (DOWN) carry the normal velocity component */
      for (d = 0; d < 2; ++d) {
        if ((d == 0 && j == ys + ym) || (d == 1 && i == xs + xm)) continue;
        st.loc = d == 0 ? DMSTAG_LEFT : DMSTAG_DOWN;
        PetscCall(MeshGetIBPointType(app->mesh, st.loc, i, j, 0, &type));
        if (type != MESH_IB_FLUID) continue;
        x[0] = PetscRealPart(arrc[0][i][d == 0 ? sl : se]);
        x[1] = PetscRealPart(arrc[1][j][d == 1 ? sl : se]);
        Exact_Private(app, x, u, &p);
        st.c = c_U;
        val  = u[d];
        PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &val, INSERT_VALUES));
      }
      if (i == xs + xm || j == ys + ym) continue;
      st.loc = DMSTAG_ELEMENT;
      PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (type != MESH_IB_FLUID) continue;
      x[0] = PetscRealPart(arrc[0][i][se]);
      x[1] = PetscRealPart(arrc[1][j][se]);
      Exact_Private(app, x, u, &p);
      for (d = 0; d < 2; ++d) {
        st.c = c_vel + d;
        val  = u[d];
        PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &val, INSERT_VALUES));
      }
      st.c = c_p;
      val  = p;
      PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &val, INSERT_VALUES));
    }
  }
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(VecAssemblyBegin(X));
  PetscCall(VecAssemblyEnd(X));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Max change of the velocity and the pressure over FLUID cells since the previous call; called before the first step
   and after every step, so after the run it holds the change during the last step */
static PetscErrorCode StepChange_Private(NS ns, void *ctx)
{
  AppCtx         *app = (AppCtx *)ctx;
  DM              dm;
  Vec             sol, l;
  PetscReal       lo[2] = {0., 0.}, gl[2];
  PetscInt        c_vel, c_p, xs, ys, xm, ym, iu, iv, ip, i, j;
  PetscScalar  ***arr;
  MeshIBPointType type;

  PetscFunctionBeginUser;
  PetscCall(NSGetSolution(ns, &sol));
  if (!app->prev) {
    PetscCall(VecDuplicate(sol, &app->prev));
    PetscCall(VecCopy(sol, app->prev));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(PhysGetSolutionDM(app->phys, &dm));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel, &iu));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel + 1, &iv));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_p, &ip));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  /* prev becomes the change over the step; its local form gives array access */
  PetscCall(VecAYPX(app->prev, -1., sol));
  PetscCall(DMGetLocalVector(dm, &l));
  PetscCall(DMGlobalToLocal(dm, app->prev, INSERT_VALUES, l));
  PetscCall(DMStagVecGetArrayRead(dm, l, &arr));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (type != MESH_IB_FLUID) continue;
      lo[0] = PetscMax(lo[0], PetscAbsScalar(arr[j][i][iu]));
      lo[0] = PetscMax(lo[0], PetscAbsScalar(arr[j][i][iv]));
      lo[1] = PetscMax(lo[1], PetscAbsScalar(arr[j][i][ip]));
    }
  }
  PetscCall(DMStagVecRestoreArrayRead(dm, l, &arr));
  PetscCall(DMRestoreLocalVector(dm, &l));
  PetscCallMPI(MPIU_Allreduce(lo, gl, 2, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)dm)));
  app->du = gl[0];
  app->dp = gl[1];
  PetscCall(VecCopy(sol, app->prev));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Errors against the exact solution, the odd-even amplitude, the last step change and the pinned-row residual */
static PetscErrorCode Report_Private(NS ns, AppCtx *app)
{
  DM                  dm;
  Vec                 sol, sl;
  PetscScalar      ***arr;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscScalar         res;
  PetscReal           sum[6] = {0., 0., 0., 0., 0., 0.}, gsum[6], mx[2] = {0., 0.}, gmx[2], pmean, nfluid, t;
  PetscInt            c_vel, c_p, xs, ys, xm, ym, Nx, Ny, se, iu, iv, ip, i, j, k, step;
  MeshIBPointType     type, ntype;
  const PetscInt      di[4] = {-1, 1, 0, 0}, dj[4] = {0, 0, -1, 1};

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(app->phys, &dm));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel, &iu));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel + 1, &iv));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_p, &ip));
  PetscCall(DMStagGetGlobalSizes(dm, &Nx, &Ny, NULL));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &se));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(NSGetSolution(ns, &sol));
  PetscCall(DMGetLocalVector(dm, &sl));
  PetscCall(DMGlobalToLocal(dm, sol, INSERT_VALUES, sl));
  PetscCall(DMStagVecGetArrayRead(dm, sl, &arr));

  /* Pass 1: velocity errors in the band and the interior; mean pressure error over FLUID cells for the mean removal.
     sum[] = {band L1 sum, band count, interior L1 sum, interior count, pressure error sum, FLUID count} */
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal x[2], u[2], p, e;
      PetscBool band = PETSC_FALSE;

      PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (type != MESH_IB_FLUID) continue;
      for (k = 0; k < 4; ++k) {
        if (i + di[k] < 0 || i + di[k] >= Nx || j + dj[k] < 0 || j + dj[k] >= Ny) continue;
        PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i + di[k], j + dj[k], 0, &ntype));
        if (ntype == MESH_IB_GHOST) band = PETSC_TRUE;
      }
      x[0] = PetscRealPart(arrc[0][i][se]);
      x[1] = PetscRealPart(arrc[1][j][se]);
      Exact_Private(app, x, u, &p);
      e = PetscSqrtReal(PetscSqr(PetscRealPart(arr[j][i][iu]) - u[0]) + PetscSqr(PetscRealPart(arr[j][i][iv]) - u[1]));
      sum[band ? 0 : 2] += e;
      sum[band ? 1 : 3] += 1.;
      mx[band ? 0 : 1] = PetscMax(mx[band ? 0 : 1], e);
      sum[4] += PetscRealPart(arr[j][i][ip]) - p;
      sum[5] += 1.;
    }
  }
  PetscCallMPI(MPIU_Allreduce(sum, gsum, 6, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)dm)));
  PetscCallMPI(MPIU_Allreduce(mx, gmx, 2, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)dm)));
  PetscCall(NSGetTime(ns, &t));
  PetscCall(NSGetTimeStep(ns, &step));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Step %" PetscInt_FMT ", time %g\n", step, (double)t));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Velocity error, band (%.0f cells):     L1 %.4e, Linf %.4e\n", (double)gsum[1], (double)(gsum[0] / PetscMax(gsum[1], 1.)), (double)gmx[0]));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Velocity error, interior (%.0f cells): L1 %.4e, Linf %.4e\n", (double)gsum[3], (double)(gsum[2] / PetscMax(gsum[3], 1.)), (double)gmx[1]));
  nfluid = gsum[5];
  pmean  = gsum[4] / PetscMax(nfluid, 1.);

  /* Pass 2: mean-removed pressure error over FLUID cells, and the odd-even amplitude along x.
     sum[] = {pressure L1 sum, odd-even sum of squares, odd-even count} */
  sum[0] = sum[1] = sum[2] = 0.;
  mx[0]                    = 0.;
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal x[2], u[2], p, e, r, s;
      PetscBool three = PETSC_TRUE;

      PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (type != MESH_IB_FLUID) continue;
      x[0] = PetscRealPart(arrc[0][i][se]);
      x[1] = PetscRealPart(arrc[1][j][se]);
      Exact_Private(app, x, u, &p);
      e = PetscAbsReal(PetscRealPart(arr[j][i][ip]) - p - pmean);
      sum[0] += e;
      mx[0] = PetscMax(mx[0], e);
      r     = PetscSqrtReal(x[0] * x[0] + x[1] * x[1]);
      if (r <= 0.36 || r >= 0.74 || i == 0 || i == Nx - 1) continue;
      for (k = 0; k < 2; ++k) {
        PetscCall(MeshGetIBPointType(app->mesh, DMSTAG_ELEMENT, i + di[k], j, 0, &ntype));
        if (ntype != MESH_IB_FLUID) three = PETSC_FALSE;
      }
      if (!three) continue;
      s = PetscRealPart(arr[j][i + 1][ip] - 2. * arr[j][i][ip] + arr[j][i - 1][ip]) / 4.;
      sum[1] += s * s;
      sum[2] += 1.;
    }
  }
  PetscCallMPI(MPIU_Allreduce(sum, gsum, 3, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)dm)));
  PetscCallMPI(MPIU_Allreduce(mx, gmx, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)dm)));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Pressure error (mean removed, %.0f cells): L1 %.4e, Linf %.4e\n", (double)nfluid, (double)(gsum[0] / PetscMax(nfluid, 1.)), (double)gmx[0]));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Odd-even pressure amplitude (%.0f cells): %.4e\n", (double)gsum[2], (double)PetscSqrtReal(gsum[1] / PetscMax(gsum[2], 1.))));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Max change over the last step: u %.4e, p %.4e\n", (double)app->du, (double)app->dp));
  PetscCall(DMStagVecRestoreArrayRead(dm, sl, &arr));
  PetscCall(DMRestoreLocalVector(dm, &sl));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(NSGetIBPinResidual(ns, &res));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Pinned-row residual (mass leak): %.4e\n", (double)PetscRealPart(res)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM        dm;
  Mesh      mesh;
  Phys      phys;
  NS        ns;
  IBBody    inner, outer;
  AppCtx    app;
  PhysBC    wall      = {PHYS_BC_VELOCITY, NULL, NULL, NULL, NULL};
  PetscBool from_rest = PETSC_FALSE;
  Vec       sol;
  PetscInt  f;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  app.R1    = 0.3;
  app.R2    = 0.8;
  app.Omega = 1.;
  app.rho   = 1.;
  app.mu    = 0.015;
  app.a     = -app.Omega * app.R1 * app.R1 / (app.R2 * app.R2 - app.R1 * app.R1);
  app.b     = app.Omega * app.R1 * app.R1 * app.R2 * app.R2 / (app.R2 * app.R2 - app.R1 * app.R1);
  app.prev  = NULL;
  app.du    = 0.;
  app.dp    = 0.;
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-from_rest", &from_rest, NULL));

  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 32, 32, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, -1., 1., -1., 1., 0., 0.));

  /* Two level-set bodies; the Mesh takes the minimum of their level sets, so the fluid is the annulus */
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &inner));
  PetscCall(IBBodySetType(inner, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(inner, InnerLevelSet_Private, &app));
  PetscCall(IBBodySetVelocityFunction(inner, InnerVelocity_Private, InnerVelocityDot_Private, &app));
  PetscCall(MeshAddBody(mesh, inner));
  PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &outer));
  PetscCall(IBBodySetType(outer, IBBODYLEVELSET));
  PetscCall(IBBodyLevelSetSetFunction(outer, OuterLevelSet_Private, &app));
  PetscCall(MeshAddBody(mesh, outer));
  PetscCall(MeshSetFromOptions(mesh));
  PetscCall(MeshSetUp(mesh));
  app.mesh = mesh;

  PetscCall(PhysCreate(PETSC_COMM_WORLD, &phys));
  PetscCall(PhysSetType(phys, PHYSLAMINAR));
  PetscCall(PhysSetMesh(phys, mesh));
  PetscCall(PhysSetDensity(phys, app.rho));
  PetscCall(PhysSetViscosity(phys, app.mu));
  for (f = 0; f < 4; ++f) PetscCall(PhysSetBoundaryCondition(phys, f, wall));
  PetscCall(PhysSetFromOptions(phys));
  app.phys = phys;

  /* The monitor records the change of the solution over each step */
  PetscCall(NSCreate(PETSC_COMM_WORLD, &ns));
  PetscCall(NSSetType(ns, NSCNLINEAR));
  PetscCall(NSSetPhys(ns, phys));
  PetscCall(NSSetTimeStepSize(ns, 0.02));
  PetscCall(NSSetMaxTime(ns, 10.));
  PetscCall(NSMonitorSet(ns, StepChange_Private, &app, NULL));
  PetscCall(NSSetFromOptions(ns));
  PetscCall(NSSetUp(ns));

  if (!from_rest) {
    PetscCall(NSGetSolution(ns, &sol));
    PetscCall(FillExact_Private(&app, sol));
  }
  PetscCall(NSSolve(ns));
  PetscCall(Report_Private(ns, &app));

  PetscCall(VecDestroy(&app.prev));
  PetscCall(NSDestroy(&ns));
  PetscCall(PhysDestroy(&phys));
  PetscCall(IBBodyDestroy(&outer));
  PetscCall(IBBodyDestroy(&inner));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: couette
    nsize: 1
    args: -stag_grid_x 32 -stag_grid_y 32 -ns_max_steps 3

  test:
    suffix: couette_picard_abf
    nsize: 1
    args: -stag_grid_x 32 -stag_grid_y 32 -ns_max_steps 3 -ns_ksp_type preonly -ns_snes_max_it 200

TEST*/
