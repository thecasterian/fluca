#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>

static const char help[] = "2D channel flow with a do-nothing outflow\n"
                           "Channel [0, L] x [0, H] with L = 2.2 and H = 0.41 (the Schaefer-Turek channel without the cylinder):\n"
                           "  left:  inflow u = r(t) 4 U y (H - y) / H^2, v = 0, with U = 0.3 and the ramp r(t) = 1 - exp(-(t/tau)^2)\n"
                           "  down, up: no-slip walls\n"
                           "  right: do-nothing outflow mu du/dn - p n = 0\n"
                           "The steady state is Poiseuille flow, u = 4 U y (H - y) / H^2, p = 8 mu U (L - x) / H^2, which the outflow\n"
                           "satisfies exactly. The max-norm errors against it and probe values are printed for the reader.\n"
                           "Options:\n"
                           "  -stag_grid_x <int>, -stag_grid_y <int> : grid cells per direction (default: 88 x 16)\n"
                           "  -ramp_time <real>                      : ramp time tau of the inflow; 0 for no ramp (default: 0.2)\n"
                           "  -init_exact                            : start from the steady solution instead of rest (default: false)\n"
                           "  -mu_switch_time <real>                 : time from which the viscosity is -mu_switch_value (default: never)\n"
                           "  -mu_switch_value <real>                : viscosity after the switch (default: 2e-3)\n";

typedef struct {
  PetscReal L, H, U, tau;
  PetscReal mu_switch_time, mu_switch_value;
  Phys      phys;
} AppCtx;

static PetscErrorCode Inflow_Private(PetscInt dim, PetscReal t, const PetscReal x[], PetscInt comp, PetscScalar *val, void *ctx)
{
  AppCtx   *app = (AppCtx *)ctx;
  PetscReal s   = app->tau > 0. ? t / app->tau : PETSC_INFINITY;

  PetscFunctionBeginUser;
  *val = comp == 0 ? (1. - PetscExpReal(-s * s)) * 4. * app->U * x[1] * (app->H - x[1]) / (app->H * app->H) : 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode InflowDot_Private(PetscInt dim, PetscReal t, const PetscReal x[], PetscInt comp, PetscScalar *val, void *ctx)
{
  AppCtx   *app = (AppCtx *)ctx;
  PetscReal s   = t / app->tau;

  PetscFunctionBeginUser;
  if (app->tau <= 0.) {
    *val = 0.;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  *val = comp == 0 ? 2. * s / app->tau * PetscExpReal(-s * s) * 4. * app->U * x[1] * (app->H - x[1]) / (app->H * app->H) : 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Switches the viscosity once the time reaches mu_switch_time; the next step uses it */
static PetscErrorCode SwitchViscosity_Private(NS ns, void *ctx)
{
  AppCtx   *app = (AppCtx *)ctx;
  PetscReal t;

  PetscFunctionBeginUser;
  PetscCall(NSGetTime(ns, &t));
  if (t >= app->mu_switch_time) PetscCall(PhysSetViscosity(app->phys, app->mu_switch_value));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The steady Poiseuille solution: cell velocity, face-normal velocity and cell pressure */
static PetscErrorCode FillSteady_Private(AppCtx *app, Vec X)
{
  DM                  dm;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscReal           mu;
  PetscInt            c_vel, c_U, c_p, xs, ys, xm, ym, nx, slot_elem, i, j;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(app->phys, &dm));
  PetscCall(PhysGetViscosity(app->phys, &mu));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecZeroEntries(X));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, &nx, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &slot_elem));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm + nx; ++i) {
      PetscReal     y = PetscRealPart(arrc[1][j][slot_elem]);
      PetscScalar   u = 4. * app->U * y * (app->H - y) / (app->H * app->H), p;
      DMStagStencil st;

      st.i   = i;
      st.j   = j;
      st.k   = 0;
      st.loc = DMSTAG_LEFT;
      st.c   = c_U;
      PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &u, INSERT_VALUES));
      if (i == xs + xm) continue;
      st.loc = DMSTAG_ELEMENT;
      st.c   = c_vel;
      PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &u, INSERT_VALUES));
      st.c = c_p;
      p    = 8. * mu * app->U * (app->L - PetscRealPart(arrc[0][i][slot_elem])) / (app->H * app->H);
      PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &p, INSERT_VALUES));
    }
  }
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(VecAssemblyBegin(X));
  PetscCall(VecAssemblyEnd(X));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Max-norm errors of u, v and p against the steady Poiseuille solution at the cell centers, and probe values */
static PetscErrorCode Report_Private(NS ns, AppCtx *app)
{
  DM                  dm;
  Vec                 sol, sl;
  PetscScalar      ***arr;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscReal           mu, t, eu = 0., ev = 0., ep = 0., gl[3], lo[3];
  PetscInt            c_vel, c_p, xs, ys, xm, ym, Nx, Ny, slot_elem, iu, iv, ip, i, j;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(app->phys, &dm));
  PetscCall(PhysGetViscosity(app->phys, &mu));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(app->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel, &iu));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_vel + 1, &iv));
  PetscCall(DMStagGetLocationSlot(dm, DMSTAG_ELEMENT, c_p, &ip));
  PetscCall(DMStagGetGlobalSizes(dm, &Nx, &Ny, NULL));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &slot_elem));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(NSGetSolution(ns, &sol));
  PetscCall(DMGetLocalVector(dm, &sl));
  PetscCall(DMGlobalToLocal(dm, sol, INSERT_VALUES, sl));
  PetscCall(DMStagVecGetArrayRead(dm, sl, &arr));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal x = PetscRealPart(arrc[0][i][slot_elem]), y = PetscRealPart(arrc[1][j][slot_elem]);

      eu = PetscMax(eu, PetscAbsReal(PetscRealPart(arr[j][i][iu]) - 4. * app->U * y * (app->H - y) / (app->H * app->H)));
      ev = PetscMax(ev, PetscAbsReal(PetscRealPart(arr[j][i][iv])));
      ep = PetscMax(ep, PetscAbsReal(PetscRealPart(arr[j][i][ip]) - 8. * mu * app->U * (app->L - x) / (app->H * app->H)));
    }
  }
  lo[0] = eu;
  lo[1] = ev;
  lo[2] = ep;
  PetscCallMPI(MPIU_Allreduce(lo, gl, 3, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)dm)));
  PetscCall(NSGetTime(ns, &t));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Time %g: max error u %.4e, v %.4e, p %.4e (p scale %.4e)\n", (double)t, (double)gl[0], (double)gl[1], (double)gl[2], (double)(8. * mu * app->U * app->L / (app->H * app->H))));
  /* Probes at the outlet cell and the channel center, on the centerline; valid when one rank owns them */
  if (xs <= Nx - 1 && Nx - 1 < xs + xm && ys <= Ny / 2 && Ny / 2 < ys + ym && xs <= Nx / 2 && Nx / 2 < xs + xm) {
    PetscCall(PetscPrintf(PETSC_COMM_SELF, "Probe outlet cell: u %.10e, p %.10e\n", (double)PetscRealPart(arr[Ny / 2][Nx - 1][iu]), (double)PetscRealPart(arr[Ny / 2][Nx - 1][ip])));
    PetscCall(PetscPrintf(PETSC_COMM_SELF, "Probe center cell: u %.10e, p %.10e\n", (double)PetscRealPart(arr[Ny / 2][Nx / 2][iu]), (double)PetscRealPart(arr[Ny / 2][Nx / 2][ip])));
  }
  PetscCall(DMStagVecRestoreArrayRead(dm, sl, &arr));
  PetscCall(DMRestoreLocalVector(dm, &sl));
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM        dm;
  Mesh      mesh;
  Phys      phys;
  NS        ns;
  AppCtx    app;
  PhysBC    wall = {PHYS_BC_VELOCITY, NULL, NULL, NULL, NULL}, outflow = {PHYS_BC_OUTFLOW, NULL, NULL, NULL, NULL}, inflow;
  PetscBool mu_switch, init_exact                                      = PETSC_FALSE;
  Vec       sol;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  app.L               = 2.2;
  app.H               = 0.41;
  app.U               = 0.3;
  app.tau             = 0.2;
  app.mu_switch_value = 2e-3;
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-ramp_time", &app.tau, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-mu_switch_time", &app.mu_switch_time, &mu_switch));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-mu_switch_value", &app.mu_switch_value, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-init_exact", &init_exact, NULL));

  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 88, 16, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., app.L, 0., app.H, 0., 0.));

  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(MeshSetFromOptions(mesh));
  PetscCall(MeshSetUp(mesh));

  PetscCall(PhysCreate(PETSC_COMM_WORLD, &phys));
  PetscCall(PhysSetType(phys, PHYSLAMINAR));
  PetscCall(PhysSetMesh(phys, mesh));
  PetscCall(PhysSetDensity(phys, 1.));
  PetscCall(PhysSetViscosity(phys, 1e-3));
  inflow.type       = PHYS_BC_VELOCITY;
  inflow.fn         = Inflow_Private;
  inflow.ctx        = &app;
  inflow.fn_dot     = InflowDot_Private;
  inflow.fn_dot_ctx = &app;
  PetscCall(PhysSetBoundaryCondition(phys, 0, inflow));
  PetscCall(PhysSetBoundaryCondition(phys, 1, outflow));
  PetscCall(PhysSetBoundaryCondition(phys, 2, wall));
  PetscCall(PhysSetBoundaryCondition(phys, 3, wall));
  PetscCall(PhysSetFromOptions(phys));
  app.phys = phys;

  PetscCall(NSCreate(PETSC_COMM_WORLD, &ns));
  PetscCall(NSSetType(ns, NSCNLINEAR));
  PetscCall(NSSetPhys(ns, phys));
  PetscCall(NSSetTimeStepSize(ns, 0.01));
  PetscCall(NSSetMaxTime(ns, 2.));
  if (mu_switch) PetscCall(NSMonitorSet(ns, SwitchViscosity_Private, &app, NULL));
  PetscCall(NSSetFromOptions(ns));
  PetscCall(NSSetUp(ns));

  if (init_exact) {
    PetscCall(NSGetSolution(ns, &sol));
    PetscCall(FillSteady_Private(&app, sol));
  }
  PetscCall(NSSolve(ns));
  PetscCall(Report_Private(ns, &app));

  PetscCall(NSDestroy(&ns));
  PetscCall(PhysDestroy(&phys));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: channel
    nsize: 1
    args: -stag_grid_x 22 -stag_grid_y 8 -ns_time_step_size 0.01 -ns_max_steps 10

TEST*/
