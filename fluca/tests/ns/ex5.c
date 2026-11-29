#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>
#include <fluca/private/nsimpl.h>

static const char help[] = "Test the right-hand side of the NS outflow-face rows on an analytic state\n"
                           "The state at t^n is u = -(1 - 2y) x, v = y (1 - y), p = x on [0, 1]^2 with the right face an outflow face;\n"
                           "the walls move with v = t, so the time level of the boundary parts shows in the corner rows.\n";

static PetscErrorCode WallVelocity_Private(PetscInt dim, PetscReal t, const PetscReal x[], PetscInt comp, PetscScalar *val, void *ctx)
{
  PetscFunctionBeginUser;
  *val = comp == 1 ? t : 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* sol0 = the state at t^n: cell velocity and pressure (face velocities are not read by the outflow rows) */
static PetscErrorCode FillState_Private(Phys phys, Vec X)
{
  DM                  dm;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscInt            c_vel, c_p, xs, ys, xm, ym, slot_elem, i, j;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(phys, &dm));
  PetscCall(PhysGetField(phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecZeroEntries(X));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &slot_elem));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal     x = PetscRealPart(arrc[0][i][slot_elem]), y = PetscRealPart(arrc[1][j][slot_elem]);
      PetscScalar   v[3];
      DMStagStencil st[3];
      PetscInt      k;

      v[0] = -(1. - 2. * y) * x;
      v[1] = y * (1. - y);
      v[2] = x;
      for (k = 0; k < 3; ++k) {
        st[k].loc = DMSTAG_ELEMENT;
        st[k].i   = i;
        st[k].j   = j;
        st[k].k   = 0;
        st[k].c   = k < 2 ? c_vel + k : c_p;
      }
      PetscCall(DMStagVecSetValuesStencil(dm, X, 3, st, v, INSERT_VALUES));
    }
  }
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(VecAssemblyBegin(X));
  PetscCall(VecAssemblyEnd(X));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM             dm, sdm;
  Mesh           mesh;
  Phys           phys;
  NS             ns;
  SNES           snes;
  Mat            J;
  Vec            f, fl;
  PetscScalar ***arr;
  PhysBC         wall    = {PHYS_BC_VELOCITY, WallVelocity_Private, NULL, NULL, NULL};
  PhysBC         inflow  = {PHYS_BC_VELOCITY, NULL, NULL, NULL, NULL};
  PhysBC         outflow = {PHYS_BC_OUTFLOW, NULL, NULL, NULL, NULL};
  PetscInt       c_U, ileft, j;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 4, 4, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 0.));
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(MeshSetUp(mesh));

  PetscCall(PhysCreate(PETSC_COMM_WORLD, &phys));
  PetscCall(PhysSetType(phys, PHYSLAMINAR));
  PetscCall(PhysSetMesh(phys, mesh));
  PetscCall(PhysSetDensity(phys, 1.));
  PetscCall(PhysSetViscosity(phys, 0.1));
  PetscCall(PhysSetBoundaryCondition(phys, 0, inflow));
  PetscCall(PhysSetBoundaryCondition(phys, 1, outflow));
  PetscCall(PhysSetBoundaryCondition(phys, 2, wall));
  PetscCall(PhysSetBoundaryCondition(phys, 3, wall));
  PetscCall(NSCreate(PETSC_COMM_WORLD, &ns));
  PetscCall(NSSetPhys(ns, phys));
  PetscCall(NSSetTimeStepSize(ns, 0.1));
  PetscCall(NSSetFromOptions(ns));
  PetscCall(NSSetUp(ns));

  /* The Jacobian sets the time scales of the operators; the step would also, but needs a solve */
  PetscCall(FillState_Private(phys, ns->sol0));
  PetscCall(NSGetSNES(ns, &snes));
  PetscCall(SNESGetJacobian(snes, &J, NULL, NULL, NULL));
  PetscCall(NSFormJacobian(ns, ns->sol0, J));
  PetscCall(VecDuplicate(ns->sol0, &f));
  PetscCall(NSFormFunction(ns, ns->sol0, f));

  /* Outflow-face rows: (dt/rho) a_b [E q - (B/2) u^n] - (boundary part of (dt/rho) G^st at t + dt) */
  PetscCall(PhysGetSolutionDM(phys, &sdm));
  PetscCall(PhysGetField(phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(DMStagGetLocationSlot(sdm, DMSTAG_LEFT, c_U, &ileft));
  PetscCall(DMGetLocalVector(sdm, &fl));
  PetscCall(DMGlobalToLocal(sdm, f, INSERT_VALUES, fl));
  PetscCall(DMStagVecGetArrayRead(sdm, fl, &arr));
  for (j = 0; j < 4; ++j) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "f at outflow face (4, %" PetscInt_FMT "): %.6f\n", j, (double)PetscRealPart(arr[j][4][ileft])));
  PetscCall(DMStagVecRestoreArrayRead(sdm, fl, &arr));
  PetscCall(DMRestoreLocalVector(sdm, &fl));

  PetscCall(VecDestroy(&f));
  PetscCall(NSDestroy(&ns));
  PetscCall(PhysDestroy(&phys));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: outflow_rhs
    nsize: 1

TEST*/
