#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>
#include <fluca/private/nsimpl.h>

#include "nstest.h"

static const char help[] = "Test the Rhie-Chow correction -R of NS with an immersed circle and the NSSetUp outflow check for bodies\n"
                           "For p' = x^2 + 3xy, -R p' must equal (-T)(E_v (G_c p')) + G^st p' at every FLUID face, SOLID-face rows\n"
                           "must be empty, and -R must annihilate a constant p'.\n"
                           "Options:\n"
                           "  -reject_outflow : make the right face an outflow face; NSSetUp must reject it\n";

/* X = p' at the cell centres (constant 1 when constant), zero elsewhere */
static PetscErrorCode FillPressure_Private(Phys phys, PetscBool constant, Vec X)
{
  DM                  dm;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscInt            c_p, xs, ys, xm, ym, slot, i, j;
  DMStagStencil       st;
  PetscScalar         v;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(phys, &dm));
  PetscCall(PhysGetField(phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecZeroEntries(X));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &slot));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  st.loc = DMSTAG_ELEMENT;
  st.k   = 0;
  st.c   = c_p;
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal x = PetscRealPart(arrc[0][i][slot]), y = PetscRealPart(arrc[1][j][slot]);

      st.i = i;
      st.j = j;
      v    = constant ? 1. : x * x + 3. * x * y;
      PetscCall(DMStagVecSetValuesStencil(dm, X, 1, &st, &v, INSERT_VALUES));
    }
  }
  PetscCall(DMStagRestoreProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  PetscCall(VecAssemblyBegin(X));
  PetscCall(VecAssemblyEnd(X));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* ref = (-T)(E_v (G_c P)) + G^st P from independent applies; G^st is the face-normal pressure derivative with
   homogeneous Neumann conditions on every face */
static PetscErrorCode ApplyNegR_Private(NS ns, Vec P, Vec ref)
{
  FlucaFDBoundaryCondition pbcs[PHYS_MAX_FACES] = {{0}};
  FlucaFD                  Gst;
  Vec                      Gp, EGp;
  PetscInt                 dim, c_p, c_U, d, f;
  DM                       dm;
  Mesh                     mesh;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  for (f = 0; f < 2 * dim; ++f) pbcs[f].type = FLUCAFD_BC_NEUMANN;
  PetscCall(VecDuplicate(P, &Gp));
  PetscCall(VecDuplicate(P, &EGp));
  PetscCall(VecZeroEntries(Gp));
  for (d = 0; d < dim; ++d) PetscCall(FlucaFDApply(ns->fd_grad_p[d], 0., dm, dm, P, Gp));
  PetscCall(MatMult(ns->Ev, Gp, EGp));
  PetscCall(VecZeroEntries(ref));
  for (d = 0; d < dim; ++d) {
    PetscCall(FlucaFDApply(ns->fd_negT[d], 0., dm, dm, EGp, ref));
    PetscCall(FlucaFDDerivativeCreate(mesh, (FlucaFDDirection)d, 1, 2, DMSTAG_ELEMENT, c_p, face_loc[d], c_U, &Gst));
    PetscCall(FlucaFDSetBoundaryConditions(Gst, c_p, pbcs));
    PetscCall(FlucaFDSetUp(Gst));
    PetscCall(FlucaFDApply(Gst, 0., dm, dm, P, ref));
    PetscCall(FlucaFDDestroy(&Gst));
  }
  PetscCall(VecDestroy(&EGp));
  PetscCall(VecDestroy(&Gp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Over the owned faces: max |diff| at FLUID faces and their count; the count of SOLID faces, each checked to have an
   empty row in negR */
static PetscErrorCode CheckFaces_Private(NS ns, Vec diff, PetscReal *maxdiff, PetscInt *nfluid, PetscInt *nsolid)
{
  DM                     dm;
  Mesh                   mesh;
  Vec                    ldiff;
  PetscScalar         ***arr;
  ISLocalToGlobalMapping ltog;
  PetscInt               dim, c_U, xs, ys, xm, ym, ex, ey, d, i, j, slot, idx, ncols, cnt[2];
  DMStagStencil          st;
  MeshIBPointType        type;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, &ex, &ey, NULL));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(DMGetLocalVector(dm, &ldiff));
  PetscCall(DMGlobalToLocal(dm, diff, INSERT_VALUES, ldiff));
  PetscCall(DMStagVecGetArrayRead(dm, ldiff, &arr));
  *maxdiff = 0.;
  cnt[0] = cnt[1] = 0;
  for (d = 0; d < dim; ++d) {
    PetscCall(DMStagGetLocationSlot(dm, face_loc[d], c_U, &slot));
    for (j = ys; j < ys + ym + (d == 1 ? ey : 0); ++j) {
      for (i = xs; i < xs + xm + (d == 0 ? ex : 0); ++i) {
        PetscCall(MeshGetIBPointType(mesh, face_loc[d], i, j, 0, &type));
        if (type == MESH_IB_FLUID) {
          *maxdiff = PetscMax(*maxdiff, PetscAbsScalar(arr[j][i][slot]));
          ++cnt[0];
        } else if (type == MESH_IB_SOLID) {
          st.loc = face_loc[d];
          st.i   = i;
          st.j   = j;
          st.k   = 0;
          st.c   = c_U;
          PetscCall(DMStagStencilToIndexLocal(dm, dim, 1, &st, &idx));
          PetscCall(ISLocalToGlobalMappingApply(ltog, 1, &idx, &idx));
          PetscCall(MatGetRow(ns->negR, idx, &ncols, NULL, NULL));
          PetscCheck(ncols == 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "SOLID face (%" PetscInt_FMT ", %" PetscInt_FMT ") normal to %" PetscInt_FMT " has %" PetscInt_FMT " stored entries in negR", i, j, d, ncols);
          PetscCall(MatRestoreRow(ns->negR, idx, &ncols, NULL, NULL));
          ++cnt[1];
        }
      }
    }
  }
  PetscCall(DMStagVecRestoreArrayRead(dm, ldiff, &arr));
  PetscCall(DMRestoreLocalVector(dm, &ldiff));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, maxdiff, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, cnt, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  *nfluid = cnt[0];
  *nsolid = cnt[1];
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM             dm;
  Mesh           mesh;
  Phys           phys;
  NS             ns;
  Vec            P, R, ref, X, Y, Y0, Ev_x;
  PetscRandom    rnd;
  DM             sdm;
  IS             is_vel;
  Vec            ys, es;
  PetscInt       dim, d;
  PhysBC         outflow        = {PHYS_BC_OUTFLOW, NULL, NULL, NULL, NULL};
  PetscBool      reject_outflow = PETSC_FALSE;
  PetscInt       nfluid, nsolid;
  PetscReal      maxdiff, nrm;
  PetscErrorCode ierr;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-reject_outflow", &reject_outflow, NULL));
  PetscCall(NSTestCreatePhys(2, 16, PETSC_TRUE, PETSC_FALSE, 1., PETSC_FALSE, &dm, &mesh, &phys));
  if (reject_outflow) PetscCall(PhysSetBoundaryCondition(phys, 1, outflow));
  PetscCall(NSCreate(PETSC_COMM_WORLD, &ns));
  PetscCall(NSSetPhys(ns, phys));
  PetscCall(NSSetTimeStepSize(ns, 0.1));
  PetscCall(NSSetFromOptions(ns));

  /* Bodies with an outflow face: NSSetUp must fail */
  if (reject_outflow) {
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
    ierr = NSSetUp(ns);
    PetscCall(PetscPopErrorHandler());
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "rejected: %d\n", ierr == PETSC_ERR_SUP));
  } else {
    PetscCall(NSSetUp(ns));
    PetscCall(VecDuplicate(ns->sol, &P));
    PetscCall(VecDuplicate(ns->sol, &R));
    PetscCall(VecDuplicate(ns->sol, &ref));

    /* -R p' against the independent applies */
    PetscCall(FillPressure_Private(phys, PETSC_FALSE, P));
    PetscCall(MatMult(ns->negR, P, R));
    PetscCall(ApplyNegR_Private(ns, P, ref));
    PetscCall(VecAXPY(R, -1., ref));
    PetscCall(CheckFaces_Private(ns, R, &maxdiff, &nfluid, &nsolid));
    PetscCheck(maxdiff <= 1e-12, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "negR p' differs from (-T)(Ev (G p')) + Gst p' at a FLUID face by %g", (double)maxdiff);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "fluid faces checked: %" PetscInt_FMT "\n", nfluid));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "solid faces: %" PetscInt_FMT "\n", nsolid));

    /* Ev x against the velocity extension operators it is assembled from: fd_ext_v x minus fd_ext_v 0 (the wall data) */
    PetscCall(PhysGetSolutionDM(phys, &sdm));
    PetscCall(DMGetDimension(sdm, &dim));
    PetscCall(VecDuplicate(ns->sol, &X));
    PetscCall(VecDuplicate(ns->sol, &Y));
    PetscCall(VecDuplicate(ns->sol, &Y0));
    PetscCall(VecDuplicate(ns->sol, &Ev_x));
    PetscCall(PetscRandomCreate(PETSC_COMM_WORLD, &rnd));
    PetscCall(VecSetRandom(X, rnd));
    PetscCall(VecZeroEntries(Y));
    PetscCall(VecZeroEntries(Y0));
    for (d = 0; d < dim; ++d) {
      PetscCall(FlucaFDApply(ns->fd_ext_v[d], 0., sdm, sdm, X, Y));
      PetscCall(FlucaFDApply(ns->fd_ext_v[d], 0., sdm, sdm, ns->zero, Y0));
    }
    PetscCall(VecAXPY(Y, -1., Y0));
    PetscCall(MatMult(ns->Ev, X, Ev_x));
    PetscCall(NSGetField(ns, PHYS_FIELD_VELOCITY, &is_vel));
    PetscCall(VecGetSubVector(Y, is_vel, &ys));
    PetscCall(VecGetSubVector(Ev_x, is_vel, &es));
    PetscCall(VecAXPY(ys, -1., es));
    PetscCall(VecNorm(ys, NORM_INFINITY, &nrm));
    PetscCall(VecRestoreSubVector(Ev_x, is_vel, &es));
    PetscCall(VecRestoreSubVector(Y, is_vel, &ys));
    PetscCheck(nrm <= 1e-12, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Ev x differs from the velocity extension operators by %g", (double)nrm);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Ev ok\n"));
    PetscCall(PetscRandomDestroy(&rnd));
    PetscCall(VecDestroy(&Ev_x));
    PetscCall(VecDestroy(&Y0));
    PetscCall(VecDestroy(&Y));
    PetscCall(VecDestroy(&X));

    /* A constant p' has no gradient */
    PetscCall(FillPressure_Private(phys, PETSC_TRUE, P));
    PetscCall(MatMult(ns->negR, P, R));
    PetscCall(VecNorm(R, NORM_INFINITY, &nrm));
    PetscCheck(nrm <= 1e-12, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "negR of a constant p' has max norm %g", (double)nrm);
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "negR ok\n"));

    PetscCall(VecDestroy(&ref));
    PetscCall(VecDestroy(&R));
    PetscCall(VecDestroy(&P));
  }

  PetscCall(NSDestroy(&ns));
  PetscCall(PhysDestroy(&phys));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: negR_2d
    nsize: 1
    args: -stag_grid_x 16 -stag_grid_y 16

  test:
    suffix: reject_outflow
    nsize: 1
    args: -reject_outflow

TEST*/
