#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>
#include <fluca/private/nsimpl.h>

#include "nstest.h"

static const char help[] = "Test the nonzero pattern of the NS Jacobian\n"
                           "Options:\n"
                           "  -dim <2|3> : dimension\n"
                           "  -outflow   : make the right face an outflow face, print its rows and assemble the Jacobian into the pattern\n"
                           "  -ib        : add an immersed circle (sphere), print the IB rows and assemble the Jacobian into the pattern\n"
                           "               at two time step sizes; the ghost rows must not change\n";

/* Valid only at nsize 1: MatGetRow() reads the row on the owning rank */
static PetscErrorCode RowLength_Private(DM dm, Mat A, DMStagStencil row, PetscInt *n)
{
  ISLocalToGlobalMapping ltog;
  PetscInt               dim, ir, gr, nc;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagStencilToIndexLocal(dm, dim, 1, &row, &ir));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(ISLocalToGlobalMappingApply(ltog, 1, &ir, &gr));
  PetscCall(MatGetRow(A, gr, &nc, NULL, NULL));
  *n = nc;
  PetscCall(MatRestoreRow(A, gr, &nc, NULL, NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Number of stored values in row gr that are nonzero; valid only at nsize 1 */
static PetscErrorCode CountNonzeros_Private(Mat A, PetscInt gr, PetscInt *n)
{
  const PetscScalar *vals;
  PetscInt           nc, c;

  PetscFunctionBeginUser;
  PetscCall(MatGetRow(A, gr, &nc, NULL, &vals));
  *n = 0;
  for (c = 0; c < nc; ++c)
    if (vals[c] != 0.) ++*n;
  PetscCall(MatRestoreRow(A, gr, &nc, NULL, &vals));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The IB rows of J: point-type counts, the lengths of the first GHOST and SOLID rows, the pinned row after
   NSFormJacobian, and the GHOST u_x row unchanged by a new dt. Valid only at nsize 1. */
static PetscErrorCode CheckIBRows_Private(NS ns, Mat J)
{
  const MeshIBPointType types[3]   = {MESH_IB_FLUID, MESH_IB_GHOST, MESH_IB_SOLID};
  const char           *tlabels[3] = {"FLUID", "GHOST", "SOLID"};
  const char           *labels[4]  = {"u_x first GHOST", "u_x first SOLID", "U_x first SOLID face", "p first GHOST not pinned"};
  const PetscInt       *cols;
  const PetscScalar    *vals;
  PetscInt             *cols0;
  PetscScalar          *vals0;
  PetscInt              dim, c_vel, c_U, c_p, xs, ys, zs, xm, ym, zm, i, j, k, t, r, cnt[3] = {0, 0, 0}, rows[4], nc, nc0, npin;
  MeshIBPointType       type;
  DMStagStencil         st;
  PetscReal             dt;
  Vec                   x;
  DM                    dm;
  Mesh                  mesh;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, &zs, &xm, &ym, &zm, NULL, NULL, NULL));
  if (dim < 3) {
    zs = 0;
    zm = 1;
  }
  for (k = zs; k < zs + zm; ++k)
    for (j = ys; j < ys + ym; ++j)
      for (i = xs; i < xs + xm; ++i) {
        PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, i, j, k, &type));
        for (t = 0; t < 3; ++t)
          if (type == types[t]) ++cnt[t];
      }
  for (t = 0; t < 3; ++t) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s cells: %" PetscInt_FMT "\n", tlabels[t], cnt[t]));

  PetscCall(NSTestFirstIBRow(mesh, dm, DMSTAG_ELEMENT, c_vel, MESH_IB_GHOST, -1, PETSC_FALSE, &rows[0], &st));
  PetscCall(NSTestFirstIBRow(mesh, dm, DMSTAG_ELEMENT, c_vel, MESH_IB_SOLID, -1, PETSC_FALSE, &rows[1], &st));
  PetscCall(NSTestFirstIBRow(mesh, dm, DMSTAG_LEFT, c_U, MESH_IB_SOLID, -1, PETSC_FALSE, &rows[2], &st));
  PetscCall(NSTestFirstIBRow(mesh, dm, DMSTAG_ELEMENT, c_p, MESH_IB_GHOST, ns->pin_row, PETSC_FALSE, &rows[3], &st));
  for (r = 0; r < 4; ++r) {
    PetscCheck(rows[r] >= 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "No %s row", labels[r]);
    PetscCall(MatGetRow(J, rows[r], &nc, NULL, NULL));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %" PetscInt_FMT "\n", labels[r], nc));
    PetscCall(MatRestoreRow(J, rows[r], &nc, NULL, NULL));
  }

  PetscCall(PhysCreateSolutionVector(ns->phys, &x));
  PetscCall(VecZeroEntries(x));
  PetscCall(NSFormJacobian(ns, x, J));
  PetscCall(CountNonzeros_Private(J, ns->pin_row, &npin));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pinned row nonzeros: %" PetscInt_FMT "\n", npin));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "formjacobian: ok\n"));

  /* A second dt rebuilds the constant blocks; the ghost u_x row carries no dt, rho or mu */
  PetscCall(MatGetRow(J, rows[0], &nc, &cols, &vals));
  PetscCall(PetscMalloc2(nc, &cols0, nc, &vals0));
  PetscCall(PetscArraycpy(cols0, cols, nc));
  PetscCall(PetscArraycpy(vals0, vals, nc));
  nc0 = nc;
  PetscCall(MatRestoreRow(J, rows[0], &nc, &cols, &vals));
  PetscCall(NSGetTimeStepSize(ns, &dt));
  PetscCall(NSSetTimeStepSize(ns, 2 * dt));
  PetscCall(NSFormJacobian(ns, x, J));
  PetscCall(MatGetRow(J, rows[0], &nc, &cols, &vals));
  PetscCheck(nc == nc0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "GHOST u_x row length changed from %" PetscInt_FMT " to %" PetscInt_FMT " with dt", nc0, nc);
  for (r = 0; r < nc; ++r) PetscCheck(cols[r] == cols0[r] && vals[r] == vals0[r], PETSC_COMM_SELF, PETSC_ERR_PLIB, "GHOST u_x row entry %" PetscInt_FMT " changed with dt", r);
  PetscCall(MatRestoreRow(J, rows[0], &nc, &cols, &vals));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost row unchanged by dt: ok\n"));
  PetscCall(PetscFree2(cols0, vals0));
  PetscCall(VecDestroy(&x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM            dm, sdm;
  Mesh          mesh;
  Phys          phys;
  NS            ns;
  SNES          snes;
  Mat           J;
  MatInfo       info;
  PhysBC        bc      = {PHYS_BC_VELOCITY, NULL, NULL, NULL, NULL};
  PhysBC        obc     = {PHYS_BC_OUTFLOW, NULL, NULL, NULL, NULL};
  PetscBool     outflow = PETSC_FALSE, ib = PETSC_FALSE;
  Vec           x;
  PetscInt      dim = 2, d, r, n, c_vel, c_U, c_p, mid;
  DMStagStencil rows[6];
  const char   *labels[6] = {"u_x corner", "u_x wall", "u_x interior", "U_x boundary face", "U_x interior face", "p interior"};

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-dim", &dim, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-outflow", &outflow, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-ib", &ib, NULL));
  if (ib) PetscCall(NSTestCreatePhys(dim, dim == 2 ? 16 : 12, PETSC_TRUE, PETSC_FALSE, 1., PETSC_FALSE, &dm, &mesh, &phys));
  else {
    /* The grid DM carries one element dof; Phys lays out the solution fields on its own compatible DM */
    if (dim == 2) PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 6, 6, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, &dm));
    else PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, 6, 6, 6, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, NULL, &dm));
    PetscCall(DMSetFromOptions(dm));
    PetscCall(DMSetUp(dm));
    PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 1., 0., 1.));
    PetscCall(MeshCartesianCreate(dm, &mesh));
    PetscCall(MeshSetUp(mesh));

    PetscCall(PhysCreate(PETSC_COMM_WORLD, &phys));
    PetscCall(PhysSetType(phys, PHYSLAMINAR));
    PetscCall(PhysSetMesh(phys, mesh));
    for (d = 0; d < 2 * dim; ++d) PetscCall(PhysSetBoundaryCondition(phys, d, outflow && d == 1 ? obc : bc));
  }
  PetscCall(NSCreate(PETSC_COMM_WORLD, &ns));
  PetscCall(NSSetPhys(ns, phys));
  if (ib) PetscCall(NSSetTimeStepSize(ns, 0.1));
  PetscCall(NSSetFromOptions(ns));
  PetscCall(NSSetUp(ns));
  PetscCall(NSGetSNES(ns, &snes));
  PetscCall(SNESGetJacobian(snes, &J, NULL, NULL, NULL));
  if (ib) PetscCall(CheckIBRows_Private(ns, J));
  else {
    PetscCall(PhysGetSolutionDM(phys, &sdm));
    PetscCall(PhysGetField(phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
    PetscCall(PhysGetField(phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
    PetscCall(PhysGetField(phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
    mid = 3;
    for (r = 0; r < 6; ++r) {
      rows[r].i = mid;
      rows[r].j = mid;
      rows[r].k = dim == 3 ? mid : 0;
    }
    rows[0].loc = DMSTAG_ELEMENT, rows[0].c = c_vel, rows[0].i = 0, rows[0].j = 0, rows[0].k = 0;
    rows[1].loc = DMSTAG_ELEMENT, rows[1].c = c_vel, rows[1].i = 0;
    rows[2].loc = DMSTAG_ELEMENT, rows[2].c = c_vel;
    rows[3].loc = DMSTAG_LEFT, rows[3].c = c_U, rows[3].i = 0;
    rows[4].loc = DMSTAG_LEFT, rows[4].c = c_U;
    rows[5].loc = DMSTAG_ELEMENT, rows[5].c = c_p;
    for (r = 0; r < 6; ++r) {
      PetscCall(RowLength_Private(sdm, J, rows[r], &n));
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %" PetscInt_FMT "\n", labels[r], n));
    }
    PetscCall(MatGetInfo(J, MAT_GLOBAL_SUM, &info));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "total: %.0f\n", info.nz_used));
    if (outflow) {
      DMStagStencil orows[2];
      const char   *olabels[2] = {"U_x outflow face", "u_x outflow cell"};

      orows[0].loc = DMSTAG_LEFT, orows[0].c = c_U, orows[0].i = 6, orows[0].j = mid, orows[0].k = dim == 3 ? mid : 0;
      orows[1].loc = DMSTAG_ELEMENT, orows[1].c = c_vel, orows[1].i = 5, orows[1].j = mid, orows[1].k = dim == 3 ? mid : 0;
      for (r = 0; r < 2; ++r) {
        PetscCall(RowLength_Private(sdm, J, orows[r], &n));
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %" PetscInt_FMT "\n", olabels[r], n));
      }
      PetscCall(PhysCreateSolutionVector(phys, &x));
      PetscCall(VecZeroEntries(x));
      PetscCall(NSFormJacobian(ns, x, J));
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "formjacobian: ok\n"));
      PetscCall(VecDestroy(&x));
    }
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
    suffix: 2d
    nsize: 1
    args: -dim 2

  test:
    suffix: 3d
    nsize: 1
    args: -dim 3

  test:
    suffix: outflow_2d
    nsize: 1
    args: -dim 2 -outflow

  test:
    suffix: outflow_3d
    nsize: 1
    args: -dim 3 -outflow

  test:
    suffix: ib_2d
    nsize: 1
    args: -dim 2 -ib

  test:
    suffix: ib_3d
    nsize: 1
    args: -dim 3 -ib

TEST*/
