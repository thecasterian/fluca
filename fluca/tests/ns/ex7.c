#include <flucans.h>
#include <flucaphys.h>
#include <flucasys.h>
#include <petscdmstag.h>
#include <fluca/private/nsimpl.h>

#include "nstest.h"

static const char help[] = "Test the NS right-hand side with an immersed circle and the extension of the state over the body\n"
                           "The state at t^n is u = (y, -x), p = x + y and the body force f = (1, 2). GHOST velocity rows must hold\n"
                           "w_b g(t + dt), GHOST pressure rows other than the pin -(I - G_N) q, the pinned and SOLID rows zero, and FLUID\n"
                           "velocity rows far from the body the values of the same run without the body. The extension must set GHOST\n"
                           "cell entries to the extension of the state, zero SOLID cell entries and leave the rest unchanged.\n"
                           "Options:\n"
                           "  -omega_t : the body angular velocity is t instead of 1\n";

#define TOL 1e-12

static PetscErrorCode BodyForce_Private(PetscInt dim, PetscReal t, const PetscReal x[], PetscScalar f[], void *ctx)
{
  PetscInt d;

  PetscFunctionBeginUser;
  for (d = 0; d < dim; ++d) f[d] = d + 1.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* X = the state at t^n at every owned cell, zero face velocities */
static PetscErrorCode FillState_Private(Phys phys, Vec X)
{
  DM                  dm;
  const PetscScalar **arrc[3] = {NULL, NULL, NULL};
  PetscInt            c_vel, c_p, xs, ys, xm, ym, slot, i, j, k;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(phys, &dm));
  PetscCall(PhysGetField(phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecZeroEntries(X));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(DMStagGetProductCoordinateLocationSlot(dm, DMSTAG_ELEMENT, &slot));
  PetscCall(DMStagGetProductCoordinateArraysRead(dm, &arrc[0], &arrc[1], &arrc[2]));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      PetscReal     x = PetscRealPart(arrc[0][i][slot]), y = PetscRealPart(arrc[1][j][slot]);
      PetscScalar   v[3];
      DMStagStencil st[3];

      v[0] = y;
      v[1] = -x;
      v[2] = x + y;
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

/* NS on the test problem, with sol0 = the state, after NSFormJacobian() and NSFormFunction() into *f */
static PetscErrorCode CreateNS_Private(PetscBool body, PetscBool omega_t, DM *dm, Mesh *mesh, Phys *phys, NS *ns, Vec *f)
{
  SNES snes;
  Mat  J;

  PetscFunctionBeginUser;
  PetscCall(NSTestCreatePhys(2, 16, body, PETSC_FALSE, 1., omega_t, dm, mesh, phys));
  PetscCall(PhysSetBodyForce(*phys, BodyForce_Private, NULL));
  PetscCall(NSCreate(PETSC_COMM_WORLD, ns));
  PetscCall(NSSetPhys(*ns, *phys));
  PetscCall(NSSetTimeStepSize(*ns, 0.1));
  PetscCall(NSSetFromOptions(*ns));
  PetscCall(NSSetUp(*ns));
  PetscCall(FillState_Private(*phys, (*ns)->sol0));
  /* The Jacobian sets the time scales of the operators */
  PetscCall(NSGetSNES(*ns, &snes));
  PetscCall(SNESGetJacobian(snes, &J, NULL, NULL, NULL));
  PetscCall(NSFormJacobian(*ns, (*ns)->sol0, J));
  PetscCall(VecDuplicate((*ns)->sol0, f));
  PetscCall(NSFormFunction(*ns, (*ns)->sol0, *f));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The owned points at (loc, c) of IB point type type, including the extra end faces; *pts from PetscMalloc1 */
static PetscErrorCode GetPoints_Private(Mesh mesh, DM dm, DMStagStencilLocation loc, PetscInt c, MeshIBPointType type, PetscInt *n, DMStagStencil **pts)
{
  MeshIBPointType ptype;
  PetscInt        xs, ys, xm, ym, ex, ey, i, j, pass, cnt;

  PetscFunctionBeginUser;
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, &ex, &ey, NULL));
  if (loc != DMSTAG_LEFT) ex = 0;
  if (loc != DMSTAG_DOWN) ey = 0;
  *pts = NULL;
  for (pass = 0; pass < 2; ++pass) {
    cnt = 0;
    for (j = ys; j < ys + ym + ey; ++j) {
      for (i = xs; i < xs + xm + ex; ++i) {
        PetscCall(MeshGetIBPointType(mesh, loc, i, j, 0, &ptype));
        if (ptype != type) continue;
        if (pass) {
          (*pts)[cnt].loc = loc;
          (*pts)[cnt].i   = i;
          (*pts)[cnt].j   = j;
          (*pts)[cnt].k   = 0;
          (*pts)[cnt].c   = c;
        }
        ++cnt;
      }
    }
    if (!pass) PetscCall(PetscMalloc1(cnt, pts));
  }
  *n = cnt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Check the entries of the global vector X at pts against ref (zero, compared exactly, when ref is NULL) */
static PetscErrorCode CheckValues_Private(DM dm, Vec X, PetscInt n, const DMStagStencil pts[], const PetscScalar ref[], const char what[])
{
  Vec          Xl;
  PetscScalar *v;
  PetscInt     r;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc1(n, &v));
  PetscCall(DMGetLocalVector(dm, &Xl));
  PetscCall(DMGlobalToLocal(dm, X, INSERT_VALUES, Xl));
  PetscCall(DMStagVecGetValuesStencil(dm, Xl, n, pts, v));
  for (r = 0; r < n; ++r) {
    if (ref)
      PetscCheck(PetscAbsScalar(v[r] - ref[r]) < TOL, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s at (%" PetscInt_FMT ", %" PetscInt_FMT ") component %" PetscInt_FMT ": %g, expected %g", what, pts[r].i, pts[r].j, pts[r].c, (double)PetscRealPart(v[r]), (double)PetscRealPart(ref[r]));
    else PetscCheck(v[r] == 0., PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s at (%" PetscInt_FMT ", %" PetscInt_FMT ") component %" PetscInt_FMT ": %g, expected exactly 0", what, pts[r].i, pts[r].j, pts[r].c, (double)PetscRealPart(v[r]));
  }
  PetscCall(DMRestoreLocalVector(dm, &Xl));
  PetscCall(PetscFree(v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The values of the global vector X at pts; *v from PetscMalloc1 */
static PetscErrorCode GetValues_Private(DM dm, Vec X, PetscInt n, const DMStagStencil pts[], PetscScalar **v)
{
  Vec Xl;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc1(n, v));
  PetscCall(DMGetLocalVector(dm, &Xl));
  PetscCall(DMGlobalToLocal(dm, X, INSERT_VALUES, Xl));
  PetscCall(DMStagVecGetValuesStencil(dm, Xl, n, pts, *v));
  PetscCall(DMRestoreLocalVector(dm, &Xl));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* GHOST velocity rows: f = w_b g_d(t + dt) = -(fd_ibrows_v[d] 0)(t + dt); with omega_t, w_b g_d(t) differs somewhere */
static PetscErrorCode CheckGhostVelocity_Private(NS ns, Vec f, PetscBool omega_t)
{
  DM             dm;
  Mesh           mesh;
  DMStagStencil *pts;
  PetscScalar   *ref, *ref0;
  PetscInt       c_vel, n, d, r;
  PetscReal      maxdiff = 0.;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  for (d = 0; d < 2; ++d) {
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c_vel + d, MESH_IB_GHOST, &n, &pts));
    PetscCall(PetscMalloc2(n, &ref, n, &ref0));
    PetscCall(FlucaFDApplyAtPoints(ns->fd_ibrows_v[d], ns->t + ns->dt, dm, ns->zero, n, pts, ref));
    PetscCall(FlucaFDApplyAtPoints(ns->fd_ibrows_v[d], ns->t, dm, ns->zero, n, pts, ref0));
    for (r = 0; r < n; ++r) {
      ref[r]  = -ref[r];
      ref0[r] = -ref0[r];
      maxdiff = PetscMax(maxdiff, PetscAbsScalar(ref[r] - ref0[r]));
    }
    PetscCall(CheckValues_Private(dm, f, n, pts, ref, "GHOST velocity row"));
    PetscCall(PetscFree2(ref, ref0));
    PetscCall(PetscFree(pts));
  }
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost velocity rows: ok\n"));
  if (omega_t) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &maxdiff, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD));
    PetscCheck(maxdiff > 0., PETSC_COMM_WORLD, PETSC_ERR_PLIB, "GHOST velocity rows do not depend on the time of the wall data");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost velocity rows differ from those at t: ok\n"));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* GHOST pressure rows other than the pin: f = -((I - G_N) q)(t + dt/2), q = sol0, the time of p^{n+1/2}; with omega_t,
   the datum at t differs somewhere */
static PetscErrorCode CheckGhostPressure_Private(NS ns, Vec f, PetscBool omega_t)
{
  DM             dm;
  Mesh           mesh;
  DMStagStencil *pts;
  PetscScalar   *ref, *ref0;
  PetscInt       c_p, n, m, r;
  PetscReal      maxdiff = 0.;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c_p, MESH_IB_GHOST, &n, &pts));
  for (r = 0, m = 0; r < n; ++r) {
    if (pts[r].i == ns->pin.i && pts[r].j == ns->pin.j) continue;
    pts[m++] = pts[r];
  }
  PetscCall(PetscMalloc2(m, &ref, m, &ref0));
  PetscCall(FlucaFDApplyAtPoints(ns->fd_ibrows_p, ns->t + ns->dt / 2., dm, ns->sol0, m, pts, ref));
  PetscCall(FlucaFDApplyAtPoints(ns->fd_ibrows_p, ns->t, dm, ns->sol0, m, pts, ref0));
  for (r = 0; r < m; ++r) {
    ref[r]  = -ref[r];
    ref0[r] = -ref0[r];
    maxdiff = PetscMax(maxdiff, PetscAbsScalar(ref[r] - ref0[r]));
  }
  PetscCall(CheckValues_Private(dm, f, m, pts, ref, "GHOST pressure row"));
  PetscCall(PetscFree2(ref, ref0));
  PetscCall(PetscFree(pts));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost pressure rows: ok\n"));
  if (omega_t) {
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &maxdiff, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD));
    PetscCheck(maxdiff > 0., PETSC_COMM_WORLD, PETSC_ERR_PLIB, "GHOST pressure rows do not depend on the time of the datum");
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "ghost pressure rows differ from those at t: ok\n"));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The pinned row, SOLID cell rows and SOLID face rows of f are exactly zero */
static PetscErrorCode CheckZeroRows_Private(NS ns, Vec f)
{
  DM             dm;
  Mesh           mesh;
  DMStagStencil *pts;
  PetscInt       c_vel, c_p, c_U, n, c, d;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_FACE_VELOCITY, NULL, &c_U, NULL));
  PetscCheck(ns->pin_row >= 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "No pinned row");
  PetscCall(CheckValues_Private(dm, f, ns->pin_owned ? 1 : 0, &ns->pin, NULL, "Pinned row"));
  for (c = 0; c < 3; ++c) {
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c < 2 ? c_vel + c : c_p, MESH_IB_SOLID, &n, &pts));
    PetscCall(CheckValues_Private(dm, f, n, pts, NULL, "SOLID cell row"));
    PetscCall(PetscFree(pts));
  }
  for (d = 0; d < 2; ++d) {
    PetscCall(GetPoints_Private(mesh, dm, face_loc[d], c_U, MESH_IB_SOLID, &n, &pts));
    PetscCall(CheckValues_Private(dm, f, n, pts, NULL, "SOLID face row"));
    PetscCall(PetscFree(pts));
  }
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pinned and solid rows: ok\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* FLUID velocity rows more than 3 cells (in each direction) from every GHOST cell equal those of the run without the
   body, f0 */
static PetscErrorCode CheckFarFluid_Private(NS ns, Vec f, Vec f0)
{
  DM             dm;
  Mesh           mesh;
  DMStagStencil *pts;
  PetscScalar   *ref;
  PetscInt      *ghost;
  PetscInt       c_vel, Nx, Ny, xs, ys, xm, ym, n, m, d, i, j, r, ii, jj, cnt;
  PetscBool      near;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(DMStagGetGlobalSizes(dm, &Nx, &Ny, NULL));
  PetscCall(DMStagGetCorners(dm, &xs, &ys, NULL, &xm, &ym, NULL, NULL, NULL, NULL));
  PetscCall(PetscCalloc1(Nx * Ny, &ghost));
  for (j = ys; j < ys + ym; ++j) {
    for (i = xs; i < xs + xm; ++i) {
      MeshIBPointType type;

      PetscCall(MeshGetIBPointType(mesh, DMSTAG_ELEMENT, i, j, 0, &type));
      if (type == MESH_IB_GHOST) ghost[j * Nx + i] = 1;
    }
  }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, ghost, Nx * Ny, MPIU_INT, MPI_MAX, PETSC_COMM_WORLD));
  cnt = 0;
  for (d = 0; d < 2; ++d) {
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c_vel + d, MESH_IB_FLUID, &n, &pts));
    for (r = 0, m = 0; r < n; ++r) {
      near = PETSC_FALSE;
      for (jj = PetscMax(pts[r].j - 3, 0); jj <= PetscMin(pts[r].j + 3, Ny - 1); ++jj)
        for (ii = PetscMax(pts[r].i - 3, 0); ii <= PetscMin(pts[r].i + 3, Nx - 1); ++ii)
          if (ghost[jj * Nx + ii]) near = PETSC_TRUE;
      if (!near) pts[m++] = pts[r];
    }
    PetscCall(GetValues_Private(dm, f0, m, pts, &ref));
    PetscCall(CheckValues_Private(dm, f, m, pts, ref, "FLUID velocity row"));
    PetscCall(PetscFree(ref));
    PetscCall(PetscFree(pts));
    cnt += m;
  }
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &cnt, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCheck(cnt > 0, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "No FLUID velocity row far from the body");
  PetscCall(PetscFree(ghost));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "far fluid velocity rows: ok\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* NSIBExtendState_Internal() on a copy Y of sol0: GHOST cell entries equal the extension of sol0, SOLID cell entries
   are zero, FLUID cell entries and face entries are unchanged */
static PetscErrorCode CheckExtension_Private(NS ns)
{
  DM             dm;
  Mesh           mesh;
  Vec            Y, ys, xs;
  IS             is_U;
  DMStagStencil *pts;
  PetscScalar   *ref;
  PetscInt       c_vel, c_p, n, c;
  PetscBool      eq;

  PetscFunctionBeginUser;
  PetscCall(PhysGetSolutionDM(ns->phys, &dm));
  PetscCall(PhysGetMesh(ns->phys, &mesh));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_VELOCITY, NULL, &c_vel, NULL));
  PetscCall(PhysGetField(ns->phys, PHYS_FIELD_PRESSURE, NULL, &c_p, NULL));
  PetscCall(VecDuplicate(ns->sol0, &Y));
  PetscCall(VecCopy(ns->sol0, Y));
  PetscCall(NSIBExtendState_Internal(ns, Y));
  for (c = 0; c < 3; ++c) {
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c < 2 ? c_vel + c : c_p, MESH_IB_GHOST, &n, &pts));
    PetscCall(PetscMalloc1(n, &ref));
    PetscCall(FlucaFDApplyAtPoints(c < 2 ? ns->fd_ext_v[c] : ns->fd_ext_p, ns->t, dm, ns->sol0, n, pts, ref));
    PetscCall(CheckValues_Private(dm, Y, n, pts, ref, "Extended GHOST entry"));
    PetscCall(PetscFree(ref));
    PetscCall(PetscFree(pts));
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c < 2 ? c_vel + c : c_p, MESH_IB_SOLID, &n, &pts));
    PetscCall(CheckValues_Private(dm, Y, n, pts, NULL, "Extended SOLID entry"));
    PetscCall(PetscFree(pts));
    PetscCall(GetPoints_Private(mesh, dm, DMSTAG_ELEMENT, c < 2 ? c_vel + c : c_p, MESH_IB_FLUID, &n, &pts));
    PetscCall(GetValues_Private(dm, ns->sol0, n, pts, &ref));
    PetscCall(CheckValues_Private(dm, Y, n, pts, ref, "Extended FLUID entry"));
    PetscCall(PetscFree(ref));
    PetscCall(PetscFree(pts));
  }
  PetscCall(NSGetField(ns, PHYS_FIELD_FACE_VELOCITY, &is_U));
  PetscCall(VecGetSubVector(Y, is_U, &ys));
  PetscCall(VecGetSubVector(ns->sol0, is_U, &xs));
  PetscCall(VecEqual(ys, xs, &eq));
  PetscCall(VecRestoreSubVector(ns->sol0, is_U, &xs));
  PetscCall(VecRestoreSubVector(Y, is_U, &ys));
  PetscCheck(eq, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The extension changed face velocities");
  PetscCall(VecDestroy(&Y));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "extension: ok\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Without the body, NSIBExtendState_Internal() leaves the state unchanged */
static PetscErrorCode CheckExtensionNoBody_Private(NS ns)
{
  Vec       Y;
  PetscBool eq;

  PetscFunctionBeginUser;
  PetscCall(VecDuplicate(ns->sol0, &Y));
  PetscCall(VecCopy(ns->sol0, Y));
  PetscCall(NSIBExtendState_Internal(ns, Y));
  PetscCall(VecEqual(Y, ns->sol0, &eq));
  PetscCheck(eq, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "The extension changed the state without a body");
  PetscCall(VecDestroy(&Y));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "extension without body: ok\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM        dm, dm0;
  Mesh      mesh, mesh0;
  Phys      phys, phys0;
  NS        ns, ns0;
  Vec       f, f0;
  PetscBool omega_t = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-omega_t", &omega_t, NULL));
  PetscCall(CreateNS_Private(PETSC_TRUE, omega_t, &dm, &mesh, &phys, &ns, &f));
  PetscCall(CreateNS_Private(PETSC_FALSE, omega_t, &dm0, &mesh0, &phys0, &ns0, &f0));
  PetscCheck(ns->has_ib && !ns0->has_ib, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Unexpected IB set-up");

  PetscCall(CheckGhostVelocity_Private(ns, f, omega_t));
  PetscCall(CheckGhostPressure_Private(ns, f, omega_t));
  PetscCall(CheckZeroRows_Private(ns, f));
  PetscCall(CheckFarFluid_Private(ns, f, f0));
  PetscCall(CheckExtension_Private(ns));
  PetscCall(CheckExtensionNoBody_Private(ns0));

  PetscCall(VecDestroy(&f0));
  PetscCall(NSDestroy(&ns0));
  PetscCall(PhysDestroy(&phys0));
  PetscCall(MeshDestroy(&mesh0));
  PetscCall(DMDestroy(&dm0));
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
    suffix: rhs
    nsize: 1
    args: -stag_grid_x 16 -stag_grid_y 16

  test:
    suffix: rhs_omega_t
    nsize: 1
    args: -stag_grid_x 16 -stag_grid_y 16 -omega_t

TEST*/
