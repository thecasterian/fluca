#pragma once

#include <flucamesh.h>
#include <flucaphys.h>
#include <petscdmstag.h>

typedef struct {
  PetscReal c[3];    /* centre */
  PetscReal R;       /* radius */
  PetscReal omega;   /* angular velocity, or its rate when omega_t */
  PetscBool omega_t; /* angular velocity omega * t */
} NSTestBody;

/* One body per test executable; its callbacks read this */
static NSTestBody nstest_body;

static PetscErrorCode NSTestLevelSet(PetscInt dim, const PetscReal x[], void *ctx, PetscReal *phi)
{
  const NSTestBody *b = (const NSTestBody *)ctx;
  PetscInt          d;

  PetscFunctionBeginUser;
  *phi = -b->R * b->R;
  for (d = 0; d < dim; ++d) *phi += (x[d] - b->c[d]) * (x[d] - b->c[d]);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Rotation about the axis through the centre along z: u = w(t) (-(y - c_y), x - c_x, 0) */
static PetscErrorCode NSTestBodyVelocity(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  const NSTestBody *b = (const NSTestBody *)ctx;
  PetscReal         w = b->omega_t ? b->omega * t : b->omega;

  PetscFunctionBeginUser;
  u[0] = -w * (x[1] - b->c[1]);
  u[1] = w * (x[0] - b->c[0]);
  if (dim > 2) u[2] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode NSTestBodyVelocityDot(PetscInt dim, PetscReal t, const PetscReal x[], void *ctx, PetscScalar u[])
{
  const NSTestBody *b    = (const NSTestBody *)ctx;
  PetscReal         wdot = b->omega_t ? b->omega : 0.;

  PetscFunctionBeginUser;
  u[0] = -wdot * (x[1] - b->c[1]);
  u[1] = wdot * (x[0] - b->c[0]);
  if (dim > 2) u[2] = 0.;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Unit square (cube) with velocity walls; optional body: circle (sphere) centre 0.5, R = 0.2, level set
   phi = r^2 - R^2, rotating about the centre with angular velocity omega (omega * t when omega_t); body outside the
   domain when outside. dm, mesh and phys are created; NS is not. N is the default grid size, overridden by
   -stag_grid_x/y/z. */
static PetscErrorCode NSTestCreatePhys(PetscInt dim, PetscInt N, PetscBool body, PetscBool outside, PetscReal omega, PetscBool omega_t, DM *dm, Mesh *mesh, Phys *phys)
{
  PhysBC   wall = {PHYS_BC_VELOCITY, NULL, NULL, NULL, NULL};
  IBBody   ib;
  PetscInt d, f;

  PetscFunctionBeginUser;
  if (dim == 2) PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, N, N, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, dm));
  else PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, N, N, N, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 0, 0, 0, 1, DMSTAG_STENCIL_STAR, 2, NULL, NULL, NULL, dm));
  PetscCall(DMSetFromOptions(*dm));
  PetscCall(DMSetUp(*dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(*dm, 0., 1., 0., 1., 0., 1.));

  PetscCall(MeshCartesianCreate(*dm, mesh));
  if (body) {
    for (d = 0; d < 3; ++d) nstest_body.c[d] = outside ? 10.5 : 0.5;
    nstest_body.R       = 0.2;
    nstest_body.omega   = omega;
    nstest_body.omega_t = omega_t;
    PetscCall(IBBodyCreate(PETSC_COMM_WORLD, &ib));
    PetscCall(IBBodySetType(ib, IBBODYLEVELSET));
    PetscCall(IBBodyLevelSetSetFunction(ib, NSTestLevelSet, &nstest_body));
    PetscCall(IBBodySetVelocityFunction(ib, NSTestBodyVelocity, NSTestBodyVelocityDot, &nstest_body));
    PetscCall(MeshAddBody(*mesh, ib));
    PetscCall(IBBodyDestroy(&ib));
  }
  PetscCall(MeshSetUp(*mesh));

  PetscCall(PhysCreate(PETSC_COMM_WORLD, phys));
  PetscCall(PhysSetType(*phys, PHYSLAMINAR));
  PetscCall(PhysSetMesh(*phys, *mesh));
  PetscCall(PhysSetDensity(*phys, 1.));
  PetscCall(PhysSetViscosity(*phys, 0.1));
  for (f = 0; f < 2 * dim; ++f) PetscCall(PhysSetBoundaryCondition(*phys, f, wall));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The point at (loc, c) of IB point type type with the smallest global index other than exclude, over all ranks:
   *row is its global index and *st its stencil on every rank; *row = -1 when there is none */
PETSC_UNUSED static PetscErrorCode NSTestFirstIBRow(Mesh mesh, DM dm, DMStagStencilLocation loc, PetscInt c, MeshIBPointType type, PetscInt exclude, PetscInt *row, DMStagStencil *st)
{
  const DMStagStencilLocation floc[3] = {DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_BACK};
  ISLocalToGlobalMapping      ltog;
  DMStagStencil               p;
  MeshIBPointType             ptype;
  PetscInt                    dim, xs[3], xm[3], ex[3], hi[3], idx[3], best[3] = {-1, -1, -1}, i, g, gmin = PETSC_INT_MAX;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetLocalToGlobalMapping(dm, &ltog));
  PetscCall(DMStagGetCorners(dm, &xs[0], &xs[1], &xs[2], &xm[0], &xm[1], &xm[2], &ex[0], &ex[1], &ex[2]));
  for (i = 0; i < 3; ++i) {
    if (i >= dim) {
      xs[i] = 0;
      xm[i] = 1;
    }
    hi[i] = xs[i] + xm[i] + (i < dim && loc == floc[i] ? ex[i] : 0);
  }
  p.loc = loc;
  p.c   = c;
  for (idx[2] = xs[2]; idx[2] < hi[2]; ++idx[2]) {
    for (idx[1] = xs[1]; idx[1] < hi[1]; ++idx[1]) {
      for (idx[0] = xs[0]; idx[0] < hi[0]; ++idx[0]) {
        PetscCall(MeshGetIBPointType(mesh, loc, idx[0], idx[1], idx[2], &ptype));
        if (ptype != type) continue;
        p.i = idx[0];
        p.j = idx[1];
        p.k = idx[2];
        PetscCall(DMStagStencilToIndexLocal(dm, dim, 1, &p, &g));
        PetscCall(ISLocalToGlobalMappingApply(ltog, 1, &g, &g));
        if (g == exclude || g >= gmin) continue;
        gmin = g;
        for (i = 0; i < 3; ++i) best[i] = idx[i];
      }
    }
  }
  g = gmin;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &gmin, 1, MPIU_INT, MPI_MIN, PetscObjectComm((PetscObject)dm)));
  if (g != gmin) best[0] = best[1] = best[2] = -1;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, best, 3, MPIU_INT, MPI_MAX, PetscObjectComm((PetscObject)dm)));
  *row    = gmin == PETSC_INT_MAX ? -1 : gmin;
  st->loc = loc;
  st->c   = c;
  st->i   = best[0];
  st->j   = best[1];
  st->k   = best[2];
  PetscFunctionReturn(PETSC_SUCCESS);
}
