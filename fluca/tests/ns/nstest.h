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
