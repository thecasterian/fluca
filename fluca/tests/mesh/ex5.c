#include <flucamesh.h>
#include <flucasys.h>
#include <flucaviewer.h>
#include <petscdmstag.h>

static const char help[] = "Test Mesh vectors: MeshCreateGlobalVector and MeshVecSetFields, written with VecView and read back with VecLoad in CGNS\n"
                           "Options:\n"
                           "  -dim <int>         : spatial dimension, 2 or 3 (default: 2)\n"
                           "  -file <file>       : CGNS file to write and read (default: mesh_ex5.cgns)\n"
                           "  -compatible <bool> : name the fields of a vector of a compatible DMStag with MeshVecSetFields instead (default: false)\n";

/* An analytic value per point and component: distinct for every location, component and index */
static PetscScalar Value_Private(DMStagStencilLocation loc, PetscInt c, PetscInt i, PetscInt j, PetscInt k)
{ return (PetscScalar)(100 * loc + 10 * c + i) + 0.1 * j + 0.01 * k; }

/* Fill every owned cell component and, if the DM has face DOF, the face normal to every direction */
static PetscErrorCode Fill_Private(Vec v)
{
  DM                          dm;
  PetscInt                    dim, s[3], m[3], ne[3], e[3], p[3], d, l, c, dof;
  DMStagStencil               st;
  PetscScalar                 val;
  const DMStagStencilLocation locs[4] = {DMSTAG_ELEMENT, DMSTAG_LEFT, DMSTAG_DOWN, DMSTAG_BACK};

  PetscFunctionBeginUser;
  PetscCall(VecGetDM(v, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagGetCorners(dm, &s[0], &s[1], &s[2], &m[0], &m[1], &m[2], &ne[0], &ne[1], &ne[2]));
  for (d = dim; d < 3; ++d) {
    s[d] = 0;
    m[d] = 1;
  }
  for (l = 0; l <= dim; ++l) {
    PetscCall(DMStagGetLocationDOF(dm, locs[l], &dof));
    for (d = 0; d < 3; ++d) e[d] = s[d] + m[d] + (d < dim && l == d + 1 ? ne[d] : 0);
    for (p[2] = s[2]; p[2] < e[2]; ++p[2])
      for (p[1] = s[1]; p[1] < e[1]; ++p[1])
        for (p[0] = s[0]; p[0] < e[0]; ++p[0])
          for (c = 0; c < dof; ++c) {
            st.loc = locs[l];
            st.i   = p[0];
            st.j   = p[1];
            st.k   = p[2];
            st.c   = c;
            val    = Value_Private(locs[l], c, p[0], p[1], p[2]);
            PetscCall(DMStagVecSetValuesStencil(dm, v, 1, &st, &val, INSERT_VALUES));
          }
  }
  PetscCall(VecAssemblyBegin(v));
  PetscCall(VecAssemblyEnd(v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM          dm, cdm = NULL;
  Mesh        mesh;
  Vec         u, w;
  PetscViewer viewer;
  PetscInt    dim = 2, nfields = 3;
  char        file[PETSC_MAX_PATH_LEN] = "mesh_ex5.cgns";
  PetscBool   compatible               = PETSC_FALSE, equal;
  PetscReal   norm;
  MeshField   fields[3] = {
    {"Pressure",       DMSTAG_ELEMENT, 0, 1},
    {"Velocity",       DMSTAG_ELEMENT, 1, 2},
    {"VelocityNormal", DMSTAG_LEFT,    0, 1}
  };

  PetscFunctionBeginUser;
  PetscCall(FlucaInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-dim", &dim, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-file", file, sizeof(file), NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-compatible", &compatible, NULL));
  fields[1].ncomp = dim;

  /* Cells carry 1 + dim components and faces 1, except on the mesh DM of -compatible, which carries one cell component */
  if (dim == 2) PetscCall(DMStagCreate2d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_PERIODIC, 4, 3, PETSC_DECIDE, PETSC_DECIDE, 0, compatible ? 0 : 1, compatible ? 1 : 1 + dim, DMSTAG_STENCIL_STAR, 1, NULL, NULL, &dm));
  else
    PetscCall(DMStagCreate3d(PETSC_COMM_WORLD, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_PERIODIC, 3, 2, 2, PETSC_DECIDE, PETSC_DECIDE, PETSC_DECIDE, 0, 0, compatible ? 0 : 1, compatible ? 1 : 1 + dim, DMSTAG_STENCIL_STAR, 1, NULL, NULL, NULL, &dm));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMSetUp(dm));
  PetscCall(DMStagSetUniformCoordinatesProduct(dm, 0., 1., 0., 2., 0., 3.));
  PetscCall(MeshCartesianCreate(dm, &mesh));
  PetscCall(MeshSetUp(mesh));

  if (!compatible) PetscCall(MeshCreateGlobalVector(mesh, nfields, fields, &u));
  else {
    if (dim == 2) PetscCall(DMStagCreateCompatibleDMStag(dm, 0, 1, 1 + dim, 0, &cdm));
    else PetscCall(DMStagCreateCompatibleDMStag(dm, 0, 0, 1, 1 + dim, &cdm));
    PetscCall(DMCreateGlobalVector(cdm, &u));
    PetscCall(MeshVecSetFields(mesh, u, nfields, fields));
  }
  PetscCall(Fill_Private(u));

  PetscCall(PetscViewerFlucaCGNSOpen(PETSC_COMM_WORLD, file, FILE_MODE_WRITE, &viewer));
  PetscCall(VecView(u, viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  /* The duplicate carries the fields */
  PetscCall(VecDuplicate(u, &w));
  PetscCall(VecZeroEntries(w));
  PetscCall(PetscViewerFlucaCGNSOpen(PETSC_COMM_WORLD, file, FILE_MODE_READ, &viewer));
  PetscCall(VecLoad(w, viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  PetscCall(VecNorm(u, NORM_1, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Written vector 1-norm: %.6f\n", (double)norm));
  PetscCall(VecNorm(w, NORM_1, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Loaded vector 1-norm: %.6f\n", (double)norm));
  PetscCall(VecEqual(u, w, &equal));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Loaded equals written: %s\n", equal ? "yes" : "no"));

  PetscCall(VecDestroy(&w));
  PetscCall(VecDestroy(&u));
  PetscCall(DMDestroy(&cdm));
  PetscCall(MeshDestroy(&mesh));
  PetscCall(DMDestroy(&dm));
  PetscCall(FlucaFinalize());
  return 0;
}

/*TEST

  test:
    suffix: cgns_roundtrip_2d
    nsize: 1
    args: -dim 2 -file mesh_ex5_2d.cgns

  test:
    suffix: cgns_roundtrip_3d
    nsize: 1
    args: -dim 3 -file mesh_ex5_3d.cgns

  test:
    suffix: cgns_roundtrip_compatible_2d
    nsize: 1
    args: -dim 2 -compatible -file mesh_ex5_compatible_2d.cgns

TEST*/
