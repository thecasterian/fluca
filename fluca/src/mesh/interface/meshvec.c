#include <fluca/private/meshimpl.h>
#include <fluca/private/flucaviewercgnsimpl.h>
#include <petsc/private/vecimpl.h>

#define MESH_VEC_MAX_FIELDS     8
#define MESH_VEC_MAX_NAME_LEN   64
#define MESH_VEC_COMPOSED_MESH  "Fluca_Mesh"
#define MESH_VEC_COMPOSED_SPECS "Fluca_MeshVecFields"

/* The field layout of a vector, composed on it in a PetscContainer so that VecDuplicate() carries it. It describes the
   vector's own DM, so it stays valid if the DM that made the field list is set up again. Fixed-size so that the
   container can be freed with PetscCtxDestroyDefault(). */
typedef struct {
  PetscInt nfields;
  struct {
    char                  name[MESH_VEC_MAX_NAME_LEN];
    DMStagStencilLocation loc; /* DMSTAG_ELEMENT, or DMSTAG_LEFT for every face orientation */
    PetscInt              c0;
    PetscInt              ncomp;
  } fields[MESH_VEC_MAX_FIELDS];
  PetscErrorCode (*view_default)(Vec, PetscViewer); /* VECOP_VIEW of the plain vector, for non-CGNS viewers */
  PetscErrorCode (*load_default)(Vec, PetscViewer); /* VECOP_LOAD of the plain vector, for non-CGNS viewers */
} MeshVecFields;

static PetscErrorCode VecGetMeshFields_Private(Vec v, Mesh *mesh, MeshVecFields **mf)
{
  PetscContainer container;

  PetscFunctionBegin;
  PetscCall(PetscObjectQuery((PetscObject)v, MESH_VEC_COMPOSED_MESH, (PetscObject *)mesh));
  PetscCall(PetscObjectQuery((PetscObject)v, MESH_VEC_COMPOSED_SPECS, (PetscObject *)&container));
  PetscCheck(*mesh && container, PetscObjectComm((PetscObject)v), PETSC_ERR_ARG_WRONG, "Vector has no fields set by MeshVecSetFields()");
  PetscCall(PetscContainerGetPointer(container, (void **)mf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecView_Mesh_Private(Vec v, PetscViewer viewer)
{
  Mesh           mesh;
  MeshVecFields *mf;
  DM             dm;
  PetscInt       f, step;
  PetscReal      time;
  PetscBool      iscgns;

  PetscFunctionBegin;
  PetscCall(VecGetMeshFields_Private(v, &mesh, &mf));
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERFLUCACGNS, &iscgns));
  if (!iscgns) {
    PetscCall((*mf->view_default)(v, viewer));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscCall(VecGetDM(v, &dm));
  PetscCall(DMGetOutputSequenceNumber(dm, &step, &time));
  if (step < 0) {
    step = 0;
    time = 0.;
  }
  PetscCall(PetscViewerFlucaCGNSBeginStep_Internal(viewer, step, time));
  PetscCall(MeshView(mesh, viewer)); /* the grid zone, once per file */
  for (f = 0; f < mf->nfields; ++f) PetscCall(PetscViewerFlucaCGNSWriteDMStagComponents_Internal(viewer, v, mf->fields[f].loc, mf->fields[f].c0, mf->fields[f].ncomp, mf->fields[f].name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecLoad_Mesh_Private(Vec v, PetscViewer viewer)
{
  Mesh           mesh;
  MeshVecFields *mf;
  PetscInt       f;
  PetscBool      iscgns;

  PetscFunctionBegin;
  PetscCall(VecGetMeshFields_Private(v, &mesh, &mf));
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERFLUCACGNS, &iscgns));
  if (!iscgns) {
    PetscCall((*mf->load_default)(v, viewer));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  for (f = 0; f < mf->nfields; ++f) PetscCall(PetscViewerFlucaCGNSReadDMStagComponents_Internal(viewer, v, mf->fields[f].loc, mf->fields[f].c0, mf->fields[f].ncomp, mf->fields[f].name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The vector's DMStag must lay out the same cells on every rank as the mesh DM: fields are written on the mesh's grid */
static PetscErrorCode MeshCheckCompatibleDM_Private(Mesh mesh, DM dm)
{
  PetscInt  dim, mdim, d, s[2][3], c[2][3], n[2][3];
  PetscBool isstag;

  PetscFunctionBegin;
  PetscCheck(dm, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_WRONG, "Vector has no DM");
  PetscCall(PetscObjectTypeCompare((PetscObject)dm, DMSTAG, &isstag));
  PetscCheck(isstag, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_WRONG, "Vector DM must be a DMStag");
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMGetDimension(mesh->dm, &mdim));
  PetscCheck(dim == mdim, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_INCOMP, "Vector DM dimension %" PetscInt_FMT " differs from the mesh dimension %" PetscInt_FMT, dim, mdim);
  PetscCall(DMStagGetGlobalSizes(mesh->dm, &s[0][0], &s[0][1], &s[0][2]));
  PetscCall(DMStagGetGlobalSizes(dm, &s[1][0], &s[1][1], &s[1][2]));
  PetscCall(DMStagGetCorners(mesh->dm, &c[0][0], &c[0][1], &c[0][2], &n[0][0], &n[0][1], &n[0][2], NULL, NULL, NULL));
  PetscCall(DMStagGetCorners(dm, &c[1][0], &c[1][1], &c[1][2], &n[1][0], &n[1][1], &n[1][2], NULL, NULL, NULL));
  for (d = 0; d < dim; ++d) {
    PetscCheck(s[0][d] == s[1][d], PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_INCOMP, "Vector DM has %" PetscInt_FMT " cells in direction %" PetscInt_FMT ", the mesh %" PetscInt_FMT, s[1][d], d, s[0][d]);
    PetscCheck(c[0][d] == c[1][d] && n[0][d] == n[1][d], PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "Vector DM distributes cells in direction %" PetscInt_FMT " differently from the mesh DM", d);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Name the fields of v so that VecView() and VecLoad() with a PETSCVIEWERFLUCACGNS viewer write and read the mesh grid
   and each field. Other viewers fall back to the vector's own operations, and VecDuplicate() carries the fields. */
PetscErrorCode MeshVecSetFields(Mesh mesh, Vec v, PetscInt nfields, const MeshField fields[])
{
  PetscContainer container;
  MeshVecFields *mf;
  DM             dm;
  PetscInt       f, dof;
  size_t         len;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(mesh, MESH_CLASSID, 1);
  PetscValidHeaderSpecific(v, VEC_CLASSID, 2);
  if (nfields) PetscAssertPointer(fields, 4);
  PetscCheck(mesh->setupcalled, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_WRONGSTATE, "Must call MeshSetUp() before MeshVecSetFields()");
  PetscCheck(nfields >= 0 && nfields <= MESH_VEC_MAX_FIELDS, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_OUTOFRANGE, "Number of fields %" PetscInt_FMT " must be in [0, %d]", nfields, MESH_VEC_MAX_FIELDS);
  PetscCall(VecGetDM(v, &dm));
  PetscCall(MeshCheckCompatibleDM_Private(mesh, dm));

  PetscCall(PetscNew(&mf));
  mf->nfields = nfields;
  for (f = 0; f < nfields; ++f) {
    PetscCheck(fields[f].name, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_NULL, "Field %" PetscInt_FMT " has no name", f);
    PetscCall(PetscStrlen(fields[f].name, &len));
    PetscCheck(len > 0 && len < MESH_VEC_MAX_NAME_LEN, PetscObjectComm((PetscObject)mesh), PETSC_ERR_SUP, "Field name \"%s\" must have 1 to %d characters", fields[f].name, MESH_VEC_MAX_NAME_LEN - 1);
    PetscCheck(fields[f].loc == DMSTAG_ELEMENT || fields[f].loc == DMSTAG_LEFT, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_OUTOFRANGE, "Field %s: location must be DMSTAG_ELEMENT or DMSTAG_LEFT", fields[f].name);
    PetscCall(DMStagGetLocationDOF(dm, fields[f].loc, &dof));
    PetscCheck(fields[f].ncomp >= 1 && fields[f].ncomp <= 3, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_OUTOFRANGE, "Field %s has %" PetscInt_FMT " components; 1 to 3 are supported", fields[f].name, fields[f].ncomp);
    PetscCheck(fields[f].c0 >= 0 && fields[f].c0 + fields[f].ncomp <= dof, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_OUTOFRANGE, "Field %s: components [%" PetscInt_FMT ", %" PetscInt_FMT ") exceed the %" PetscInt_FMT " DOF at its location",
               fields[f].name, fields[f].c0, fields[f].c0 + fields[f].ncomp, dof);
    PetscCall(PetscStrncpy(mf->fields[f].name, fields[f].name, sizeof(mf->fields[f].name)));
    mf->fields[f].loc   = fields[f].loc;
    mf->fields[f].c0    = fields[f].c0;
    mf->fields[f].ncomp = fields[f].ncomp;
  }
  /* Keep the plain operations of a vector whose fields are set again */
  if (v->ops->view == VecView_Mesh_Private) {
    Mesh           old_mesh;
    MeshVecFields *old;

    PetscCall(VecGetMeshFields_Private(v, &old_mesh, &old));
    mf->view_default = old->view_default;
    mf->load_default = old->load_default;
  } else {
    mf->view_default = v->ops->view;
    mf->load_default = v->ops->load;
  }
  PetscCall(PetscContainerCreate(PetscObjectComm((PetscObject)v), &container));
  PetscCall(PetscContainerSetPointer(container, mf));
  PetscCall(PetscContainerSetCtxDestroy(container, PetscCtxDestroyDefault));
  PetscCall(PetscObjectCompose((PetscObject)v, MESH_VEC_COMPOSED_SPECS, (PetscObject)container));
  PetscCall(PetscContainerDestroy(&container));
  PetscCall(PetscObjectCompose((PetscObject)v, MESH_VEC_COMPOSED_MESH, (PetscObject)mesh));
  PetscCall(VecSetOperation(v, VECOP_VIEW, (void (*)(void))VecView_Mesh_Private));
  PetscCall(VecSetOperation(v, VECOP_LOAD, (void (*)(void))VecLoad_Mesh_Private));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* A global vector of the mesh DM whose fields VecView() and VecLoad() write and read in CGNS, as for MeshVecSetFields() */
PetscErrorCode MeshCreateGlobalVector(Mesh mesh, PetscInt nfields, const MeshField fields[], Vec *v)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(mesh, MESH_CLASSID, 1);
  PetscAssertPointer(v, 4);
  PetscCheck(mesh->setupcalled, PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_WRONGSTATE, "Must call MeshSetUp() before MeshCreateGlobalVector()");
  PetscCall(DMCreateGlobalVector(mesh->dm, v));
  PetscCall(MeshVecSetFields(mesh, *v, nfields, fields));
  PetscFunctionReturn(PETSC_SUCCESS);
}
