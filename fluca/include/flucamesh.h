#pragma once

#include <flucasys.h>
#include <petscdmstag.h>
#include <flucaibbody.h>

/* Mesh - The computational grid: a user-provided DMStag plus what the solver needs to know about it */
typedef struct _p_Mesh *Mesh;

typedef const char *MeshType;
#define MESHCARTESIAN "cartesian" /* Rectilinear grid given by the DMStag product coordinates; immersed bodies via MeshAddBody */

FLUCA_EXTERN PetscClassId MESH_CLASSID;

FLUCA_EXTERN PetscErrorCode MeshInitializePackage(void);
FLUCA_EXTERN PetscErrorCode MeshFinalizePackage(void);

FLUCA_EXTERN PetscErrorCode MeshCreate(MPI_Comm, Mesh *);
FLUCA_EXTERN PetscErrorCode MeshSetType(Mesh, MeshType);
FLUCA_EXTERN PetscErrorCode MeshGetType(Mesh, MeshType *);
FLUCA_EXTERN PetscErrorCode MeshSetDM(Mesh, DM);
FLUCA_EXTERN PetscErrorCode MeshGetDM(Mesh, DM *);
FLUCA_EXTERN PetscErrorCode MeshGetDimension(Mesh, PetscInt *);
FLUCA_EXTERN PetscErrorCode MeshSetFromOptions(Mesh);
FLUCA_EXTERN PetscErrorCode MeshSetUp(Mesh);
FLUCA_EXTERN PetscErrorCode MeshView(Mesh, PetscViewer);
FLUCA_EXTERN PetscErrorCode MeshViewFromOptions(Mesh, PetscObject, const char[]);
FLUCA_EXTERN PetscErrorCode MeshLoad(Mesh, PetscViewer);
FLUCA_EXTERN PetscErrorCode MeshDestroy(Mesh *);

/* Vectors on the mesh. A field is written to and read from CGNS under name, a CGNS data-name identifier (SIDS Appendix
   A); a field with 2 or 3 components is written as <name>X, <name>Y, <name>Z. */
typedef struct {
  const char           *name;
  DMStagStencilLocation loc;   /* DMSTAG_ELEMENT, or DMSTAG_LEFT for the faces normal to every direction */
  PetscInt              c0;    /* first component at loc */
  PetscInt              ncomp; /* 1 to 3 */
} MeshField;

FLUCA_EXTERN PetscErrorCode MeshCreateGlobalVector(Mesh, PetscInt, const MeshField[], Vec *);
FLUCA_EXTERN PetscErrorCode MeshVecSetFields(Mesh, Vec, PetscInt, const MeshField[]);

/* MESHCARTESIAN */
FLUCA_EXTERN PetscErrorCode MeshCartesianCreate(DM, Mesh *);

/* Immersed boundary */
typedef enum {
  MESH_IB_FLUID,
  MESH_IB_GHOST, /* cell with phi < 0 and a fluid star neighbour; carries a ghost record. Faces are never GHOST */
  MESH_IB_SOLID,
} MeshIBPointType;
FLUCA_EXTERN const char *MeshIBPointTypes[];

FLUCA_EXTERN PetscErrorCode MeshAddBody(Mesh, IBBody);
FLUCA_EXTERN PetscErrorCode MeshGetNumBodies(Mesh, PetscInt *);
FLUCA_EXTERN PetscErrorCode MeshGetBody(Mesh, PetscInt, IBBody *);
FLUCA_EXTERN PetscErrorCode MeshGetIBLevelSet(Mesh, Vec *);
FLUCA_EXTERN PetscErrorCode MeshGetIBPointType(Mesh, DMStagStencilLocation, PetscInt, PetscInt, PetscInt, MeshIBPointType *);

FLUCA_EXTERN PetscFunctionList MeshList;
FLUCA_EXTERN PetscErrorCode    MeshRegister(const char[], PetscErrorCode (*)(Mesh));
