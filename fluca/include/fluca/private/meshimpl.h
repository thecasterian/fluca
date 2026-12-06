#pragma once

#include <fluca/private/flucaimpl.h>
#include <flucamesh.h>
#include <fluca/private/ibbodyimpl.h>
#include <petsc/private/hashmapi.h>

#define MESH_MIN_DIM 1
#define MESH_MAX_DIM 3

FLUCA_EXTERN PetscBool      MeshRegisterAllCalled;
FLUCA_EXTERN PetscErrorCode MeshRegisterAll(void);
FLUCA_EXTERN PetscLogEvent  MESH_SetUp;

#define MESH_IB_MAX_LOC    4   /* element and one face location per direction */
#define MESH_IB_MAX_BODIES 127 /* body ids are stored as int8_t */

#define MESH_IB_GATHER_WIDTH  5  /* reach of the ghost records and of the dm_phi halo, in cells */
#define MESH_IB_MAX_NEIGHBORS 30 /* fit nodes per ghost record */

/* One owned ghost cell. Indices are unwrapped: a periodic neighbour may lie outside [0, N) and its coordinates are
   shifted by whole periods (MeshIBGetPointCoordinate_Internal) */
typedef struct {
  PetscInt  i, j, k;   /* ghost cell */
  PetscInt  body;      /* body id of the ghost */
  PetscReal x_w[3];    /* wall intercept */
  PetscReal normal[3]; /* unit, at x_w, pointing into the fluid */
  PetscReal x_i[3];    /* image point 2 x_w - x_g */
  PetscBool fallback;  /* intercept from the linear-root fallback */
  PetscInt  nnb;       /* fit nodes: FLUID cells, element location */
  PetscInt  nb[MESH_IB_MAX_NEIGHBORS][3];
} MeshIBGhost;

typedef struct {
  DMStagStencilLocation loc;
  PetscInt              slot; /* slot of loc in the dm_phi local layout */
} MeshIBLocation;

typedef struct {
  /* Bodies, added before MeshSetUp() */
  PetscInt nbodies;
  IBBody  *bodies;      /* referenced */
  PetscInt nloaded;     /* bodies 0..nloaded-1 are presampled; their phi was loaded by MeshLoad() */
  Vec      body_loaded; /* global body ids on dm_phi, from MeshLoad() to MeshSetUp() */

  /* Built by MeshSetUp() when nbodies > 0 */
  DM                 dm_phi;                                  /* layout of mesh->dm, one dof per classified location, box stencil of MESH_IB_GATHER_WIDTH */
  Vec                phi_local;                               /* every ghosted entry, up to MESH_IB_GATHER_WIDTH, sampled directly */
  Vec                phi_global;                              /* named "LevelSet" */
  const PetscScalar *arr_phi;                                 /* read-only array of phi_local, held until destroy */
  int8_t            *body_id;                                 /* argmin body per entry of phi_local */
  PetscInt           gx[MESH_MAX_DIM], gn[MESH_MAX_DIM], epe; /* dm_phi ghost corners (0 and 1 beyond dim), entries per element */
  PetscInt           N[MESH_MAX_DIM];
  PetscBool          periodic[MESH_MAX_DIM];
  PetscReal         *coord[MESH_MAX_DIM][2];                       /* element centres [0] and faces [1] at index gx + n, entry n */
  PetscReal          face_lo[MESH_MAX_DIM], face_hi[MESH_MAX_DIM]; /* coordinates of domain faces 0 and N */
  PetscInt           nloc;
  MeshIBLocation     locs[MESH_IB_MAX_LOC];
  PetscInt           nghost, maxghost;
  MeshIBGhost       *ghosts;    /* owned ghost cells, in loop order */
  PetscHMapI         ghost_map; /* dm_phi local index of the element -> entry of ghosts */
} MeshIB;

/* Whether loc lies on the faces normal to direction d */
static inline PetscBool MeshIBIsFaceInDir_Private(DMStagStencilLocation loc, PetscInt d)
{
  return (d == 0 && loc == DMSTAG_LEFT) || (d == 1 && loc == DMSTAG_DOWN) || (d == 2 && loc == DMSTAG_BACK);
}

typedef struct _MeshOps *MeshOps;

struct _MeshOps {
  PetscErrorCode (*setfromoptions)(Mesh, PetscOptionItems);
  PetscErrorCode (*setup)(Mesh);
  PetscErrorCode (*destroy)(Mesh);
  PetscErrorCode (*view)(Mesh, PetscViewer);
  PetscErrorCode (*load)(Mesh, PetscViewer);
};

struct _p_Mesh {
  PETSCHEADER(struct _MeshOps);

  /* Data ----------------------------------------------------------------- */
  DM       dm;   /* user-provided or loaded DMStag; referenced */
  PetscInt dim;  /* spatial dimension, from dm */
  void    *data; /* implementation-specific data */
  MeshIB   ib;   /* immersed boundary data */

  /* Status --------------------------------------------------------------- */
  PetscBool setupcalled; /* after MeshSetUp() the DM can no longer change */
};

/* MESHCARTESIAN CGNS I/O, defined in impls/cartesian/cartesiancgns.c */
FLUCA_INTERN PetscErrorCode MeshView_Cartesian_CGNS(Mesh, PetscViewer);
FLUCA_INTERN PetscErrorCode MeshLoad_Cartesian_CGNS(Mesh, PetscViewer);

/* Immersed boundary, defined in interface/meshib.c */
FLUCA_INTERN PetscErrorCode MeshIBGetLocalIndex_Internal(Mesh, const MeshIBLocation *, PetscInt, PetscInt, PetscInt, PetscInt *);
FLUCA_INTERN PetscErrorCode MeshIBClassify_Internal(Mesh, const MeshIBLocation *, PetscInt, PetscInt, PetscInt, MeshIBPointType *);
FLUCA_INTERN PetscErrorCode MeshIBDestroy_Internal(Mesh);
FLUCA_EXTERN PetscErrorCode MeshIBIsOnGrid_Internal(Mesh, DMStagStencilLocation, PetscInt, PetscInt, PetscBool *);
FLUCA_EXTERN PetscErrorCode MeshIBGetLevelSet_Internal(Mesh, DMStagStencilLocation, PetscInt, PetscInt, PetscInt, PetscReal *);
FLUCA_EXTERN PetscErrorCode MeshIBGetBodyId_Internal(Mesh, DMStagStencilLocation, PetscInt, PetscInt, PetscInt, PetscInt *);
FLUCA_EXTERN PetscErrorCode MeshIBGetPointCoordinate_Internal(Mesh, DMStagStencilLocation, PetscInt, PetscInt, PetscInt, PetscReal[]);
FLUCA_EXTERN PetscErrorCode MeshIBGetGhost_Internal(Mesh, PetscInt, PetscInt, PetscInt, const MeshIBGhost **);
FLUCA_EXTERN PetscErrorCode MeshIBGetNumGhosts_Internal(Mesh, PetscInt *);
FLUCA_EXTERN PetscErrorCode MeshIBGetGhosts_Internal(Mesh, const MeshIBGhost **);
FLUCA_EXTERN PetscErrorCode MeshIBEvaluateBodyVelocity_Internal(Mesh, PetscInt, PetscReal, const PetscReal[], PetscBool, PetscScalar[]);

/* MESHCARTESIAN immersed boundary setup, defined in impls/cartesian/cartesianib.c */
FLUCA_INTERN PetscErrorCode MeshIBCreatePhiDM_Cartesian(Mesh);
FLUCA_INTERN PetscErrorCode MeshSetUpIB_Cartesian(Mesh);
