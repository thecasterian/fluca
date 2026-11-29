#include <fluca/private/flucafdimpl.h>

PetscErrorCode FlucaFDSetMesh(FlucaFD fd, Mesh mesh)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscValidHeaderSpecific(mesh, MESH_CLASSID, 2);
  PetscCheckSameComm(fd, 1, mesh, 2);
  PetscCheck(!fd->setupcalled, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Cannot change the mesh after FlucaFDSetUp()");
  PetscCall(PetscObjectReference((PetscObject)mesh));
  PetscCall(MeshDestroy(&fd->mesh));
  fd->mesh = mesh;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDGetMesh(FlucaFD fd, Mesh *mesh)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscAssertPointer(mesh, 2);
  *mesh = fd->mesh;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSetInputLocation(FlucaFD fd, DMStagStencilLocation loc, PetscInt c)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscCall(FlucaFDValidateStencilLocation_Internal(loc));
  PetscCheck(c >= 0 && c < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Input component %" PetscInt_FMT " out of range [0, %d)", c, FLUCAFD_MAX_COMPONENT);
  fd->input_loc = loc;
  fd->input_c   = c;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSetOutputLocation(FlucaFD fd, DMStagStencilLocation loc, PetscInt c)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscCall(FlucaFDValidateStencilLocation_Internal(loc));
  PetscCheck(c >= 0 && c < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Output component %" PetscInt_FMT " out of range [0, %d)", c, FLUCAFD_MAX_COMPONENT);
  fd->output_loc = loc;
  fd->output_c   = c;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSetBoundaryConditions(FlucaFD fd, PetscInt component, const FlucaFDBoundaryCondition bcs[])
{
  DM       dm;
  PetscInt dim, nb, f, c, g;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscAssertPointer(bcs, 3);

  PetscCheck(component >= 0 && component < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "component %" PetscInt_FMT " out of range [0, %d)", component, FLUCAFD_MAX_COMPONENT);
  PetscCheck(fd->mesh, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Mesh not set. Call FlucaFDSetMesh() first");
  PetscCall(MeshGetDM(fd->mesh, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  nb = 2 * dim;
  for (f = 0; f < nb; ++f) {
    FlucaFD op = bcs[f].op;

    if (!op) continue;
    PetscValidHeaderSpecific(op, FLUCAFD_CLASSID, 3);
    PetscCheck(op != fd, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "A FlucaFD cannot be its own boundary value operator");
    PetscCheck(op->mesh == fd->mesh, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_INCOMP, "A boundary value operator must be on the same Mesh as its host");
    PetscCheck(bcs[f].type == FLUCAFD_BC_DIRICHLET || bcs[f].type == FLUCAFD_BC_NEUMANN, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "A boundary value operator needs a Dirichlet or Neumann condition");
    PetscCheck(bcs[f].value == 0. && !bcs[f].fn && !bcs[f].fn_dot, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "A boundary value operator excludes value, fn and fn_dot");
    for (c = 0; c < FLUCAFD_MAX_COMPONENT; ++c)
      for (g = 0; g < 2 * FLUCAFD_MAX_DIM; ++g) PetscCheck(!op->bcs[c][g].op, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "A boundary value operator may not have boundary value operators itself");
  }
  /* Reference only after every face has passed, so that a failed check leaves no reference behind */
  for (f = 0; f < nb; ++f)
    if (bcs[f].op) PetscCall(PetscObjectReference((PetscObject)bcs[f].op));
  for (f = 0; f < nb; ++f) PetscCall(FlucaFDDestroy(&fd->bcs[component][f].op));
  PetscCall(PetscArraycpy(fd->bcs[component], bcs, nb));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDGetBoundaryConditions(FlucaFD fd, PetscInt component, FlucaFDBoundaryCondition bcs[])
{
  DM       dm;
  PetscInt dim, nb;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscAssertPointer(bcs, 3);

  PetscCheck(component >= 0 && component < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "component %" PetscInt_FMT " out of range [0, %d)", component, FLUCAFD_MAX_COMPONENT);
  PetscCheck(fd->mesh, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Mesh not set. Call FlucaFDSetMesh() first");
  PetscCall(MeshGetDM(fd->mesh, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  nb = 2 * dim;
  PetscCall(PetscArraycpy(bcs, fd->bcs[component], nb));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSetFromOptions(FlucaFD fd)
{
  const char       *default_type;
  char              type[256];
  char              opt[PETSC_MAX_OPTION_NAME];
  char              text[PETSC_MAX_PATH_LEN];
  PetscBool         flg;
  DM                dm;
  PetscInt          dim, d, comp;
  DMBoundaryType    bt[3];
  const char *const boundary_names[] = {"left", "right", "down", "up", "back", "front"};

  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  if (!((PetscObject)fd)->type_name) default_type = FLUCAFDDERIVATIVE;
  else default_type = ((PetscObject)fd)->type_name;
  PetscCall(FlucaFDRegisterAll());

  PetscObjectOptionsBegin((PetscObject)fd);
  PetscCall(PetscOptionsFList("-flucafd_type", "Finite difference discretization", "FlucaFDSetType", FlucaFDList, default_type, type, sizeof(type), &flg));
  if (flg) PetscCall(FlucaFDSetType(fd, type));
  else if (!((PetscObject)fd)->type_name) PetscCall(FlucaFDSetType(fd, default_type));
  PetscCall(PetscOptionsEnum("-flucafd_input_loc", "Input stencil location", "FlucaFDSetInputLocation", DMStagStencilLocations, (PetscEnum)fd->input_loc, (PetscEnum *)&fd->input_loc, NULL));
  PetscCall(PetscOptionsInt("-flucafd_input_c", "Input component", "FlucaFDSetInputLocation", fd->input_c, &fd->input_c, NULL));
  PetscCheck(fd->input_c >= 0 && fd->input_c < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Input component %" PetscInt_FMT " out of range [0, %d)", fd->input_c, FLUCAFD_MAX_COMPONENT);
  PetscCall(PetscOptionsEnum("-flucafd_output_loc", "Output stencil location", "FlucaFDSetOutputLocation", DMStagStencilLocations, (PetscEnum)fd->output_loc, (PetscEnum *)&fd->output_loc, NULL));
  PetscCall(PetscOptionsInt("-flucafd_output_c", "Output component", "FlucaFDSetOutputLocation", fd->output_c, &fd->output_c, NULL));
  PetscCheck(fd->output_c >= 0 && fd->output_c < FLUCAFD_MAX_COMPONENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Output component %" PetscInt_FMT " out of range [0, %d)", fd->output_c, FLUCAFD_MAX_COMPONENT);
  PetscCheck(fd->mesh, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Mesh not set. Call FlucaFDSetMesh() first");
  PetscCall(MeshGetDM(fd->mesh, &dm));
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]));
  /* Per-component BC type option: -flucafd_<c>_<boundary>_bc_type (only for this operator's input_c) */
  for (d = 0; d < 2 * dim; ++d) {
    if (bt[d / 2] == DM_BOUNDARY_PERIODIC) continue;
    comp = fd->input_c;
    PetscCall(PetscSNPrintf(opt, PETSC_MAX_OPTION_NAME, "-flucafd_%" PetscInt_FMT "_%s_bc_type", comp, boundary_names[d]));
    PetscCall(PetscSNPrintf(text, PETSC_MAX_PATH_LEN, "BC type on the %s boundary for component %" PetscInt_FMT, boundary_names[d], comp));
    PetscCall(PetscOptionsEnum(opt, text, "FlucaFDSetBoundaryConditions", FlucaFDBoundaryConditionTypes, (PetscEnum)fd->bcs[comp][d].type, (PetscEnum *)&fd->bcs[comp][d].type, NULL));
    PetscCheck(!fd->bcs[comp][d].op || fd->bcs[comp][d].type == FLUCAFD_BC_DIRICHLET || fd->bcs[comp][d].type == FLUCAFD_BC_NEUMANN, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONG, "%s: a boundary value operator needs a Dirichlet or Neumann condition", opt);
  }
  PetscTryTypeMethod(fd, setfromoptions, PetscOptionsObject);
  /* Process any options handlers added with PetscObjectAddOptionsHandler() */
  PetscCall(PetscObjectProcessOptionsHandlers((PetscObject)fd, PetscOptionsObject));
  PetscOptionsEnd();

  /* Validate stencil locations after options parsing */
  PetscCall(FlucaFDValidateStencilLocation_Internal(fd->input_loc));
  PetscCall(FlucaFDValidateStencilLocation_Internal(fd->output_loc));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSetOptionsPrefix(FlucaFD fd, const char prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscCall(PetscObjectSetOptionsPrefix((PetscObject)fd, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDAppendOptionsPrefix(FlucaFD fd, const char prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscCall(PetscObjectAppendOptionsPrefix((PetscObject)fd, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDGetOptionsPrefix(FlucaFD fd, const char *prefix[])
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(fd, FLUCAFD_CLASSID, 1);
  PetscCall(PetscObjectGetOptionsPrefix((PetscObject)fd, prefix));
  PetscFunctionReturn(PETSC_SUCCESS);
}
