#include <fluca/private/flucafdimpl.h>
#include <petscdmda.h>

FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterSuperbee_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterMinmod_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterMC_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterVanLeer_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterVanAlbada_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterBarthJesperson_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterVenkatakrishnan_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterKoren_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterUpwind_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterSOU_Internal(PetscScalar);
FLUCA_INTERN PetscScalar FlucaFDSecondOrderTVDLimiterQUICK_Internal(PetscScalar);

PetscFunctionList FlucaFDLimiterList              = NULL;
PetscBool         FlucaFDLimiterRegisterAllCalled = PETSC_FALSE;

PetscErrorCode FlucaFDLimiterRegisterAll(void)
{
  PetscFunctionBegin;
  if (FlucaFDLimiterRegisterAllCalled) PetscFunctionReturn(PETSC_SUCCESS);
  FlucaFDLimiterRegisterAllCalled = PETSC_TRUE;
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "superbee", FlucaFDSecondOrderTVDLimiterSuperbee_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "minmod", FlucaFDSecondOrderTVDLimiterMinmod_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "mc", FlucaFDSecondOrderTVDLimiterMC_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "vanleer", FlucaFDSecondOrderTVDLimiterVanLeer_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "vanalbada", FlucaFDSecondOrderTVDLimiterVanAlbada_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "barthjesperson", FlucaFDSecondOrderTVDLimiterBarthJesperson_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "venkatakrishnan", FlucaFDSecondOrderTVDLimiterVenkatakrishnan_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "koren", FlucaFDSecondOrderTVDLimiterKoren_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "upwind", FlucaFDSecondOrderTVDLimiterUpwind_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "sou", FlucaFDSecondOrderTVDLimiterSOU_Internal));
  PetscCall(PetscFunctionListAdd(&FlucaFDLimiterList, "quick", FlucaFDSecondOrderTVDLimiterQUICK_Internal));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDSetFromOptions_SecondOrderTVD(FlucaFD fd, PetscOptionItems PetscOptionsObject)
{
  FlucaFD_SecondOrderTVD *tvd        = (FlucaFD_SecondOrderTVD *)fd->data;
  char                    lname[256] = "superbee";
  PetscBool               flg;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "FlucaFDSecondOrderTVD Options");
  PetscCall(PetscOptionsEnum("-flucafd_dir", "Direction", "FlucaFDSecondOrderTVDSetDirection", FlucaFDDirections, (PetscEnum)tvd->dir, (PetscEnum *)&tvd->dir, NULL));
  PetscCall(PetscOptionsFList("-flucafd_limiter", "Flux limiter type", "FlucaFDSecondOrderTVDSetLimiter", FlucaFDLimiterList, lname, lname, sizeof(lname), &flg));
  if (flg) PetscCall(FlucaFDSecondOrderTVDSetLimiter(fd, lname));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDSetUp_SecondOrderTVD(FlucaFD fd)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;
  DMStagStencilLocation   expected_output_loc;
  PetscInt                f;

  PetscFunctionBegin;
  /* The gradient of the limiter reads one component, so it cannot follow a value operator onto others */
  for (f = 0; f < 2 * FLUCAFD_MAX_DIM; ++f) PetscCheck(!fd->bcs[fd->input_c][f].op, PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "FLUCAFDSECONDORDERTVD does not support boundary value operators");

  /* Validate input/output locations */
  PetscCheck(fd->input_loc == DMSTAG_ELEMENT, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Input location must be DMSTAG_ELEMENT for TVD interpolation");

  switch (tvd->dir) {
  case FLUCAFD_X:
    expected_output_loc = DMSTAG_LEFT;
    break;
  case FLUCAFD_Y:
    expected_output_loc = DMSTAG_DOWN;
    break;
  case FLUCAFD_Z:
    expected_output_loc = DMSTAG_BACK;
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Invalid direction");
  }
  PetscCheck(fd->output_loc == expected_output_loc, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Output location must match direction (LEFT for X, DOWN for Y, BACK for Z)");

  /* Create internal gradient operator for dphi/dx (element -> face) */
  PetscCall(FlucaFDDerivativeCreate(fd->mesh, tvd->dir, 1, 1, fd->input_loc, fd->input_c, fd->output_loc, 0, &tvd->fd_grad));
  PetscCall(FlucaFDSetBoundaryConditions(tvd->fd_grad, fd->input_c, fd->bcs[fd->input_c]));
  PetscCall(FlucaFDSetUp(tvd->fd_grad));

  /*
    Pre-compute alpha coefficients for non-uniform grids
      alpha_plus[i]  = (x_{i-1/2} - x_{i-1}) / (x_i - x_{i-1})
      alpha_minus[i] = (x_i - x_{i-1/2}) / (x_i - x_{i-1})
    for face i-1/2
  */
  {
    const PetscScalar **arr_coord;
    PetscBool           periodic;
    PetscInt            gxs, gxm, gxe, i;

    arr_coord = fd->arr_coord[tvd->dir];
    periodic  = fd->periodic[tvd->dir];

    /* Local grid info */
    PetscCall(FlucaFDGetGhostCorners_Internal(fd, tvd->dir, PETSC_TRUE, &gxs, &gxm, &gxe));

    tvd->alpha_start = gxs;
    tvd->alpha_end   = gxs + gxm + gxe;
    PetscCall(PetscCalloc1(gxm + gxe, &tvd->alpha_plus));
    PetscCall(PetscCalloc1(gxm + gxe, &tvd->alpha_minus));
    tvd->alpha_plus_base  = tvd->alpha_plus;
    tvd->alpha_minus_base = tvd->alpha_minus;
    tvd->alpha_plus -= gxs;
    tvd->alpha_minus -= gxs;

    for (i = gxs; i < gxs + gxm + gxe; i++) {
      if ((i == 0 || i == fd->N[tvd->dir]) && !periodic) {
        tvd->alpha_plus[i]  = 0.5;
        tvd->alpha_minus[i] = 0.5;
      } else {
        PetscScalar x_face, x_left, x_right, dx;

        x_face  = arr_coord[i][fd->slot_coord_prev];
        x_left  = arr_coord[i - 1][fd->slot_coord_elem];
        x_right = arr_coord[i][fd->slot_coord_elem];
        dx      = x_right - x_left;
        if (PetscAbsScalar(dx) > 1e-14) {
          tvd->alpha_plus[i]  = (x_face - x_left) / dx;
          tvd->alpha_minus[i] = (x_right - x_face) / dx;
        } else {
          tvd->alpha_plus[i]  = 0.5;
          tvd->alpha_minus[i] = 0.5;
        }
      }
    }
  }

  /* Create term info: interpolation (deriv_order=0) with second-order accuracy */
  {
    FlucaFDTermLink term;

    PetscCall(FlucaFDTermLinkCreate_Internal(&term));
    term->deriv_order[tvd->dir] = 0;
    term->accu_order[tvd->dir]  = 2;
    term->input_loc             = fd->input_loc;
    term->input_c               = fd->input_c;
    PetscCall(FlucaFDTermLinkAppend_Internal(&fd->termlink, term));
  }

  PetscCheck(tvd->limiter, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Limiter not set. Use FlucaFDSecondOrderTVDSetLimiter() or -flucafd_limiter");
  if (tvd->limiter == FlucaFDSecondOrderTVDLimiterUpwind_Internal //
      || tvd->limiter == FlucaFDSecondOrderTVDLimiterSOU_Internal //
      || tvd->limiter == FlucaFDSecondOrderTVDLimiterQUICK_Internal)
    PetscCall(PetscInfo(fd, "Selected limiter is not second-order TVD\n"));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDGetStencilRaw_SecondOrderTVD(FlucaFD fd, PetscInt i, PetscInt j, PetscInt k, PetscBool pattern, PetscInt *npoints, FlucaFDStencilPoint points[])
{
  FlucaFD_SecondOrderTVD *tvd     = (FlucaFD_SecondOrderTVD *)fd->data;
  const void             *arr_mf  = (fd->dim == 1) ? (const void *)tvd->arr_mf_1d : (fd->dim == 2) ? (const void *)tvd->arr_mf_2d : (const void *)tvd->arr_mf_3d;
  const void             *arr_phi = (fd->dim == 1) ? (const void *)tvd->arr_phi_1d : (fd->dim == 2) ? (const void *)tvd->arr_phi_2d : (const void *)tvd->arr_phi_3d;
  PetscInt                idx;

  PetscFunctionBegin;
  switch (tvd->dir) {
  case FLUCAFD_X:
    idx = i;
    break;
  case FLUCAFD_Y:
    idx = j;
    break;
  case FLUCAFD_Z:
    idx = k;
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Invalid direction");
  }
  PetscCheck(tvd->alpha_start <= idx && idx < tvd->alpha_end, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_OUTOFRANGE, "Face index out of range");

  /* Always emit TVD refs; the resolver falls back to plain averaging when the
     upstream face is out of domain (matching old vel-dependent boundary logic). */
  *npoints                       = 2;
  points[0].type                 = FLUCAFD_STENCIL_GRID;
  points[0].loc                  = fd->input_loc;
  points[0].i                    = (tvd->dir == FLUCAFD_X) ? i - 1 : i;
  points[0].j                    = (tvd->dir == FLUCAFD_Y) ? j - 1 : j;
  points[0].k                    = (tvd->dir == FLUCAFD_Z) ? k - 1 : k;
  points[0].c                    = fd->input_c;
  points[0].boundary_face        = 0;
  points[0].src                  = NULL;
  points[0].v                    = 0.5;
  points[0].nscales              = 0;
  points[0].ntvds                = 1;
  points[0].tvds[0].role         = FLUCAFD_TVD_PREV;
  points[0].tvds[0].i            = i;
  points[0].tvds[0].j            = j;
  points[0].tvds[0].k            = k;
  points[0].tvds[0].dir          = tvd->dir;
  points[0].tvds[0].N_dir        = fd->N[tvd->dir];
  points[0].tvds[0].periodic_dir = fd->periodic[tvd->dir];
  points[0].tvds[0].limiter      = tvd->limiter;
  points[0].tvds[0].alpha_plus   = tvd->alpha_plus;
  points[0].tvds[0].alpha_minus  = tvd->alpha_minus;
  points[0].tvds[0].arr_mf       = arr_mf;
  points[0].tvds[0].arr_phi      = arr_phi;
  points[0].tvds[0].fd_grad      = tvd->fd_grad;

  points[1].type                 = FLUCAFD_STENCIL_GRID;
  points[1].loc                  = fd->input_loc;
  points[1].i                    = i;
  points[1].j                    = j;
  points[1].k                    = k;
  points[1].c                    = fd->input_c;
  points[1].boundary_face        = 0;
  points[1].src                  = NULL;
  points[1].v                    = 0.5;
  points[1].nscales              = 0;
  points[1].ntvds                = 1;
  points[1].tvds[0].role         = FLUCAFD_TVD_NEXT;
  points[1].tvds[0].i            = i;
  points[1].tvds[0].j            = j;
  points[1].tvds[0].k            = k;
  points[1].tvds[0].dir          = tvd->dir;
  points[1].tvds[0].N_dir        = fd->N[tvd->dir];
  points[1].tvds[0].periodic_dir = fd->periodic[tvd->dir];
  points[1].tvds[0].limiter      = tvd->limiter;
  points[1].tvds[0].alpha_plus   = tvd->alpha_plus;
  points[1].tvds[0].alpha_minus  = tvd->alpha_minus;
  points[1].tvds[0].arr_mf       = arr_mf;
  points[1].tvds[0].arr_phi      = arr_phi;
  points[1].tvds[0].fd_grad      = tvd->fd_grad;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDDestroy_SecondOrderTVD(FlucaFD fd)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;

  PetscFunctionBegin;
  PetscCall(FlucaFDDestroy(&tvd->fd_grad));

  PetscCall(PetscFree(tvd->alpha_plus_base));
  PetscCall(PetscFree(tvd->alpha_minus_base));

  if (tvd->mf_dm) {
    switch (fd->dim) {
    case 1:
      PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_1d));
      break;
    case 2:
      PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_2d));
      break;
    case 3:
      PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_3d));
      break;
    default:
      break;
    }
    PetscCall(VecScatterDestroy(&tvd->mf_scatter));
    PetscCall(VecDestroy(&tvd->mf_local));
    PetscCall(DMDestroy(&tvd->mf_da));
    PetscCall(DMDestroy(&tvd->mf_dm));
  }

  if (tvd->phi_dm) {
    switch (fd->dim) {
    case 1:
      PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_1d));
      break;
    case 2:
      PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_2d));
      break;
    case 3:
      PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_3d));
      break;
    default:
      break;
    }
    PetscCall(VecScatterDestroy(&tvd->phi_scatter));
    PetscCall(VecDestroy(&tvd->phi_local));
    PetscCall(DMDestroy(&tvd->phi_da));
    PetscCall(DMDestroy(&tvd->phi_dm));
  }

  PetscCall(PetscFree(fd->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FlucaFDView_SecondOrderTVD(FlucaFD fd, PetscViewer viewer)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;
  PetscBool               isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Direction: %s\n", FlucaFDDirections[tvd->dir]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Mass flux component: %" PetscInt_FMT "\n", tvd->mf_c));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDCreate_SecondOrderTVD(FlucaFD fd)
{
  FlucaFD_SecondOrderTVD *tvd;

  PetscFunctionBegin;
  PetscCall(PetscNew(&tvd));
  tvd->dir              = FLUCAFD_X;
  tvd->limiter          = FlucaFDSecondOrderTVDLimiterSuperbee_Internal;
  tvd->alpha_start      = 0;
  tvd->alpha_end        = 0;
  tvd->alpha_plus       = NULL;
  tvd->alpha_minus      = NULL;
  tvd->alpha_plus_base  = NULL;
  tvd->alpha_minus_base = NULL;
  tvd->mf_c             = 0;
  tvd->mf_dm            = NULL;
  tvd->mf_da            = NULL;
  tvd->mf_local         = NULL;
  tvd->mf_scatter       = NULL;
  tvd->arr_mf_1d        = NULL;
  tvd->arr_mf_2d        = NULL;
  tvd->arr_mf_3d        = NULL;
  tvd->phi_dm           = NULL;
  tvd->phi_da           = NULL;
  tvd->phi_local        = NULL;
  tvd->phi_scatter      = NULL;
  tvd->arr_phi_1d       = NULL;
  tvd->arr_phi_2d       = NULL;
  tvd->arr_phi_3d       = NULL;
  tvd->fd_grad          = NULL;

  fd->data                = (void *)tvd;
  fd->ops->setfromoptions = FlucaFDSetFromOptions_SecondOrderTVD;
  fd->ops->setup          = FlucaFDSetUp_SecondOrderTVD;
  fd->ops->getstencilraw  = FlucaFDGetStencilRaw_SecondOrderTVD;
  fd->ops->destroy        = FlucaFDDestroy_SecondOrderTVD;
  fd->ops->view           = FlucaFDView_SecondOrderTVD;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSecondOrderTVDCreate(Mesh mesh, FlucaFDDirection dir, PetscInt input_c, PetscInt output_c, FlucaFD *fd)
{
  DMStagStencilLocation output_loc;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(mesh, MESH_CLASSID, 1);
  PetscAssertPointer(fd, 5);

  switch (dir) {
  case FLUCAFD_X:
    output_loc = DMSTAG_LEFT;
    break;
  case FLUCAFD_Y:
    output_loc = DMSTAG_DOWN;
    break;
  case FLUCAFD_Z:
    output_loc = DMSTAG_BACK;
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)mesh), PETSC_ERR_ARG_OUTOFRANGE, "Invalid direction");
  }

  PetscCall(FlucaFDCreate(PetscObjectComm((PetscObject)mesh), fd));
  PetscCall(FlucaFDSetType(*fd, FLUCAFDSECONDORDERTVD));
  PetscCall(FlucaFDSetMesh(*fd, mesh));
  PetscCall(FlucaFDSetInputLocation(*fd, DMSTAG_ELEMENT, input_c));
  PetscCall(FlucaFDSetOutputLocation(*fd, output_loc, output_c));
  PetscCall(FlucaFDSecondOrderTVDSetDirection(*fd, dir));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSecondOrderTVDSetDirection(FlucaFD fd, FlucaFDDirection dir)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDSECONDORDERTVD);
  tvd->dir = dir;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSecondOrderTVDSetLimiter(FlucaFD fd, const char *name)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;
  FlucaFDLimiterFn       *func;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDSECONDORDERTVD);
  PetscCall(PetscFunctionListFind(FlucaFDLimiterList, name, &func));
  PetscCheck(func, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_UNKNOWN_TYPE, "Unknown limiter type: %s", name);
  tvd->limiter = func;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSecondOrderTVDSetMassFlux(FlucaFD fd, Vec mass_flux, PetscInt mf_c)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;
  DM                      mf_dm;
  PetscBool               isstag;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDSECONDORDERTVD);
  PetscValidHeaderSpecific(mass_flux, VEC_CLASSID, 2);
  PetscCall(VecGetDM(mass_flux, &mf_dm));
  PetscCall(PetscObjectTypeCompare((PetscObject)mf_dm, DMSTAG, &isstag));
  PetscCheck(isstag, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Vector is not on DMStag");

  /* Recreate scatter if DM or component changed */
  if (fd->setupcalled && (mf_dm != tvd->mf_dm || mf_c != tvd->mf_c)) {
    if (tvd->mf_dm) {
      switch (fd->dim) {
      case 1:
        PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_1d));
        break;
      case 2:
        PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_2d));
        break;
      case 3:
        PetscCall(DMDAVecRestoreArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_3d));
        break;
      default:
        break;
      }
    }
    PetscCall(VecScatterDestroy(&tvd->mf_scatter));
    PetscCall(VecDestroy(&tvd->mf_local));
    PetscCall(DMDestroy(&tvd->mf_da));
    PetscCall(DMDestroy(&tvd->mf_dm));
  }

  tvd->mf_c = mf_c;
  if (!tvd->mf_dm) {
    tvd->mf_dm = mf_dm;
    PetscCall(PetscObjectReference((PetscObject)tvd->mf_dm));
    PetscCall(FlucaFDCreateDMStagToDAScatter_Internal(tvd->mf_dm, fd->dim, fd->output_loc, mf_c, mass_flux, &tvd->mf_da, &tvd->mf_local, &tvd->mf_scatter));

    /* Get array views on local DMDA vector (kept until destroy) */
    switch (fd->dim) {
    case 1:
      PetscCall(DMDAVecGetArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_1d));
      break;
    case 2:
      PetscCall(DMDAVecGetArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_2d));
      break;
    case 3:
      PetscCall(DMDAVecGetArrayRead(tvd->mf_da, tvd->mf_local, &tvd->arr_mf_3d));
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported dim");
    }
  }
  /* Scatter only the needed face mass flux component from global to local */
  PetscCall(VecScatterBegin(tvd->mf_scatter, mass_flux, tvd->mf_local, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(tvd->mf_scatter, mass_flux, tvd->mf_local, INSERT_VALUES, SCATTER_FORWARD));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode FlucaFDSecondOrderTVDSetCurrentSolution(FlucaFD fd, Vec phi)
{
  FlucaFD_SecondOrderTVD *tvd = (FlucaFD_SecondOrderTVD *)fd->data;
  DM                      phi_dm;
  PetscBool               isstag;

  PetscFunctionBegin;
  PetscValidHeaderSpecificType(fd, FLUCAFD_CLASSID, 1, FLUCAFDSECONDORDERTVD);
  PetscValidHeaderSpecific(phi, VEC_CLASSID, 2);
  PetscCall(VecGetDM(phi, &phi_dm));
  PetscCall(PetscObjectTypeCompare((PetscObject)phi_dm, DMSTAG, &isstag));
  PetscCheck(isstag, PetscObjectComm((PetscObject)fd), PETSC_ERR_ARG_WRONGSTATE, "Vector is not on DMStag");

  /* Recreate scatter if DM changed */
  if (fd->setupcalled && phi_dm != tvd->phi_dm) {
    if (tvd->phi_dm) {
      switch (fd->dim) {
      case 1:
        PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_1d));
        break;
      case 2:
        PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_2d));
        break;
      case 3:
        PetscCall(DMDAVecRestoreArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_3d));
        break;
      default:
        break;
      }
    }
    PetscCall(VecScatterDestroy(&tvd->phi_scatter));
    PetscCall(VecDestroy(&tvd->phi_local));
    PetscCall(DMDestroy(&tvd->phi_da));
    PetscCall(DMDestroy(&tvd->phi_dm));
  }

  if (!tvd->phi_dm) {
    tvd->phi_dm = phi_dm;
    PetscCall(PetscObjectReference((PetscObject)tvd->phi_dm));
    PetscCall(FlucaFDCreateDMStagToDAScatter_Internal(tvd->phi_dm, fd->dim, fd->input_loc, fd->input_c, phi, &tvd->phi_da, &tvd->phi_local, &tvd->phi_scatter));

    /* Get array views on local DMDA vector (kept until destroy) */
    switch (fd->dim) {
    case 1:
      PetscCall(DMDAVecGetArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_1d));
      break;
    case 2:
      PetscCall(DMDAVecGetArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_2d));
      break;
    case 3:
      PetscCall(DMDAVecGetArrayRead(tvd->phi_da, tvd->phi_local, &tvd->arr_phi_3d));
      break;
    default:
      SETERRQ(PetscObjectComm((PetscObject)fd), PETSC_ERR_SUP, "Unsupported dim");
    }
  }
  /* Scatter only the needed element component from global to local */
  PetscCall(VecScatterBegin(tvd->phi_scatter, phi, tvd->phi_local, INSERT_VALUES, SCATTER_FORWARD));
  PetscCall(VecScatterEnd(tvd->phi_scatter, phi, tvd->phi_local, INSERT_VALUES, SCATTER_FORWARD));
  PetscFunctionReturn(PETSC_SUCCESS);
}
