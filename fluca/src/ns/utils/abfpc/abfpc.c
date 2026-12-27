#include <petsc/private/pcimpl.h>
#include <flucans.h>

const char *const PCABFAinvTypes[] = {"ID", "DIAG", "ROWSUM", "PCABFAinvType", "", NULL};

typedef struct {
  IS            isv; /* velocity entries, when given by PCABFSetFieldIS() */
  IS            isV; /* face-normal velocity entries */
  IS            isp; /* pressure entries */
  PCABFAinvType schurainv;
  PCABFAinvType upperainv;

  KSP kspA;
  KSP kspS;

  Mat A;    /* momentum equation operator */
  Mat negT; /* negative face-normal velocity interpolation operator */
  Mat G;    /* pressure gradient operator */
  Mat D;    /* face-normal velocity divergence operator */
  Mat negR; /* Rhie-Chow interpolation correction operator */
  Mat S;    /* approximate Schur complement */
  Mat Ev;   /* velocity extension on the full system, when given by PCABFSetVelocityExtension() */
  Mat Evv;  /* its velocity-velocity block */

  MatNullSpace nullspace;

  Vec Adiag;
  Vec vstar;
  Vec Vstar;
  Vec Srhs;
  Vec invA2Gp;
  Vec invA2Gpf; /* the A2 inverse applied to G p, before the extension */
  Vec negRp;
} PC_ABF;

static PetscErrorCode PCABFCreateKSP_Private(PC pc, const char prefix[], KSP *ksp)
{
  KSP  k;
  char kprefix[256];

  PetscFunctionBegin;
  PetscCall(KSPCreate(PetscObjectComm((PetscObject)pc), &k));
  PetscCall(PetscObjectIncrementTabLevel((PetscObject)k, (PetscObject)pc, 1));
  PetscCall(PetscObjectSetOptions((PetscObject)k, ((PetscObject)pc)->options));
  PetscCall(PetscSNPrintf(kprefix, sizeof(kprefix), "%s%s", ((PetscObject)pc)->prefix ? ((PetscObject)pc)->prefix : "", prefix));
  PetscCall(KSPSetOptionsPrefix(k, kprefix));
  *ksp = k;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The velocity, face-normal velocity and pressure entries given by PCABFSetFieldIS() */
static PetscErrorCode PCABFGetFieldISs_Private(PC pc, IS *isv, IS *isV, IS *isp)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  PetscCheck(abf->isv, PetscObjectComm((PetscObject)pc), PETSC_ERR_ARG_WRONGSTATE, "Must call PCABFSetFieldIS() before using PCABF");
  *isv = abf->isv;
  *isV = abf->isV;
  *isp = abf->isp;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCApply_ABF(PC pc, Vec b, Vec x)
{
  PC_ABF *abf = (PC_ABF *)pc->data;
  IS      isv, isV, isp;
  Vec     momrhs, interprhs, contrhs, v, V, p, invA2fGp;

  PetscFunctionBegin;
  PetscCall(PCABFGetFieldISs_Private(pc, &isv, &isV, &isp));
  PetscCall(VecGetSubVector(b, isv, &momrhs));
  PetscCall(VecGetSubVector(b, isV, &interprhs));
  PetscCall(VecGetSubVector(b, isp, &contrhs));
  PetscCall(VecGetSubVector(x, isv, &v));
  PetscCall(VecGetSubVector(x, isV, &V));
  PetscCall(VecGetSubVector(x, isp, &p));

  if (!abf->vstar) PetscCall(MatCreateVecs(abf->A, &abf->vstar, NULL));
  if (!abf->Vstar) PetscCall(MatCreateVecs(abf->negT, NULL, &abf->Vstar));
  if (!abf->Srhs) PetscCall(MatCreateVecs(abf->S, NULL, &abf->Srhs));
  if (!abf->invA2Gp) PetscCall(MatCreateVecs(abf->A, &abf->invA2Gp, NULL));
  if (abf->Evv && !abf->invA2Gpf) PetscCall(MatCreateVecs(abf->A, &abf->invA2Gpf, NULL));

  /* Stage 1: solve the lower triangular matrix */
  PetscCall(KSPSolve(abf->kspA, momrhs, abf->vstar));
  PetscCall(MatMult(abf->negT, abf->vstar, abf->Vstar));
  PetscCall(VecAYPX(abf->Vstar, -1., interprhs));
  PetscCall(MatMult(abf->D, abf->Vstar, abf->Srhs));
  PetscCall(VecAYPX(abf->Srhs, -1., contrhs));
  PetscCall(KSPSolve(abf->kspS, abf->Srhs, p));

  /* Stage 2: solve the upper triangular matrix; with the extension, A2^-1 = Ev A2f^-1 */
  invA2fGp = abf->Evv ? abf->invA2Gpf : abf->invA2Gp;
  PetscCall(MatMult(abf->G, p, invA2fGp));
  switch (abf->upperainv) {
  case PC_ABF_AINV_ID:
    break;
  case PC_ABF_AINV_DIAG:
  case PC_ABF_AINV_ROWSUM:
    if (!abf->Adiag) PetscCall(MatCreateVecs(abf->A, &abf->Adiag, NULL));
    if (abf->upperainv == PC_ABF_AINV_DIAG) PetscCall(MatGetDiagonal(abf->A, abf->Adiag));
    else PetscCall(MatGetRowSum(abf->A, abf->Adiag));
    PetscCall(VecReciprocal(abf->Adiag));
    PetscCall(VecPointwiseMult(invA2fGp, abf->Adiag, invA2fGp));
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Unsupported Ainv type");
  }
  if (abf->Evv) PetscCall(MatMult(abf->Evv, invA2fGp, abf->invA2Gp));
  PetscCall(VecWAXPY(v, -1., abf->invA2Gp, abf->vstar));
  PetscCall(MatMultAdd(abf->negT, abf->invA2Gp, abf->Vstar, V));
  if (abf->negR) {
    if (!abf->negRp) PetscCall(MatCreateVecs(abf->negR, NULL, &abf->negRp));
    PetscCall(MatMult(abf->negR, p, abf->negRp));
    PetscCall(VecAXPY(V, -1., abf->negRp));
  }

  PetscCall(VecRestoreSubVector(b, isv, &momrhs));
  PetscCall(VecRestoreSubVector(b, isV, &interprhs));
  PetscCall(VecRestoreSubVector(b, isp, &contrhs));
  PetscCall(VecRestoreSubVector(x, isv, &v));
  PetscCall(VecRestoreSubVector(x, isV, &V));
  PetscCall(VecRestoreSubVector(x, isp, &p));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetUp_ABF(PC pc)
{
  PC_ABF      *abf = (PC_ABF *)pc->data;
  IS           isv, isV, isp;
  Mat          Gdup, EvG, tmp, C;
  MatNullSpace nullspace;
  PetscReal    Cnorm;

  PetscFunctionBegin;
  PetscCall(MatDestroy(&abf->A));
  PetscCall(MatDestroy(&abf->negT));
  PetscCall(MatDestroy(&abf->G));
  PetscCall(MatDestroy(&abf->D));
  PetscCall(MatDestroy(&abf->negR));
  PetscCall(MatDestroy(&abf->S));
  PetscCall(MatDestroy(&abf->Evv));
  PetscCall(MatNullSpaceDestroy(&abf->nullspace));
  PetscCall(VecDestroy(&abf->Adiag));
  PetscCall(VecDestroy(&abf->vstar));
  PetscCall(VecDestroy(&abf->Vstar));
  PetscCall(VecDestroy(&abf->Srhs));
  PetscCall(VecDestroy(&abf->invA2Gp));
  PetscCall(VecDestroy(&abf->invA2Gpf));
  PetscCall(VecDestroy(&abf->negRp));

  PetscCall(PCABFGetFieldISs_Private(pc, &isv, &isV, &isp));
  PetscCall(MatCreateSubMatrix(pc->mat, isv, isv, MAT_INITIAL_MATRIX, &abf->A));
  /* The Jacobian pattern holds explicit zeros (e.g. convection while U = 0) that give ILU zero pivots */
  PetscCall(MatEliminateZeros(abf->A, PETSC_FALSE));
  PetscCall(MatCreateSubMatrix(pc->mat, isV, isv, MAT_INITIAL_MATRIX, &abf->negT));
  PetscCall(MatCreateSubMatrix(pc->mat, isv, isp, MAT_INITIAL_MATRIX, &abf->G));
  PetscCall(MatCreateSubMatrix(pc->mat, isp, isV, MAT_INITIAL_MATRIX, &abf->D));
  PetscCall(MatCreateSubMatrix(pc->mat, isV, isp, MAT_INITIAL_MATRIX, &abf->negR));
  if (abf->Ev) PetscCall(MatCreateSubMatrix(abf->Ev, isv, isv, MAT_INITIAL_MATRIX, &abf->Evv));

  /* S = C + D ((-T) A^-1 G - (-R)), with A^-1 = Ev A1f^-1 when the extension is given */
  switch (abf->schurainv) {
  case PC_ABF_AINV_ID:
    if (abf->Evv) {
      PetscCall(MatMatMult(abf->Evv, abf->G, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &EvG));
      PetscCall(MatMatMult(abf->negT, EvG, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &tmp));
      PetscCall(MatDestroy(&EvG));
    } else PetscCall(MatMatMult(abf->negT, abf->G, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &tmp));
    break;
  case PC_ABF_AINV_DIAG:
  case PC_ABF_AINV_ROWSUM:
    if (!abf->Adiag) PetscCall(MatCreateVecs(abf->A, &abf->Adiag, NULL));
    if (abf->schurainv == PC_ABF_AINV_DIAG) PetscCall(MatGetDiagonal(abf->A, abf->Adiag));
    else PetscCall(MatGetRowSum(abf->A, abf->Adiag));
    PetscCall(VecReciprocal(abf->Adiag));
    PetscCall(MatDuplicate(abf->G, MAT_COPY_VALUES, &Gdup));
    PetscCall(MatDiagonalScale(Gdup, abf->Adiag, NULL));
    if (abf->Evv) {
      PetscCall(MatMatMult(abf->Evv, Gdup, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &EvG));
      PetscCall(MatMatMult(abf->negT, EvG, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &tmp));
      PetscCall(MatDestroy(&EvG));
    } else PetscCall(MatMatMult(abf->negT, Gdup, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &tmp));
    PetscCall(MatDestroy(&Gdup));
    break;
  default:
    SETERRQ(PetscObjectComm((PetscObject)pc), PETSC_ERR_SUP, "Unsupported Ainv type");
  }
  if (abf->negR) PetscCall(MatAXPY(tmp, -1., abf->negR, DIFFERENT_NONZERO_PATTERN));
  PetscCall(MatMatMult(abf->D, tmp, MAT_INITIAL_MATRIX, PETSC_DETERMINE, &abf->S));
  /* The pressure-pressure block is empty without bodies; ghost and solid pressure rows and a pin fill it */
  PetscCall(MatCreateSubMatrix(pc->mat, isp, isp, MAT_INITIAL_MATRIX, &C));
  PetscCall(MatNorm(C, NORM_FROBENIUS, &Cnorm));
  if (Cnorm > 0.) PetscCall(MatAXPY(abf->S, 1., C, DIFFERENT_NONZERO_PATTERN));
  PetscCall(MatDestroy(&C));
  /* S inherits the explicit zeros of the Jacobian blocks, which give ILU zero pivots */
  PetscCall(MatEliminateZeros(abf->S, PETSC_FALSE));
  PetscCall(MatDestroy(&tmp));

  PetscCall(MatGetNullSpace(pc->mat, &nullspace));
  if (nullspace) {
    PetscCall(MatNullSpaceCreate(PetscObjectComm((PetscObject)pc->mat), PETSC_TRUE, 0, NULL, &abf->nullspace));
    PetscCall(MatSetNullSpace(abf->S, abf->nullspace));
  }

  PetscCall(KSPSetOperators(abf->kspA, abf->A, abf->A));
  PetscCall(KSPSetOperators(abf->kspS, abf->S, abf->S));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCReset_ABF(PC pc)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  PetscCall(KSPDestroy(&abf->kspA));
  PetscCall(KSPDestroy(&abf->kspS));
  PetscCall(MatDestroy(&abf->A));
  PetscCall(MatDestroy(&abf->negT));
  PetscCall(MatDestroy(&abf->G));
  PetscCall(MatDestroy(&abf->D));
  PetscCall(MatDestroy(&abf->S));
  PetscCall(MatDestroy(&abf->negR));
  PetscCall(MatDestroy(&abf->Evv));
  PetscCall(MatNullSpaceDestroy(&abf->nullspace));
  PetscCall(VecDestroy(&abf->Adiag));
  PetscCall(VecDestroy(&abf->vstar));
  PetscCall(VecDestroy(&abf->Vstar));
  PetscCall(VecDestroy(&abf->Srhs));
  PetscCall(VecDestroy(&abf->invA2Gp));
  PetscCall(VecDestroy(&abf->invA2Gpf));
  PetscCall(VecDestroy(&abf->negRp));

  PetscCall(PCABFCreateKSP_Private(pc, "abf_momentum_", &abf->kspA));
  PetscCall(PCABFCreateKSP_Private(pc, "abf_schur_", &abf->kspS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCDestroy_ABF(PC pc)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  PetscCall(KSPDestroy(&abf->kspA));
  PetscCall(KSPDestroy(&abf->kspS));
  PetscCall(MatDestroy(&abf->A));
  PetscCall(MatDestroy(&abf->negT));
  PetscCall(MatDestroy(&abf->G));
  PetscCall(MatDestroy(&abf->D));
  PetscCall(MatDestroy(&abf->S));
  PetscCall(MatDestroy(&abf->negR));
  PetscCall(MatDestroy(&abf->Evv));
  PetscCall(MatNullSpaceDestroy(&abf->nullspace));
  PetscCall(VecDestroy(&abf->Adiag));
  PetscCall(VecDestroy(&abf->vstar));
  PetscCall(VecDestroy(&abf->Vstar));
  PetscCall(VecDestroy(&abf->Srhs));
  PetscCall(VecDestroy(&abf->invA2Gp));
  PetscCall(VecDestroy(&abf->invA2Gpf));
  PetscCall(VecDestroy(&abf->negRp));
  PetscCall(ISDestroy(&abf->isv));
  PetscCall(ISDestroy(&abf->isV));
  PetscCall(ISDestroy(&abf->isp));
  PetscCall(MatDestroy(&abf->Ev));

  PetscCall(PetscFree(abf));

  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetFieldIS_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFGetSubKSPs_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetVelocityExtension_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetSchurComplementAinvType_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetUpperTriangularAinvType_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCSetFromOptions_ABF(PC pc, PetscOptionItems PetscOptionsObject)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "ABF options");
  PetscCall(PetscOptionsEnum("-pc_abf_schur_ainv_type", "Type of approximation used in Schur complement", "PCABFSetSchurComplementAinvType", PCABFAinvTypes, (PetscEnum)abf->schurainv, (PetscEnum *)&abf->schurainv, NULL));
  PetscCall(PetscOptionsEnum("-pc_abf_upper_ainv_type", "Type of approximation used in upper triangular matrix", "PCABFSetUpperTriangularAinvType", PCABFAinvTypes, (PetscEnum)abf->upperainv, (PetscEnum *)&abf->upperainv, NULL));
  PetscCall(KSPSetFromOptions(abf->kspA));
  PetscCall(KSPSetFromOptions(abf->kspS));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCView_ABF(PC pc, PetscViewer viewer)
{
  PC_ABF   *abf = (PC_ABF *)pc->data;
  PetscBool isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii) {
    PetscCall(PetscViewerASCIIPrintf(viewer, "  Approximate Block Factorization (ABF) preconditioner\n"));
    PetscCall(PetscViewerASCIIPushTab(viewer));
    PetscCall(PetscViewerASCIIPrintf(viewer, "Schur complement A inverse type: %s\n", PCABFAinvTypes[abf->schurainv]));
    PetscCall(PetscViewerASCIIPrintf(viewer, "Upper triangular A inverse type: %s\n", PCABFAinvTypes[abf->upperainv]));
    if (abf->Ev) PetscCall(PetscViewerASCIIPrintf(viewer, "A inverse extended by the velocity extension\n"));
    PetscCall(PetscViewerASCIIPrintf(viewer, "KSP solver for momentum equation operator\n"));
    PetscCall(PetscViewerASCIIPushTab(viewer));
    PetscCall(KSPView(abf->kspA, viewer));
    PetscCall(PetscViewerASCIIPopTab(viewer));
    PetscCall(PetscViewerASCIIPrintf(viewer, "KSP solver for Schur complement\n"));
    PetscCall(PetscViewerASCIIPushTab(viewer));
    PetscCall(KSPView(abf->kspS, viewer));
    PetscCall(PetscViewerASCIIPopTab(viewer));
    PetscCall(PetscViewerASCIIPopTab(viewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCABFSetFieldIS_ABF(PC pc, IS isv, IS isV, IS isp)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  PetscCall(PetscObjectReference((PetscObject)isv));
  PetscCall(PetscObjectReference((PetscObject)isV));
  PetscCall(PetscObjectReference((PetscObject)isp));
  PetscCall(ISDestroy(&abf->isv));
  PetscCall(ISDestroy(&abf->isV));
  PetscCall(ISDestroy(&abf->isp));
  abf->isv = isv;
  abf->isV = isV;
  abf->isp = isp;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCABFSetVelocityExtension_ABF(PC pc, Mat Ev)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  if (Ev) PetscCall(PetscObjectReference((PetscObject)Ev));
  PetscCall(MatDestroy(&abf->Ev));
  abf->Ev         = Ev;
  pc->setupcalled = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCABFGetSubKSPs_ABF(PC pc, KSP *kspA, KSP *kspS)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  if (kspA) *kspA = abf->kspA;
  if (kspS) *kspS = abf->kspS;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCABFSetSchurComplementAinvType_ABF(PC pc, PCABFAinvType type)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  abf->schurainv = type;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PCABFSetUpperTriangularAinvType_ABF(PC pc, PCABFAinvType type)
{
  PC_ABF *abf = (PC_ABF *)pc->data;

  PetscFunctionBegin;
  abf->upperainv = type;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCCreate_ABF(PC pc)
{
  PC_ABF *abf;

  PetscFunctionBegin;
  PetscCall(PetscNew(&abf));

  abf->isv       = NULL;
  abf->isV       = NULL;
  abf->isp       = NULL;
  abf->schurainv = PC_ABF_AINV_ID;
  abf->upperainv = PC_ABF_AINV_ID;
  PetscCall(PCABFCreateKSP_Private(pc, "abf_momentum_", &abf->kspA));
  PetscCall(PCABFCreateKSP_Private(pc, "abf_schur_", &abf->kspS));
  abf->A         = NULL;
  abf->negT      = NULL;
  abf->G         = NULL;
  abf->D         = NULL;
  abf->negR      = NULL;
  abf->S         = NULL;
  abf->Ev        = NULL;
  abf->Evv       = NULL;
  abf->nullspace = NULL;
  abf->Adiag     = NULL;
  abf->vstar     = NULL;
  abf->Vstar     = NULL;
  abf->Srhs      = NULL;
  abf->invA2Gp   = NULL;
  abf->invA2Gpf  = NULL;
  abf->negRp     = NULL;

  pc->data = abf;

  pc->ops->apply          = PCApply_ABF;
  pc->ops->setup          = PCSetUp_ABF;
  pc->ops->reset          = PCReset_ABF;
  pc->ops->destroy        = PCDestroy_ABF;
  pc->ops->setfromoptions = PCSetFromOptions_ABF;
  pc->ops->view           = PCView_ABF;

  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetFieldIS_C", PCABFSetFieldIS_ABF));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetSchurComplementAinvType_C", PCABFSetSchurComplementAinvType_ABF));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetUpperTriangularAinvType_C", PCABFSetUpperTriangularAinvType_ABF));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFGetSubKSPs_C", PCABFGetSubKSPs_ABF));
  PetscCall(PetscObjectComposeFunction((PetscObject)pc, "PCABFSetVelocityExtension_C", PCABFSetVelocityExtension_ABF));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The entries of the velocity, face-normal velocity and pressure fields in the vectors PCABF is applied to */
PetscErrorCode PCABFSetFieldIS(PC pc, IS isv, IS isV, IS isp)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscValidHeaderSpecific(isv, IS_CLASSID, 2);
  PetscValidHeaderSpecific(isV, IS_CLASSID, 3);
  PetscValidHeaderSpecific(isp, IS_CLASSID, 4);
  PetscTryMethod(pc, "PCABFSetFieldIS_C", (PC, IS, IS, IS), (pc, isv, isV, isp));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* The velocity extension Ev, a matrix on the full system (NULL clears it). At setup PCABF takes Ev[isv, isv] and
   replaces the A inverse approximation of the Schur complement and of the upper triangular stage by Ev[isv, isv] times
   it. PCABF keeps a reference to Ev until it is cleared or the PC is destroyed */
PetscErrorCode PCABFSetVelocityExtension(PC pc, Mat Ev)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  if (Ev) {
    PetscValidHeaderSpecific(Ev, MAT_CLASSID, 2);
    PetscCheckSameComm(pc, 1, Ev, 2);
  }
  PetscTryMethod(pc, "PCABFSetVelocityExtension_C", (PC, Mat), (pc, Ev));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCABFGetSubKSPs(PC pc, KSP *kspA, KSP *kspS)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscTryMethod(pc, "PCABFGetSubKSPs_C", (PC, KSP *, KSP *), (pc, kspA, kspS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCABFSetSchurComplementAinvType(PC pc, PCABFAinvType type)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscTryMethod(pc, "PCABFSetSchurComplementAinvType_C", (PC, PCABFAinvType), (pc, type));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PCABFSetUpperTriangularAinvType(PC pc, PCABFAinvType type)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(pc, PC_CLASSID, 1);
  PetscTryMethod(pc, "PCABFSetUpperTriangularAinvType_C", (PC, PCABFAinvType), (pc, type));
  PetscFunctionReturn(PETSC_SUCCESS);
}
