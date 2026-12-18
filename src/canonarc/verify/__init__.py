"""Unified deterministic and model-assisted verification toolkit (Layer 3)."""

from __future__ import annotations

from ..models.verification import (
    VERIFICATION_SEVERITY_RANK,
    VerificationDimension,
    VerificationExportFormat,
    VerificationIssue,
    VerificationScorecard,
    VerificationSeverity,
    infer_verification_export_format,
)
from .models import (
    CallableVerificationRule,
    DuplicateCandidate,
    VerificationRule,
    VerifyContext,
    duplicate_candidate_from_issue,
    make_issue,
)
from .rules_epistemic import DeterministicPOVLeakRule, ObserverInferenceProbeRule
from .rules_ledger import CommitmentContinuityRule, LedgerFactConsistencyRule
from .rules_localization import ExonymLeakRule, TargetTermComplianceRule
from .rules_register_voice import (
    NearDuplicateEntityRule,
    RegisterVocabularyDriftRule,
    UnexplainedRegisterFlipRule,
    VoiceTargetAlignmentRule,
)
from .rules_structure import (
    OmissionGuardRule,
    PlaceholderPreservationRule,
    ScriptConsistencyRule,
    UntranslatedSourceRule,
)
from .runner import (
    VerificationService,
    build_verify_context,
    default_verification_rules,
    find_duplicate_candidates,
    run_verify_draft,
    run_verify_step,
    run_verify_timeline,
)
from .text_utils import _ENTITY_ID_PREFIXES as _ENTITY_ID_PREFIXES
from .text_utils import _entity_id_slug as _entity_id_slug

__all__ = [
    "VERIFICATION_SEVERITY_RANK",
    "CallableVerificationRule",
    "CommitmentContinuityRule",
    "DeterministicPOVLeakRule",
    "DuplicateCandidate",
    "ExonymLeakRule",
    "LedgerFactConsistencyRule",
    "NearDuplicateEntityRule",
    "ObserverInferenceProbeRule",
    "OmissionGuardRule",
    "PlaceholderPreservationRule",
    "RegisterVocabularyDriftRule",
    "ScriptConsistencyRule",
    "TargetTermComplianceRule",
    "UnexplainedRegisterFlipRule",
    "UntranslatedSourceRule",
    "VerificationDimension",
    "VerificationExportFormat",
    "VerificationIssue",
    "VerificationRule",
    "VerificationScorecard",
    "VerificationService",
    "VerificationSeverity",
    "VerifyContext",
    "VoiceTargetAlignmentRule",
    "build_verify_context",
    "default_verification_rules",
    "duplicate_candidate_from_issue",
    "find_duplicate_candidates",
    "infer_verification_export_format",
    "make_issue",
    "run_verify_draft",
    "run_verify_step",
    "run_verify_timeline",
]
