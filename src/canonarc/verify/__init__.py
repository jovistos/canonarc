"""Unified deterministic and model-assisted verification toolkit (Layer 3)."""

from __future__ import annotations

from ..models.verification import (
    VERIFICATION_SEVERITY_RANK,
    VerificationDimension,
    VerificationExportFormat,
    VerificationIssue,
    VerificationScorecard,
    VerificationSeverity,
)
from .formatting import (
    export_scorecard,
    format_repair_instructions,
    format_scorecard_summary,
    infer_verification_export_format,
    render_scorecard,
    scorecard_to_csv,
    scorecard_to_json,
    scorecard_to_jsonl,
    scorecard_to_markdown,
)
from .models import (
    CallableVerificationRule,
    DuplicateCandidate,
    VerificationRule,
    VerifyContext,
    duplicate_candidate_from_issue,
    make_issue,
)
from .rules_epistemic import DeterministicPOVLeakRule
from .rules_epistemic_probe import ObserverInferenceProbeRule
from .rules_ledger import CommitmentContinuityRule, LedgerFactConsistencyRule
from .rules_localization import ExonymLeakRule, TargetTermComplianceRule
from .rules_placeholders import PlaceholderPreservationRule
from .rules_register_voice import (
    NearDuplicateEntityRule,
    RegisterVocabularyDriftRule,
    UnexplainedRegisterFlipRule,
    VoiceTargetAlignmentRule,
)
from .rules_script import ScriptConsistencyRule
from .rules_translation_qa import OmissionGuardRule, UntranslatedSourceRule
from .runner import (
    VerificationService,
    build_verify_context,
    default_verification_rules,
    find_duplicate_candidates,
    run_verify_draft,
    run_verify_step,
    run_verify_timeline,
)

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
    "export_scorecard",
    "find_duplicate_candidates",
    "format_repair_instructions",
    "format_scorecard_summary",
    "infer_verification_export_format",
    "make_issue",
    "render_scorecard",
    "run_verify_draft",
    "run_verify_step",
    "run_verify_timeline",
    "scorecard_to_csv",
    "scorecard_to_json",
    "scorecard_to_jsonl",
    "scorecard_to_markdown",
]
