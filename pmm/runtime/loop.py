# SPDX-License-Identifier: PMM-1.0
# Copyright (c) 2025 Scott O'Nanski

# Path: pmm/runtime/loop.py
"""Minimal runtime loop orchestrator for PMM v2."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pmm.adapters import AdapterTransportError, normalize_generation_result
from pmm.core.event_log import EventLog, TERMINAL_OUTCOME_PROTOCOL
from pmm.core.writer_session import WriterOwnershipLost
from pmm.core.mirror import Mirror
from pmm.core.meme_graph import MemeGraph
from pmm.core.commitment_manager import CommitmentManager
from pmm.core.schemas import Claim
from pmm.core.validators import (
    ClaimValidationResult,
    validate_claim_detailed,
    validate_evidence_designations,
)
from pmm.core.semantic_extractor import (
    extract_commitments,
    extract_claims,
    extract_closures,
    extract_commitment_outcomes,
    extract_commitment_reviews,
    extract_reflection_reinterpretations,
    extract_reflect,
)
from pmm.core.concept_graph import ConceptGraph
from pmm.core.concept_ops_compiler import compile_assistant_message_concepts
from pmm.core.binding_attribution import binding_attribution_meta
from pmm.commitments.binding import extract_exec_binds
from pmm.runtime.autonomy_kernel import AutonomyKernel, KernelDecision
from pmm.runtime.prompts import compose_system_prompt
from pmm.core.identity_adoption import (
    IDENTITY_CLAIM_TYPES,
    identity_anchor_meta,
)
from pmm.core.identity_manager import maybe_append_identity_adoptions
from pmm.runtime.reflection import TurnDelta, build_reflection_text
from pmm.retrieval.pipeline import run_retrieval_pipeline, RetrievalConfig
from pmm.runtime.context_renderer import (
    PriorConversationRenderResult,
    render_context_with_metrics,
    render_prior_managed_pair,
)
from pmm.runtime.prompts import SYSTEM_PRIMER
from pmm.retrieval.vector import (
    selection_digest,
    ensure_embedding_for_event,
)
from pmm.runtime.bindings import ExecBindRouter
from pmm.runtime.autonomy_supervisor import AutonomySupervisor
from pmm.core.autonomy_tracker import AutonomyTracker
from pmm.learning.outcome_tracker import build_outcome_observation_content
from pmm.core.commitment_outcome import (
    OUTCOME_PROTOCOL_V1,
    REVIEW_PROTOCOL_V1,
    REINTERPRETATION_PROTOCOL_V1,
    canonical_reinterpretation_content,
    canonical_review_content,
)
from pmm.runtime.indexer import Indexer
from pmm.runtime.ctl_injector import CTLLookupInjector
import asyncio
import threading
import time

DEBUG = False  # Set to True for debugging


class RuntimeLoop:
    _PROMPT_MEASUREMENT_TRANSPORT_FIELDS = {
        "adapter_system_primer_insertions",
        "total_assembled_prompt_chars",
        "provider_prompt_tokens",
        "context_window_tokens",
    }

    @classmethod
    def _build_output_telemetry(cls, generation_meta: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize conservative provider output measurements."""

        meta = generation_meta if isinstance(generation_meta, dict) else {}
        stop_reason = meta.get("provider_stop_reason")
        if not isinstance(stop_reason, str) or not stop_reason:
            stop_reason = None
        return {
            "schema": "output_telemetry.v1",
            "configured_output_budget_tokens": cls._optional_positive_int(
                meta.get("configured_output_budget_tokens")
            ),
            "output_budget_source": (
                meta.get("output_budget_source")
                if isinstance(meta.get("output_budget_source"), str)
                else "adapter_capability_unknown"
            ),
            "provider_output_tokens": cls._optional_nonnegative_int(
                meta.get("provider_output_tokens")
            ),
            "provider_reasoning_tokens": cls._optional_nonnegative_int(
                meta.get("provider_reasoning_tokens")
            ),
            "provider_stop_reason": stop_reason,
            "length_limit_reached": bool(meta.get("length_limit_reached")),
        }

    @staticmethod
    def _optional_nonnegative_int(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    @staticmethod
    def _optional_positive_int(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return None

    @classmethod
    def _build_prompt_telemetry(
        cls,
        *,
        context_chars: int,
