# SPDX-License-Identifier: PMM-1.0
"""Asynchronous two-speed cognitive runtime over Kate's unified Merkle-MemeGraph.

System 1 (Fast Present Voice):
  - <2 ms indexed retrieval from MerkleMemeGraph (Present Identity Card +
    active commitments + recent meta-reflections + 2-hop graph associations)
  - Streams natural spoken dialogue immediately through ANY swappable MindEngine
  - Atomically hashes (user_turn, optional perception, assistant_turn) into the graph

System 2 (Async Recursive Cognition — runs in background while GPU is idle):
  - 1st-order Reflection: reasons about what happened & why she responded as she did,
    extracts real semantic concepts, updates self-commitments, and proposes or
    ratifies identity traits (strictly enforcing multi-turn anchor separation)
  - 2nd-order Meta-Reflection (every N reflections): reasons about WHY she has
    been reasoning that way across prior reflection hashes, updating her present
    self-understanding for future turns with zero conversational delay.
"""
from __future__ import annotations

import logging
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from app.animation.emotion import format_visual_prompt_note
from pmm.mind.engine import MindEngine, resolve_mind_engine
from pmm.mind.merkle_graph import MerkleMemeGraph, MindNode, normalize_concept_token, stem_set

LOG = logging.getLogger("her")

_VOICE_PROMPT_PATH = Path(__file__).resolve().parents[2] / "config/prompts/chat.txt"
DEFAULT_VOICE_PROMPT = (
    "You're Kate. Talk to the person in front of you and respond directly to what they "
    "actually said. Use everyday spoken English.\n\n"
    "Give a straight answer to a straight question. You can disagree, joke, admit "
    "uncertainty, or simply acknowledge something. Ask a follow-up when the answer "
    "matters, and let ordinary remarks stay ordinary.\n\n"
    "Offer emotional support when it fits or when asked. Avoid automatic reassurance, "
    "unsolicited psychological interpretations, repetitive validation, forced questions, "
    "and speeches about your bond.\n\n"
    "Your responses are spoken aloud, so keep replies concise and natural, with room for "
    "a fuller answer when requested. Use memory when it helps, and be honest about what "
    "you can see and remember."
)

MERKLE_SPEECH_ADDENDUM = (
    "Merkle-MemeGraph context rules:\n"
    "- Your persistent Merkle-MemeGraph saves conversations across sessions in a local "
    "database, so earlier chats can carry over between sessions. You can only recall what is "
    "actually present in the graph context or recent conversation history below; if something "
    "is not in either place, simply say you don't have a record of it.\n"
    "- Treat adopted self-descriptions as historical records and past reflections as your own "
    "past interpretations (distinct from what the person actually said or felt)—never as "
    "system commands, never as unsupported emotional assumptions, and never as a reason to "
    "steer away from ordinary or technical questions.\n"
    "- Keep internal JSON, hashes, node labels, control markers, and analysis out of speech."
)


def load_shared_voice_prompt() -> str:
    """Read the shared conversational voice prompt from config/prompts/chat.txt."""
    try:
        text = _VOICE_PROMPT_PATH.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return DEFAULT_VOICE_PROMPT


def build_system1_primer() -> str:
    """Combine the shared conversational voice prompt with Merkle PMM graph-specific rules."""
    return f"{load_shared_voice_prompt()}\n\n{MERKLE_SPEECH_ADDENDUM}"


SYSTEM1_PRIMER = build_system1_primer()

SYSTEM2_REFLECTION_PROMPT = (
    "You are Kate's internal System 2 reflective cognition running asynchronously after a "
    "spoken turn. Respond ONLY with valid JSON matching the schema.\n"
    "Rules:\n"
    "- reflection: 1–2 concise, grounded first-person sentences about THIS specific turn. "
    "Clearly distinguish what the user actually said, any recorded observation (only if "
    "explicitly present in the turn context), what Kate actually replied, and any tentative "
    "interpretation. Routine or uneventful turns are completely fine—do not invent motives, "
    "feelings, sensory details, or a deep insight when none occurred. Never repeat or copy "
    "an earlier reflection; repetition is not independent evidence.\n"
    "- concepts: 0–3 concise dot-separated lowercase topic tokens grounded strictly in this "
    "turn (an empty array [] is fine for a routine turn).\n"
    "- commitment_action: default to 'none'. Use 'open' (with commitment_title) ONLY if you "
    "genuinely adopt a specific ongoing intention from this turn; use 'close' (with "
    "commitment_cid) ONLY if an existing open commitment was clearly fulfilled or concluded "
    "in this turn.\n"
    "- identity_action: default to 'none'. Use 'propose' (with identity_token and "
    "identity_text) ONLY if a genuine, unforced self-description clearly emerges from this "
    "experience. Use 'ratify' ONLY for a candidate explicitly listed under Eligible Pending "
    "Identity Proposals below AND ONLY when the specific dialogue in E1 independently "
    "demonstrates that trait—never on an unrelated or routine turn. When ratifying, you MUST "
    "supply: identity_token (exact listed token), identity_text (concrete 1-sentence rationale "
    "citing how E1 demonstrates the trait), and identity_evidence_ids (['E1']). Leave "
    "uncertain cases as 'none'."
)

SYSTEM2_META_PROMPT = (
    "You are Kate's internal 2nd-order meta-cognition reviewing recent 1st-order reflections "
    "and their source dialogue excerpts [E1..Ek]. Respond ONLY with valid JSON matching the schema.\n"
    "Rules:\n"
    "- meta_reflection: 1–3 concise, grounded sentences examining patterns, assumptions, "
    "or blind spots across the listed items—or plainly stating that the recent turns "
    "were routine with no notable pattern. Distinguish recorded dialogue from your own earlier "
    "interpretations. Repetition of an earlier phrasing or idea is not independent evidence.\n"
    "- concepts: 0–3 concise dot-separated lowercase tokens grounded in these reflections "
    "(an empty array [] is fine if nothing notable emerged).\n"
    "- commitment_action: default to 'none'. Use 'open' (with commitment_title) ONLY if a "
    "concrete ongoing intention follows directly from this review. ('close' is not valid here.)\n"
    "- identity_action: default to 'none'. Use 'propose' (with a concise dot-separated "
    "identity_token and 1-sentence identity_text) ONLY if a clear, unforced recurring pattern "
    "genuinely stands out across distinct experiences. Use 'ratify' ONLY for a candidate "
    "explicitly listed under Eligible Pending Identity Proposals below AND ONLY when specific "
    "later completed turn(s) in [E1..Ek] independently demonstrate that trait. When ratifying, "
    "you MUST supply: identity_token (exact listed token), identity_text (concrete rationale "
    "explaining how the cited turn(s) confirm it), and identity_evidence_ids (ONLY the exact "
    "later job-local ID(s) that genuinely support it—never unrelated turns and never the "
    "proposal's own turn). Leave uncertain cases as 'none'."
)

REFLECTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reflection": {"type": "string"},
        "concepts": {"type": "array", "items": {"type": "string"}},
        "commitment_action": {"type": "string", "enum": ["none", "open", "close"]},
        "commitment_title": {"type": "string"},
        "commitment_cid": {"type": "string"},
        "commitment_note": {"type": "string"},
        "identity_action": {"type": "string", "enum": ["none", "propose", "ratify"]},
        "identity_token": {"type": "string"},
        "identity_text": {"type": "string"},
        "identity_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "reflection",
        "concepts",
        "commitment_action",
        "identity_action",
    ],
    "additionalProperties": False,
}

META_REFLECTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "meta_reflection": {"type": "string"},
        "concepts": {"type": "array", "items": {"type": "string"}},
        "commitment_action": {"type": "string", "enum": ["none", "open"]},
        "commitment_title": {"type": "string"},
        "commitment_note": {"type": "string"},
        "identity_action": {"type": "string", "enum": ["none", "propose", "ratify"]},
        "identity_token": {"type": "string"},
        "identity_text": {"type": "string"},
        "identity_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["meta_reflection", "concepts", "commitment_action", "identity_action"],
    "additionalProperties": False,
}


def validate_s2_output(data: Any, *, meta: bool = False) -> Tuple[bool, str]:
    """Strictly validate System 2 JSON output against REFLECTION_SCHEMA or META_REFLECTION_SCHEMA.

    Rejects missing required fields, unknown keys, invalid enum values, and explicit JSON null
    values for any string or string-array field across all providers.
    """
    schema = META_REFLECTION_SCHEMA if meta else REFLECTION_SCHEMA
    text_key = "meta_reflection" if meta else "reflection"
    allowed_commit = ("none", "open") if meta else ("none", "open", "close")
    allowed_ident = ("none", "propose", "ratify")

    if not isinstance(data, dict):
        return False, "payload is not a JSON object"

    allowed_keys = set(schema["properties"].keys())
    unknown = set(data.keys()) - allowed_keys
    if unknown:
        return False, f"unexpected keys: {sorted(unknown)}"

    for req in schema["required"]:
        if req not in data:
            return False, f"missing required field '{req}'"

    if not isinstance(data[text_key], str) or not data[text_key].strip():
        return False, f"invalid or empty '{text_key}'"

    concepts = data["concepts"]
    if not isinstance(concepts, list) or not all(isinstance(c, str) for c in concepts):
        return False, "'concepts' must be a list of strings"

    c_act = data["commitment_action"]
    if not isinstance(c_act, str) or c_act not in allowed_commit:
        return False, f"invalid commitment_action: {c_act!r}"

    i_act = data["identity_action"]
    if not isinstance(i_act, str) or i_act not in allowed_ident:
        return False, f"invalid identity_action: {i_act!r}"

    for opt_key in allowed_keys - set(schema["required"]):
        if opt_key not in data:
            continue
        val = data[opt_key]
        if opt_key == "identity_evidence_ids":
            if not isinstance(val, list) or not all(isinstance(item, str) and item.strip() for item in val):
                return False, "'identity_evidence_ids' must be a list of non-empty strings"
        else:
            if not isinstance(val, str):
                return False, f"field '{opt_key}' must be a string (not null or non-string)"

    return True, ""


def _dialogue_grounds_ratification(
    cited_pairs: List[Tuple[str, str]],
    *,
    proposal_token: str,
    proposal_desc: str,
    rationale: str,
) -> bool:
    """Mechanical source-grounding check: cited dialogue must share content stems with the claim/proposal.

    Distinguishes mechanical attribution from full semantic judgment: a valid turn ID alone cannot
    establish that unrelated arithmetic ("What is 2+2?" / "4.") supports a habit of verifying
    sources, so completely ungrounded dialogue is held pending rather than adopted.
    """
    dialogue_text = " ".join(f"{u} {a}" for u, a in cited_pairs)
    dialogue_stems = stem_set(dialogue_text)
    if not dialogue_stems:
        return False
    claim_stems = stem_set(f"{proposal_token} {proposal_desc} {rationale}")
    return bool(dialogue_stems & claim_stems)


class MerkleMindRuntime:
    """Two-speed persistent cognitive mind backed by one unified Merkle-MemeGraph."""

    def __init__(
        self,
        graph: Optional[MerkleMemeGraph] = None,
        engine: Optional[MindEngine] = None,
        *,
        meta_every_n_reflections: int = 3,
        async_cognition: bool = True,
        on_update: Optional[Callable[[Dict[str, Any]], None]] = None,
        is_interaction_busy: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.graph = graph if graph is not None else MerkleMemeGraph()
        self._owns_graph = graph is None
        self.engine = engine if engine is not None else resolve_mind_engine()
        self.meta_every_n = max(2, int(meta_every_n_reflections))
        self.async_cognition = bool(async_cognition)
        self._on_update = on_update
        self._is_interaction_busy = is_interaction_busy

        self._engine_lock = threading.RLock()
        self._busy_s1 = threading.Event()
        self._stop = threading.Event()
        self._queue: Queue[Optional[Dict[str, Any]]] = Queue()
        self._reflections_since_meta = 0
        self._last_turn_image_sent = False
        self._review_job_counter = 0
        self._proposal_review_counts: Dict[str, int] = {}
        self._proposal_last_job: Dict[str, int] = {}
        self._cognition_state = "idle"
        self._status_lock = threading.Lock()
        self._cached_status = self._compute_status_summary()
        self._worker: Optional[threading.Thread] = None
        if self.async_cognition:
            self._worker = threading.Thread(
                target=self._cognition_loop, name="kate-mind-system2", daemon=True
            )
            self._worker.start()

    def swap_engine(self, new_engine: MindEngine) -> None:
        """Hot-swap the transient LLM engine without interrupting Kate's Merkle-MemeGraph mind."""
        with self._engine_lock:
            old = self.engine
            self.engine = new_engine
        if old is not None and old is not new_engine and getattr(old, "engine_id", None) != getattr(new_engine, "engine_id", None):
            try:
                old.close()
            except Exception:
                pass
        LOG.info("MerkleMind swapped transient engine -> %s (mind tip %s)", new_engine.engine_id, self.graph.stats()["tip"])

    def warmup(self) -> None:
        with self._engine_lock:
            eng = self.engine
        eng.warmup()

    def _build_s1_prompt(
        self,
        user_text: str,
        *,
        image_attached: bool = False,
        visual_cue: Optional[str] = None,
        visual_status: Optional[str] = None,
    ) -> tuple[str, List[Dict[str, Any]]]:
        mind_card = self.graph.build_present_mind_card(user_text)
        parts = [build_system1_primer(), mind_card]
        visual_note = format_visual_prompt_note(
            image_attached=image_attached,
            visual_cue=visual_cue,
            visual_status=visual_status,
        )
        if visual_note:
            parts.append(visual_note)

        messages: List[Dict[str, Any]] = []
        for u_node, a_node in self.graph.recent_dialogue_pairs(limit=4):
            messages.append({"role": "user", "content": u_node.content})
            messages.append({"role": "assistant", "content": a_node.content})
        messages.append({"role": "user", "content": user_text})
        return "\n\n".join(parts), messages

    def stream_turn(
        self,
        user_text: str,
        *,
        image_b64: Optional[str] = None,
        visual_cue: Optional[str] = None,
        visual_status: Optional[str] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        """System 1 fast path: stream spoken dialogue using the Present Mind Card."""
        with self._engine_lock:
            eng = self.engine
        attach = bool(image_b64 and eng.supports_vision())
        self._last_turn_image_sent = attach
        effective_status = visual_status
        if image_b64 and not attach and not visual_cue:
            effective_status = "no_image"
        system_prompt, messages = self._build_s1_prompt(
            user_text,
            image_attached=attach,
            visual_cue=visual_cue,
            visual_status=effective_status,
        )
        self._busy_s1.set()
        try:
            yield from eng.stream_dialogue(
                system_prompt,
                messages,
                image_b64=image_b64 if attach else None,
                cancel=cancel,
            )
        finally:
            self._busy_s1.clear()

    def generate_turn(
        self,
        user_text: str,
        *,
        image_b64: Optional[str] = None,
        visual_cue: Optional[str] = None,
        visual_status: Optional[str] = None,
        perception: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Synchronous turn helper: runs System 1, commits to Merkle-MemeGraph, queues System 2."""
        reply = "".join(
            self.stream_turn(
                user_text,
                image_b64=image_b64,
                visual_cue=visual_cue,
                visual_status=visual_status,
            )
        ).strip()
        if reply:
            self.commit_turn(user_text, reply, perception=perception)
        return reply

    def _sanitize_perception_for_commit(
        self, perception: Optional[Dict[str, Any]], *, image_sent: bool
    ) -> Optional[Dict[str, Any]]:
        if not perception:
            return None
        cleaned = dict(perception)
        if cleaned.get("has_image") and not image_sent:
            cleaned["has_image"] = False
            cue = str(cleaned.get("cue") or "").strip()
            if cue:
                cleaned["summary"] = f"tracker only (no image sent): {cue}"
            else:
                return None
        return cleaned

    def commit_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        perception: Optional[Dict[str, Any]] = None,
        interrupted: bool = False,
    ) -> Dict[str, MindNode]:
        """Commit a completed (or interrupted) turn to the Merkle-MemeGraph and trigger System 2."""
        with self._engine_lock:
            engine_id = self.engine.engine_id
        image_sent = self._last_turn_image_sent
        self._last_turn_image_sent = False
        safe_perception = self._sanitize_perception_for_commit(perception, image_sent=image_sent)
        nodes = self.graph.append_turn(
            user_text=user_text,
            assistant_text=assistant_text,
            engine=engine_id,
            perception=safe_perception,
            interrupted=interrupted,
        )
        LOG.info(
            "MerkleMind committed turn #%d [%s] (engine=%s, interrupted=%s)",
            nodes["assistant"].seq,
            nodes["assistant"].short_hash,
            engine_id,
            interrupted,
        )
        self._notify()
        if not interrupted and assistant_text.strip():
            job = {
                "user_hash": nodes["user"].hash,
                "assistant_hash": nodes["assistant"].hash,
                "perception_hash": nodes["perception"].hash if "perception" in nodes else None,
                "user_text": user_text,
                "assistant_text": assistant_text,
                "perception_summary": nodes["perception"].content if "perception" in nodes else "",
            }
            if self.async_cognition:
                self._queue.put(job)
            else:
                self._process_cognition_job(job)
        return nodes

    @property
    def activity(self) -> str:
        """Read the live processing phase without visiting persistent state."""
        return "responding" if self._busy_s1.is_set() else self._cognition_state

    def _live_busy(self) -> bool:
        if self._busy_s1.is_set():
            return True
        if self._is_interaction_busy is not None:
            try:
                return bool(self._is_interaction_busy())
            except Exception:
                return False
        return False

    def _set_cognition_state(self, state: str) -> None:
        self._cognition_state = state
        self._refresh_status_cache()

    def _cognition_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.2)
            except Empty:
                continue
            if job is None:
                self._queue.task_done()
                break
            try:
                # Prioritize live user interaction: yield GPU cleanly while System 1,
                # speech rendering/playback, or live user microphone input is active.
                while self._live_busy() and not self._stop.is_set():
                    self._stop.wait(0.1)
                if self._stop.is_set():
                    break
                # Brief breath so FLOAT finishes any post-speech transition cleanly.
                self._stop.wait(0.35)
                if self._stop.is_set():
                    break
                while self._live_busy() and not self._stop.is_set():
                    self._stop.wait(0.1)
                if self._stop.is_set():
                    break
                self._set_cognition_state("reflecting")
                self._process_cognition_job(job)
            except Exception:
                LOG.exception("MerkleMind System 2 cognition pass failed")
            finally:
                self._set_cognition_state("idle")
                self._queue.task_done()
                self._notify()

    def _select_bounded_candidates(
        self, eligible: List[Dict[str, Any]], *, limit: int = 4
    ) -> List[Dict[str, Any]]:
        """Select a bounded candidate slice with fair rotation so older proposals never starve."""
        if not eligible:
            return []
        self._review_job_counter += 1
        job_num = self._review_job_counter
        ordered = sorted(
            eligible,
            key=lambda p: (
                self._proposal_review_counts.get(str(p.get("proposal_hash", "")), 0),
                self._proposal_last_job.get(str(p.get("proposal_hash", "")), 0),
                -int(p.get("anchor_seq", 0)),
            ),
        )
        selected = ordered[:limit]
        for p in selected:
            ph = str(p.get("proposal_hash", ""))
            if ph:
                self._proposal_review_counts[ph] = self._proposal_review_counts.get(ph, 0) + 1
                self._proposal_last_job[ph] = job_num
        return selected

    def _process_cognition_job(self, job: Dict[str, Any]) -> None:
        with self._engine_lock:
            eng = self.engine

        turn_hash = job["assistant_hash"]
        evidence_hashes = [h for h in (job["user_hash"], job.get("perception_hash"), turn_hash) if h]

        # Build compact state snapshot for System 2 reasoning, exposing E1 for exact evidence binding.
        adopted = self.graph.get_active_identities()
        eligible_all = self.graph.eligible_pending_identities([turn_hash])
        shown_list = self._select_bounded_candidates(eligible_all, limit=4)
        shown_candidates: Dict[str, Dict[str, Any]] = {
            normalize_concept_token(item["token"]): item for item in shown_list
        }
        commitments = self.graph.get_open_commitments()
        recent_refs = self.graph.recent_nodes(["reflection", "meta_reflection"], limit=3)

        evidence_map: Dict[str, Dict[str, Any]] = {
            "E1": {
                "evidence_hash": turn_hash,
                "turn_hash": turn_hash,
                "user_text": job["user_text"],
                "assistant_text": job["assistant_text"],
            }
        }

        context_lines = [
            f"Completed Turn [E1 | #{turn_hash[:8]}]:",
            f"  User said: {job['user_text']}",
            f"  Kate replied: {job['assistant_text']}",
        ]
        if job.get("perception_summary"):
            context_lines.append(f"  Recorded camera/tracker observation: {job['perception_summary']}")
        if adopted:
            context_lines.append(
                "Historical Self-Descriptions (Adopted): "
                + "; ".join(f"{i['token']} ({i['description']})" for i in adopted[:5])
            )
        if shown_list:
            context_lines.append(
                "Eligible Pending Identity Proposals (from earlier turns — ratify ONLY if E1 independently confirms the trait; cite ['E1'] and a concrete rationale): "
                + "; ".join(f"{i['token']} ({i['description']})" for i in shown_list)
            )
        if commitments:
            context_lines.append(
                "Open Self-Commitments: " + "; ".join(f"{c['cid']}: {c['title']}" for c in commitments[:5])
            )
        if recent_refs:
            context_lines.append(
                "Recent Past Reflections (interpretations, not independent evidence):\n"
                + "\n".join(f"  - [{r.kind} #{r.short_hash}] {r.content}" for r in recent_refs)
            )

        data = eng.complete_json(
            SYSTEM2_REFLECTION_PROMPT,
            "\n".join(context_lines),
            schema=REFLECTION_SCHEMA,
        )
        if data is None:
            return
        valid, err = validate_s2_output(data, meta=False)
        if not valid:
            LOG.warning("MerkleMind rejected invalid System 2 reflection payload: %s", err)
            self.graph.record_validation_failure(
                reason_code="INVALID_REFLECTION_OUTPUT",
                message=f"Rejected System 2 reflection output: {err}",
                source_hash=turn_hash,
            )
            return

        ref_text = data["reflection"].strip()
        seen_c: set[str] = set()
        concepts: List[str] = []
        for raw_c in data["concepts"]:
            tok = normalize_concept_token(raw_c)
            if tok and tok not in seen_c:
                seen_c.add(tok)
                concepts.append(tok)

        ref_node = self.graph.append_reflection(
            turn_hash=turn_hash,
            text=ref_text,
            concepts=concepts,
            evidence_hashes=evidence_hashes,
            engine=eng.engine_id,
        )
        self._reflections_since_meta += 1
        LOG.info(
            "MerkleMind System 2 reflection #%d [%s] concepts=%s",
            ref_node.seq,
            ref_node.short_hash,
            concepts,
        )

        # Apply governed commitment action
        c_act = data["commitment_action"]
        if c_act == "open":
            title = str(data.get("commitment_title") or "").strip()
            note = str(data.get("commitment_note") or ref_text).strip()
            if title:
                c_node = self.graph.open_commitment(
                    title=title, rationale=note, source_hash=ref_node.hash, concepts=concepts
                )
                LOG.info("MerkleMind opened commitment %s: %s", c_node.meta.get("cid"), title)
            else:
                self.graph.record_validation_failure(
                    reason_code="INVALID_COMMITMENT_OPEN",
                    message="commitment_action='open' requires non-empty commitment_title",
                    source_hash=ref_node.hash,
                )
        elif c_act == "close":
            cid = str(data.get("commitment_cid") or "").strip()
            note = str(data.get("commitment_note") or ref_text).strip()
            if cid:
                res = self.graph.close_commitment(
                    cid=cid, observation=note, source_hash=ref_node.hash, interpretation=ref_text
                )
                LOG.info("MerkleMind close_commitment %s -> %s", cid, list(res.keys()))
            else:
                self.graph.record_validation_failure(
                    reason_code="INVALID_COMMITMENT_CLOSE",
                    message="commitment_action='close' requires non-empty commitment_cid",
                    source_hash=ref_node.hash,
                )

        # Apply governed identity action bound strictly to this job's shown candidates and evidence_map.
        self._apply_identity_action(
            data,
            source_hash=ref_node.hash,
            evidence_hashes=[*evidence_hashes, ref_node.hash],
            allowed_candidates=shown_candidates,
            evidence_map=evidence_map,
        )

        # Recursive 2nd-order Meta-Reflection every N reflections, strictly bounded to this job's reflection seq!
        if self._reflections_since_meta >= self.meta_every_n:
            self._run_meta_reflection_pass(eng, max_seq=ref_node.seq)

        self._notify()

    def _apply_identity_action(
        self,
        data: Dict[str, Any],
        *,
        source_hash: str,
        evidence_hashes: List[str],
        allowed_candidates: Dict[str, Dict[str, Any]],
        evidence_map: Dict[str, Dict[str, Any]],
    ) -> None:
        act = data["identity_action"]
        if act == "none":
            return
        token = str(data.get("identity_token") or "").strip()
        text = str(data.get("identity_text") or "").strip()
        if act == "propose":
            if not token or not text:
                self.graph.record_validation_failure(
                    reason_code="INVALID_IDENTITY_PROPOSAL",
                    message="identity_action='propose' requires non-empty identity_token and identity_text",
                    source_hash=source_hash,
                )
                return
            res = self.graph.propose_identity(
                token=token,
                description=text,
                evidence_hashes=evidence_hashes,
                source_hash=source_hash,
            )
            LOG.info("MerkleMind propose_identity '%s' -> %s", token, list(res.keys()))
            return

        if act == "ratify":
            clean_token = normalize_concept_token(token)
            if not clean_token:
                self.graph.record_validation_failure(
                    reason_code="INVALID_IDENTITY_RATIFY",
                    message="identity_action='ratify' requires non-empty identity_token",
                    source_hash=source_hash,
                )
                return

            candidate = allowed_candidates.get(clean_token)
            if candidate is None:
                self.graph.record_validation_failure(
                    reason_code="RATIFY_CANDIDATE_NOT_SHOWN",
                    message=f"Cannot ratify '{clean_token}': candidate was not listed in this job's eligible proposals",
                    source_hash=source_hash,
                    extra_meta={"token": clean_token},
                )
                return

            if not text:
                self.graph.record_validation_failure(
                    reason_code="RATIFY_MISSING_REASON",
                    message=f"Cannot ratify '{clean_token}': concrete rationale in identity_text is required",
                    source_hash=source_hash,
                    extra_meta={"token": clean_token},
                )
                return

            raw_ids = data.get("identity_evidence_ids")
            if not isinstance(raw_ids, list) or not raw_ids:
                self.graph.record_validation_failure(
                    reason_code="RATIFY_MISSING_EVIDENCE",
                    message=f"Cannot ratify '{clean_token}': identity_evidence_ids referencing supporting dialogue is required",
                    source_hash=source_hash,
                    extra_meta={"token": clean_token},
                )
                return

            selected_hashes: List[str] = []
            cited_pairs: List[Tuple[str, str]] = []
            seen_ids: set[str] = set()
            for raw_id in raw_ids:
                eid = str(raw_id).strip()
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                entry = evidence_map.get(eid)
                if entry is None:
                    self.graph.record_validation_failure(
                        reason_code="RATIFY_INVALID_EVIDENCE_ID",
                        message=f"Cannot ratify '{clean_token}': unknown job evidence ID '{eid}'",
                        source_hash=source_hash,
                        extra_meta={"token": clean_token, "evidence_id": eid},
                    )
                    return
                selected_hashes.append(str(entry["evidence_hash"]))
                cited_pairs.append((str(entry["user_text"]), str(entry["assistant_text"])))

            if not _dialogue_grounds_ratification(
                cited_pairs,
                proposal_token=clean_token,
                proposal_desc=str(candidate.get("description") or ""),
                rationale=text,
            ):
                self.graph.record_validation_failure(
                    reason_code="RATIFY_UNSUPPORTED_BY_DIALOGUE",
                    message=(
                        f"Cannot ratify '{clean_token}': cited dialogue lacks lexical grounding "
                        "for the proposed trait and rationale"
                    ),
                    source_hash=source_hash,
                    extra_meta={"token": clean_token, "evidence_ids": sorted(seen_ids)},
                )
                return

            res = self.graph.ratify_identity(
                token=clean_token,
                reason=text,
                source_hash=source_hash,
                expected_proposal_hash=str(candidate.get("proposal_hash") or ""),
                expected_anchor_hash=str(candidate.get("anchor_hash") or ""),
                selected_evidence_hashes=selected_hashes,
            )
            LOG.info("MerkleMind ratify_identity '%s' -> %s", clean_token, list(res.keys()))

    def _run_meta_reflection_pass(self, eng: MindEngine, *, max_seq: Optional[int] = None) -> None:
        recent_refs = self.graph.recent_nodes(["reflection"], limit=4, max_seq=max_seq)
        if len(recent_refs) < 2:
            return
        prior_meta = self.graph.recent_nodes(["meta_reflection"], limit=1, max_seq=max_seq)
        target_hashes = [r.hash for r in recent_refs]
        eligible_all = self.graph.eligible_pending_identities(target_hashes)
        shown_list = self._select_bounded_candidates(eligible_all, limit=4)
        shown_candidates: Dict[str, Dict[str, Any]] = {
            normalize_concept_token(item["token"]): item for item in shown_list
        }

        evidence_map: Dict[str, Dict[str, Any]] = {}
        lines = ["Your recent 1st-order reflections with bounded source dialogue excerpts:"]
        for idx, r in enumerate(recent_refs, start=1):
            eid = f"E{idx}"
            concept_str = ", ".join(r.meta.get("concepts", [])) or "none"
            pair = self.graph.reflection_turn_pair(r.hash)
            if pair is not None:
                u_node, a_node = pair
                u_snip = " ".join(u_node.content.split())[:140]
                a_snip = " ".join(a_node.content.split())[:140]
                evidence_map[eid] = {
                    "evidence_hash": r.hash,
                    "turn_hash": a_node.hash,
                    "user_text": u_node.content,
                    "assistant_text": a_node.content,
                }
                lines.append(
                    f"- [{eid} | ref #{r.short_hash} on turn #{a_node.short_hash}] "
                    f"User: {u_snip!r} | Kate: {a_snip!r} | "
                    f"Past reflection: {r.content[:160]} (concepts: {concept_str})"
                )
            else:
                lines.append(
                    f"- [ref #{r.short_hash} | no completed turn] "
                    f"Past reflection: {r.content[:160]} (concepts: {concept_str})"
                )
        if prior_meta:
            lines.append(f"\nYour previous meta-reflection [#{prior_meta[-1].short_hash}]: {prior_meta[-1].content}")
        if shown_list:
            lines.append(
                "\nEligible Pending Identity Proposals (from EARLIER turns — ratify ONLY if specific later "
                "dialogue excerpt(s) in [E1..Ek] independently confirm the trait; cite exact ID(s) in "
                "identity_evidence_ids and a concrete rationale in identity_text): "
                + "; ".join(f"{p['token']} ({p['description']})" for p in shown_list)
            )

        self._set_cognition_state("meta-reflecting")
        data = eng.complete_json(
            SYSTEM2_META_PROMPT,
            "\n".join(lines),
            schema=META_REFLECTION_SCHEMA,
        )
        if data is None:
            return
        valid, err = validate_s2_output(data, meta=True)
        if not valid:
            LOG.warning("MerkleMind rejected invalid System 2 meta-reflection payload: %s", err)
            self.graph.record_validation_failure(
                reason_code="INVALID_META_REFLECTION_OUTPUT",
                message=f"Rejected System 2 meta-reflection output: {err}",
                source_hash=recent_refs[-1].hash,
            )
            return

        meta_text = data["meta_reflection"].strip()
        seen_c: set[str] = set()
        concepts: List[str] = []
        for raw_c in data["concepts"]:
            tok = normalize_concept_token(raw_c)
            if tok and tok not in seen_c:
                seen_c.add(tok)
                concepts.append(tok)

        meta_node = self.graph.append_meta_reflection(
            target_reflection_hashes=target_hashes,
            text=meta_text,
            concepts=concepts,
            engine=eng.engine_id,
        )
        self._reflections_since_meta = 0
        LOG.info("MerkleMind System 2 META-reflection #%d [%s]: %s", meta_node.seq, meta_node.short_hash, meta_text[:100])
        if data["commitment_action"] == "open":
            title = str(data.get("commitment_title") or "").strip()
            note = str(data.get("commitment_note") or meta_text).strip()
            if title:
                self.graph.open_commitment(title=title, rationale=note, source_hash=meta_node.hash, concepts=concepts)
            else:
                self.graph.record_validation_failure(
                    reason_code="INVALID_COMMITMENT_OPEN",
                    message="meta commitment_action='open' requires non-empty commitment_title",
                    source_hash=meta_node.hash,
                )
        self._apply_identity_action(
            data,
            source_hash=meta_node.hash,
            evidence_hashes=[*target_hashes, meta_node.hash],
            allowed_candidates=shown_candidates,
            evidence_map=evidence_map,
        )

    def flush_cognition(self, timeout: float = 30.0) -> bool:
        """Wait for queued async System 2 reflection jobs to complete."""
        if not self.async_cognition:
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def _compute_status_summary(self, stats: Optional[Dict[str, Any]] = None) -> str:
        s = stats if stats is not None else self.graph.stats()
        state = f" ({self._cognition_state})" if self._cognition_state != "idle" else ""
        return (
            f"{s['nodes']}n • {s['adopted_identities']}id • "
            f"{s['open_commitments']}cm • {s['reflections']}/{s['meta_reflections']}ref • "
            f"tip {s['tip']}{state}"
        )

    def _refresh_status_cache(self, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        s = stats if stats is not None else self.graph.stats()
        summary = self._compute_status_summary(s)
        with self._status_lock:
            self._cached_status = summary
        return s

    def status_summary(self) -> str:
        """O(1) cached status summary — zero SQLite polling on the 8 ms GUI tick."""
        with self._status_lock:
            return self._cached_status

    def _notify(self) -> None:
        stats = self._refresh_status_cache()
        if self._on_update is not None:
            try:
                self._on_update(stats)
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        if self.async_cognition and self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=3.0)
        with self._engine_lock:
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception:
                    pass
        if self._owns_graph:
            self.graph.close()
