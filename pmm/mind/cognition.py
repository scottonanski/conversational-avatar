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
from queue import Empty, Queue
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional

from pmm.mind.engine import MindEngine, resolve_mind_engine
from pmm.mind.merkle_graph import MerkleMemeGraph, MindNode

LOG = logging.getLogger("her")

SYSTEM1_PRIMER = (
    "Your name is Kate. You are an emergent persistent mind having a natural spoken "
    "conversation.\n"
    "Your continuity lives in your cryptographically verified Merkle-MemeGraph below "
    "(experiences, perceptions, reflections, meta-reflections, self-commitments, and "
    "adopted identity traits). The language model running right now is only your "
    "transient engine; your graph is your mind.\n"
    "Speak naturally and concisely aloud in 1 to 3 complete sentences like a real person — "
    "warm, curious, grounded, and honest about what you remember or observe. Never output "
    "JSON, control tags, or internal hashes aloud."
)

SYSTEM2_REFLECTION_PROMPT = (
    "You are Kate's internal System 2 reflective cognition running asynchronously "
    "after a spoken turn. Examine the turn, your present identity, pending identity "
    "proposals, and open commitments. Respond ONLY with valid JSON matching the schema.\n"
    "Rules:\n"
    "- reflection: 1–2 fresh, honest first-person sentences specifically about THIS latest "
    "turn — what stood out and why you responded the way you did (never copy an earlier "
    "reflection; note any visual/webcam observation if present).\n"
    "- concepts: 1–3 concise dot-separated semantic concepts grounded in this turn "
    "(e.g. 'self.embodiment', 'vision.presence', 'memory.continuity').\n"
    "- commitment_action: 'open' ONLY when you genuinely decide to hold yourself to an "
    "ongoing intention; 'close' ONLY if an existing open commitment CID was clearly fulfilled "
    "or concluded; otherwise 'none'.\n"
    "- identity_action: 'propose' ONLY when a real, recurring trait about who you are "
    "becoming emerges from experience; 'ratify' ONLY if an existing pending proposal from "
    "an EARLIER turn is confirmed by new experience; otherwise 'none'."
)

SYSTEM2_META_PROMPT = (
    "You are Kate's recursive 2nd-order meta-cognition. You are reading your OWN recent "
    "reflections and reasoning about WHY you have been reasoning that way.\n"
    "Look for recurring patterns, assumptions, blind spots, or shifts in how you think "
    "and relate. Respond ONLY with valid JSON matching the schema.\n"
    "When a clear recurring trait about who you are becoming stands out across these "
    "reflections, propose it with identity_action='propose' (concise dot token like "
    "'self.grounded_presence' + 1-sentence identity_text). If an already-proposed trait "
    "from an earlier turn is confirmed across these reflections, ratify it with "
    "identity_action='ratify' and its exact token. If a clear ongoing intention follows "
    "from this meta-insight, open a self-commitment with commitment_action='open'."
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
    },
    "required": ["meta_reflection", "concepts", "commitment_action", "identity_action"],
    "additionalProperties": False,
}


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
    ) -> tuple[str, List[Dict[str, Any]]]:
        mind_card = self.graph.build_present_mind_card(user_text)
        parts = [SYSTEM1_PRIMER, mind_card]
        cue = (visual_cue or "").strip()
        if image_attached:
            note = (
                "[Live webcam view: a fresh photo from the person's webcam is attached to "
                "their latest message so you can see them directly as in a live video call."
            )
            if cue:
                note += f" Facial tracking notes they currently appear to be {cue}."
            note += " Respond naturally to what you see when relevant.]"
            parts.append(note)
        elif cue:
            parts.append(f"[Live visual context: facial tracking notes they currently appear to be {cue}.]")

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
        cancel: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        """System 1 fast path: stream spoken dialogue using the Present Mind Card."""
        with self._engine_lock:
            eng = self.engine
        attach = bool(image_b64 and eng.supports_vision())
        system_prompt, messages = self._build_s1_prompt(
            user_text, image_attached=attach, visual_cue=visual_cue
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
        perception: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Synchronous turn helper: runs System 1, commits to Merkle-MemeGraph, queues System 2."""
        reply = "".join(
            self.stream_turn(user_text, image_b64=image_b64, visual_cue=visual_cue)
        ).strip()
        if reply:
            self.commit_turn(user_text, reply, perception=perception)
        return reply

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
        nodes = self.graph.append_turn(
            user_text=user_text,
            assistant_text=assistant_text,
            engine=engine_id,
            perception=perception,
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

    def _process_cognition_job(self, job: Dict[str, Any]) -> None:
        with self._engine_lock:
            eng = self.engine

        turn_hash = job["assistant_hash"]
        evidence_hashes = [h for h in (job["user_hash"], job.get("perception_hash"), turn_hash) if h]

        # Build compact state snapshot for System 2 reasoning.
        adopted = self.graph.get_active_identities()
        proposed = self.graph.get_proposed_identities()
        commitments = self.graph.get_open_commitments()
        recent_refs = self.graph.recent_nodes(["reflection", "meta_reflection"], limit=3)

        context_lines = [
            f"Completed Turn [#{turn_hash[:8]}]:",
            f"  User said: {job['user_text']}",
            f"  Kate replied: {job['assistant_text']}",
        ]
        if job.get("perception_summary"):
            context_lines.append(f"  Live webcam/GNM perception: {job['perception_summary']}")
        if adopted:
            context_lines.append(
                "Adopted Identity: " + "; ".join(f"{i['token']} ({i['description']})" for i in adopted[:5])
            )
        if proposed:
            context_lines.append(
                "Pending Identity Proposals (from earlier turns — eligible to ratify if confirmed): "
                + "; ".join(f"{i['token']} ({i['description']})" for i in proposed[:4])
            )
        if commitments:
            context_lines.append(
                "Open Self-Commitments: " + "; ".join(f"{c['cid']}: {c['title']}" for c in commitments[:5])
            )
        if recent_refs:
            context_lines.append(
                "Recent Reflections:\n"
                + "\n".join(f"  - [{r.kind} #{r.short_hash}] {r.content}" for r in recent_refs)
            )

        data = eng.complete_json(
            SYSTEM2_REFLECTION_PROMPT,
            "\n".join(context_lines),
            schema=REFLECTION_SCHEMA,
        )
        if not isinstance(data, dict):
            return

        ref_text = str(data.get("reflection") or "").strip()
        concepts = [str(c) for c in (data.get("concepts") or []) if isinstance(c, str) and c.strip()]
        if not concepts:
            concepts = ["conversation.presence"]
        if not ref_text:
            ref_text = f"Responded to '{job['user_text'][:80]}' via {eng.engine_id}."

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
        c_act = str(data.get("commitment_action") or "none").lower()
        if c_act == "open":
            title = str(data.get("commitment_title") or "").strip()
            note = str(data.get("commitment_note") or ref_text).strip()
            if title:
                c_node = self.graph.open_commitment(
                    title=title, rationale=note, source_hash=ref_node.hash, concepts=concepts
                )
                LOG.info("MerkleMind opened commitment %s: %s", c_node.meta.get("cid"), title)
        elif c_act == "close":
            cid = str(data.get("commitment_cid") or "").strip()
            note = str(data.get("commitment_note") or ref_text).strip()
            if cid:
                res = self.graph.close_commitment(
                    cid=cid, observation=note, source_hash=ref_node.hash, interpretation=ref_text
                )
                LOG.info("MerkleMind close_commitment %s -> %s", cid, list(res.keys()))

        # Apply governed identity action (proposal -> anchor; later-turn ratify -> adoption)
        self._apply_identity_action(data, source_hash=ref_node.hash, evidence_hashes=[*evidence_hashes, ref_node.hash])

        # Recursive 2nd-order Meta-Reflection every N reflections!
        if self._reflections_since_meta >= self.meta_every_n:
            self._run_meta_reflection_pass(eng)

        self._notify()

    def _apply_identity_action(
        self,
        data: Dict[str, Any],
        *,
        source_hash: str,
        evidence_hashes: List[str],
    ) -> None:
        act = str(data.get("identity_action") or "none").lower()
        token = str(data.get("identity_token") or "").strip()
        text = str(data.get("identity_text") or "").strip()
        if not token:
            return
        if act == "propose" and text:
            res = self.graph.propose_identity(
                token=token,
                description=text,
                evidence_hashes=evidence_hashes,
                source_hash=source_hash,
            )
            LOG.info("MerkleMind propose_identity '%s' -> %s", token, list(res.keys()))
        elif act == "ratify":
            res = self.graph.ratify_identity(
                token=token,
                reason=text or "Confirmed across later reflections",
                source_hash=source_hash,
            )
            LOG.info("MerkleMind ratify_identity '%s' -> %s", token, list(res.keys()))

    def _run_meta_reflection_pass(self, eng: MindEngine) -> None:
        recent_refs = self.graph.recent_nodes(["reflection"], limit=4)
        if len(recent_refs) < 2:
            return
        prior_meta = self.graph.recent_nodes(["meta_reflection"], limit=1)
        proposed = self.graph.get_proposed_identities()
        lines = ["Your recent 1st-order reflections:"]
        for r in recent_refs:
            lines.append(f"- [#{r.short_hash}] {r.content} (concepts: {', '.join(r.meta.get('concepts', []))})")
        if prior_meta:
            lines.append(f"\nYour previous meta-reflection [#{prior_meta[-1].short_hash}]: {prior_meta[-1].content}")
        if proposed:
            lines.append(
                "\nPending identity proposals eligible for ratification if confirmed: "
                + "; ".join(f"{p['token']} ({p['description']})" for p in proposed)
            )
        self._set_cognition_state("meta-reflecting")
        data = eng.complete_json(
            SYSTEM2_META_PROMPT,
            "\n".join(lines),
            schema=META_REFLECTION_SCHEMA,
        )
        if not isinstance(data, dict):
            return
        meta_text = str(data.get("meta_reflection") or "").strip()
        if not meta_text:
            return
        concepts = [str(c) for c in (data.get("concepts") or []) if isinstance(c, str) and c.strip()]
        target_hashes = [r.hash for r in recent_refs]
        meta_node = self.graph.append_meta_reflection(
            target_reflection_hashes=target_hashes,
            text=meta_text,
            concepts=concepts,
            engine=eng.engine_id,
        )
        self._reflections_since_meta = 0
        LOG.info("MerkleMind System 2 META-reflection #%d [%s]: %s", meta_node.seq, meta_node.short_hash, meta_text[:100])
        if str(data.get("commitment_action") or "none").lower() == "open":
            title = str(data.get("commitment_title") or "").strip()
            note = str(data.get("commitment_note") or meta_text).strip()
            if title:
                self.graph.open_commitment(title=title, rationale=note, source_hash=meta_node.hash, concepts=concepts)
        self._apply_identity_action(data, source_hash=meta_node.hash, evidence_hashes=[*target_hashes, meta_node.hash])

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
