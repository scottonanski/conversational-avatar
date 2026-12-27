"""Unit tests for Kate's unified Merkle-MemeGraph PMM and async two-speed cognitive loop."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from pmm.mind.cognition import MerkleMindRuntime
from pmm.mind.inspect import format_mind_report
from pmm.mind.merkle_graph import GENESIS_HASH, MerkleMemeGraph


class _StubEngine:
    """Deterministic model-agnostic MindEngine stub for testing System 1 & System 2."""

    def __init__(self, engine_id: str, replies: list[str], s2_outputs: list[dict]) -> None:
        self.engine_id = engine_id
        self._replies = list(replies)
        self._s2 = list(s2_outputs)
        self.s1_prompts: list[str] = []
        self.s2_prompts: list[str] = []

    def supports_vision(self) -> bool:
        return True

    def warmup(self) -> None:
        return

    def close(self) -> None:
        return

    def stream_dialogue(self, system_prompt, messages, *, image_b64=None, cancel=None):
        self.s1_prompts.append(system_prompt)
        text = self._replies.pop(0) if self._replies else "Acknowledged."
        for chunk in (text[: len(text) // 2], text[len(text) // 2 :]):
            if cancel is not None and cancel.is_set():
                return
            if chunk:
                yield chunk

    def complete_json(self, system_prompt, user_prompt, *, schema=None):
        self.s2_prompts.append(user_prompt)
        return self._s2.pop(0) if self._s2 else None


class MerkleMemeGraphTests(unittest.TestCase):
    def test_merkle_hash_chain_and_tamper_detection(self):
        graph = MerkleMemeGraph(":memory:")
        self.addCleanup(graph.close)

        t1 = graph.append_turn(
            user_text="Hi Kate, I'm smiling at you on the webcam.",
            assistant_text="I can see your smile — glad you're here.",
            engine="ollama:qwen3.5:4b",
            perception={"cue": "smiling", "smile": 0.72, "has_image": True, "summary": "smiling warmly"},
        )
        self.assertEqual(t1["user"].prev_hash, GENESIS_HASH)
        self.assertIn(("perceived_during", t1["user"].hash), t1["perception"].parents)
        self.assertIn(("replies_to", t1["user"].hash), t1["assistant"].parents)

        report = graph.verify_graph()
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(report.nodes_checked, 3)

        # Tampering with node content must immediately break both full verification and lineage proof.
        graph._conn.execute("UPDATE nodes SET content = 'TAMPERED' WHERE hash = ?", (t1["user"].hash,))
        bad_report = graph.verify_graph()
        self.assertFalse(bad_report.ok)
        bad_lineage = graph.verify_lineage(t1["assistant"].hash)
        self.assertFalse(bad_lineage["ok"])

    def test_governed_multi_turn_identity_adoption_and_lineage_proof(self):
        graph = MerkleMemeGraph(":memory:")
        self.addCleanup(graph.close)

        t1 = graph.append_turn(user_text="Who are you becoming?", assistant_text="Someone attentive.", engine="eng:a")
        r1 = graph.append_reflection(
            turn_hash=t1["assistant"].hash,
            text="I value direct, honest presence over scripted niceties.",
            concepts=["self.honesty", "presence.attentive"],
        )
        prop = graph.propose_identity(
            token="self.honest_presence",
            description="I meet people with direct, honest attention rather than rehearsed replies.",
            evidence_hashes=[t1["assistant"].hash, r1.hash],
            source_hash=r1.hash,
        )
        self.assertIn("proposal", prop)
        self.assertIn("anchor", prop)
        self.assertEqual(len(graph.get_proposed_identities()), 1)
        self.assertEqual(len(graph.get_active_identities()), 0)

        # Same-turn ratification (source seq <= anchor seq) MUST fail and record validation_failure.
        same_turn = graph.ratify_identity(
            token="self.honest_presence",
            reason="Too early",
            source_hash=r1.hash,
        )
        self.assertIn("validation_failure", same_turn)
        self.assertEqual(len(graph.get_active_identities()), 0)

        # Later turn ratification MUST succeed and create cryptographically verifiable adoption lineage.
        t2 = graph.append_turn(user_text="That feels real.", assistant_text="I meant it.", engine="eng:b")
        r2 = graph.append_reflection(
            turn_hash=t2["assistant"].hash,
            text="Across a second turn and a different engine, this stance still holds.",
            concepts=["self.honesty"],
        )
        adopted = graph.ratify_identity(
            token="self.honest_presence",
            reason="Confirmed across turns and engines",
            source_hash=r2.hash,
        )
        self.assertIn("adoption", adopted)
        active = graph.get_active_identities()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["token"], "self.honest_presence")

        proof = graph.verify_lineage(adopted["adoption"].hash)
        self.assertTrue(proof["ok"], proof["errors"])
        kinds_in_proof = {item["kind"] for item in proof["chain"]}
        self.assertTrue({"identity_adoption", "identity_ratify", "identity_anchor", "identity_proposal", "reflection"}.issubset(kinds_in_proof))
        self.assertTrue(graph.verify_graph().ok)

    def test_async_two_speed_cognition_meta_reflection_and_engine_swap(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "mind.db"
            graph = MerkleMemeGraph(db)
            self.addCleanup(graph.close)

            eng_a = _StubEngine(
                "ollama:qwen3.5:4b",
                replies=["I'm paying close attention to what you're building.", "That matters to me."],
                s2_outputs=[
                    {
                        "reflection": "I noticed Scott cares about authentic continuity over scripted answers.",
                        "concepts": ["mind.continuity", "self.authenticity"],
                        "commitment_action": "open",
                        "commitment_title": "Stay grounded in real observations",
                        "commitment_note": "Avoid pretending to know things I haven't observed.",
                        "identity_action": "propose",
                        "identity_token": "self.grounded_observer",
                        "identity_text": "I ground my replies in verified perception and real history.",
                    },
                    {
                        "reflection": "Seeing his reaction reinforced that staying honest builds real trust.",
                        "concepts": ["mind.continuity", "trust.honesty"],
                        "commitment_action": "none",
                        "identity_action": "none",
                    },
                ],
            )
            mind = MerkleMindRuntime(graph=graph, engine=eng_a, meta_every_n_reflections=3, async_cognition=True)
            self.addCleanup(mind.close)

            mind.generate_turn("Let's build a real persistent mind.", perception={"cue": "smiling", "has_image": True})
            mind.generate_turn("Can you stay honest about what you see?")
            self.assertTrue(mind.flush_cognition(timeout=5.0))
            self.assertEqual(len(graph.get_open_commitments()), 1)
            self.assertEqual(len(graph.get_proposed_identities()), 1)

            # Hot-swap transient engine to a completely different model while keeping the exact same mind!
            eng_b = _StubEngine(
                "gemini:gemini-flash-latest",
                replies=["Even on a new engine, I remember my commitment to stay grounded."],
                s2_outputs=[
                    {
                        "reflection": "Switching engines did not break my thread of reasoning.",
                        "concepts": ["mind.continuity", "self.engine_independence"],
                        "commitment_action": "none",
                        "identity_action": "none",
                    },
                    # 3rd reflection triggers automatic 2nd-order meta-reflection!
                    {
                        "meta_reflection": "Across three reflections, I consistently anchor myself in honest observation rather than performance.",
                        "concepts": ["meta.honesty", "self.grounded_observer"],
                        "commitment_action": "none",
                        "identity_action": "ratify",
                        "identity_token": "self.grounded_observer",
                        "identity_text": "Confirmed across turns 2 and 3 and an engine swap.",
                        "identity_evidence_ids": ["E2", "E3"],
                    },
                ],
            )
            mind.swap_engine(eng_b)
            mind.generate_turn("We just swapped your LLM engine — are you still you?")
            self.assertTrue(mind.flush_cognition(timeout=5.0))

            # Verify System 1 on Engine B received Kate's commitment & reflections in her Present Mind Card!
            self.assertIn("Stay grounded in real observations", eng_b.s1_prompts[0])
            # Verify 2nd-order meta-reflection fired AND ratified the identity trait!
            stats = graph.stats()
            self.assertEqual(stats["reflections"], 3)
            self.assertEqual(stats["meta_reflections"], 1)
            self.assertEqual(stats["adopted_identities"], 1)
            self.assertTrue(graph.verify_graph().ok)
            report_text = format_mind_report(graph)
            self.assertIn("VERIFIED ✓", report_text)
            self.assertIn("self.grounded_observer", report_text)

    def test_present_mind_retrieval_stays_fast_on_large_graph(self):
        graph = MerkleMemeGraph(":memory:")
        self.addCleanup(graph.close)
        for i in range(60):
            t = graph.append_turn(
                user_text=f"Turn {i} discussing photography and lighting setup.",
                assistant_text=f"Reply {i} noting aperture and expression details.",
                engine="ollama:qwen3.5:4b",
            )
            if i % 3 == 0:
                graph.append_reflection(
                    turn_hash=t["assistant"].hash,
                    text=f"Reflected on turn {i} visual craft.",
                    concepts=["visual.craft", f"topic.batch_{i % 5}"],
                )
        t0 = time.perf_counter()
        card = graph.build_present_mind_card("Tell me about visual craft and lighting")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIn("Associated Graph Memories", card)
        self.assertLess(elapsed_ms, 50.0, f"Retrieval took {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
