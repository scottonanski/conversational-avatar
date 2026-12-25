#!/usr/bin/env python3
"""Inspect and cryptographically verify Kate's unified Merkle-MemeGraph Mind."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from pmm.mind.merkle_graph import MerkleMemeGraph, default_mind_db_path


def format_mind_report(graph: MerkleMemeGraph) -> str:
    verify = graph.verify_graph()
    s = graph.stats()
    lines = [
        "=== K.A.T.E. Unified Merkle-MemeGraph Mind ===",
        f"Database:  {s['db_path']}",
        f"Integrity: {'VERIFIED ✓' if verify.ok else 'FAILED ✗'} "
        f"({verify.nodes_checked} nodes, {verify.edges_checked} causal edges, tip #{s['tip']})",
    ]
    if verify.errors:
        lines.append("Errors:    " + "; ".join(verify.errors))

    adopted = graph.get_active_identities()
    lines.append(f"\n--- Adopted Identity ({len(adopted)}) ---")
    if not adopted:
        lines.append("  (none yet — traits require proposal -> anchor -> later-turn ratification)")
    for item in adopted:
        proof = graph.verify_lineage(item["adoption_hash"])
        lines.append(
            f"  • {item['token']} [#{item['adoption_hash'][:8]}] "
            f"lineage={'OK' if proof['ok'] else 'BROKEN'} ({proof['verified_nodes']} ancestor nodes)"
        )
        lines.append(f"    {item['description']}")

    proposed = graph.get_proposed_identities()
    if proposed:
        lines.append(f"\n--- Pending Identity Proposals ({len(proposed)}) ---")
        for item in proposed:
            lines.append(f"  • {item['token']} [anchor #{item['anchor_hash'][:8]}]: {item['description']}")

    commitments = graph.get_open_commitments()
    lines.append(f"\n--- Open Self-Commitments ({len(commitments)}) ---")
    if not commitments:
        lines.append("  (none)")
    for c in commitments:
        lines.append(f"  • ({c['cid']}) {c['title']}")
        if c.get("rationale"):
            lines.append(f"    why: {c['rationale']}")

    metas = graph.recent_nodes(["meta_reflection"], limit=3)
    lines.append(f"\n--- 2nd-Order Meta-Reflections ({s['meta_reflections']} total) ---")
    if not metas:
        lines.append("  (triggers automatically every 3 reflections)")
    for m in metas:
        targets = ", ".join(h[:8] for h in m.meta.get("targets", []))
        lines.append(f"  • [#{m.short_hash} reinterprets {targets}] {m.content}")

    refs = graph.recent_nodes(["reflection"], limit=5)
    lines.append(f"\n--- Recent 1st-Order Reflections ({s['reflections']} total) ---")
    if not refs:
        lines.append("  (none yet)")
    for r in refs:
        concepts = ", ".join(r.meta.get("concepts", []))
        lines.append(f"  • [#{r.short_hash} | {concepts}] {r.content}")

    concepts = graph.top_concepts(limit=10)
    if concepts:
        lines.append("\n--- Top Semantic Concepts ---")
        lines.append("  " + ", ".join(f"{tok}({deg})" for tok, deg in concepts))

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and verify Kate's Merkle-MemeGraph Mind")
    parser.add_argument("--db", type=str, default=None, help="Path to kate_mind.db")
    parser.add_argument(
        "--import-legacy",
        type=str,
        default=None,
        help="Non-destructively import turns from a legacy PMM SQLite DB (e.g. ~/.local/state/kate-pmm/experiment.db)",
    )
    args = parser.parse_args()
    db_path: Optional[Path] = Path(args.db) if args.db else default_mind_db_path()
    graph = MerkleMemeGraph(db_path)
    try:
        if args.import_legacy:
            n = graph.import_legacy_eventlog(args.import_legacy)
            print(f"Imported {n} turns from {args.import_legacy} into {graph.db_path}.\n")
        print(format_mind_report(graph))
        return 0 if graph.verify_graph().ok else 1
    finally:
        graph.close()


if __name__ == "__main__":
    raise SystemExit(main())
