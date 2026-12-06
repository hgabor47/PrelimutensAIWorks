from __future__ import annotations

from collections import defaultdict

import networkx as nx

from qwen_ide.ast_parser import ParsedFile


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimator (~3.5 chars per token for code/Hungarian)."""
    return max(1, int(len(text) / 3.5))


class RepoMapEngine:
    """
    PageRank-weighted Repo Map + Symbol Impact Analyzer.
    Gives Qwen 27B global architectural vision in ~1,500-2,000 tokens
    (kept static at the top of the prompt for llama.cpp Prefix Caching).
    """

    def __init__(self) -> None:
        self.files: dict[str, ParsedFile] = {}
        self.symbol_to_files: dict[str, set[str]] = defaultdict(set)
        self.file_ranks: dict[str, float] = {}
        self.graph: nx.DiGraph = nx.DiGraph()

    def build(self, parsed_files: list[ParsedFile]) -> None:
        self.files = {pf.file_path: pf for pf in parsed_files}
        self.symbol_to_files.clear()
        self.graph = nx.DiGraph()

        # Map short symbol names -> defining files
        short_def_map: dict[str, set[str]] = defaultdict(set)
        for pf in parsed_files:
            self.graph.add_node(pf.file_path)
            for sym in pf.symbols:
                short_name = sym.name.split(".")[-1]
                if len(short_name) >= 3:
                    short_def_map[short_name].add(pf.file_path)
                    self.symbol_to_files[sym.name].add(pf.file_path)
                    self.symbol_to_files[short_name].add(pf.file_path)

        # Build directed dependency graph: referencing_file -> defining_file
        for pf in parsed_files:
            edge_weights: dict[str, int] = defaultdict(int)
            for ident in pf.references:
                def_files = short_def_map.get(ident)
                if not def_files:
                    continue
                for target_file in def_files:
                    if target_file != pf.file_path:
                        edge_weights[target_file] += 1
            for target_file, weight in edge_weights.items():
                self.graph.add_edge(pf.file_path, target_file, weight=weight)

        # Compute PageRank to prioritize core architectural modules
        if self.graph.number_of_nodes() > 0:
            try:
                self.file_ranks = nx.pagerank(self.graph, weight="weight")
            except Exception:
                n = self.graph.number_of_nodes()
                self.file_ranks = {node: 1.0 / n for node in self.graph.nodes()}
        else:
            self.file_ranks = {}

    def render_repo_map(
        self,
        max_tokens: int = 2000,
        focus_files: list[str] | None = None,
    ) -> str:
        """Render a compact architectural skeleton strictly bounded to `max_tokens`."""
        if not self.files:
            return "(No indexed code files yet.)"

        focus_set = set(focus_files or [])
        ranked_paths = sorted(
            self.files.keys(),
            key=lambda p: (1.0 if p in focus_set else 0.0, self.file_ranks.get(p, 0.0)),
            reverse=True,
        )

        sections: list[str] = ["# REPO MAP (Core Architecture & Signatures)"]
        used_tokens = estimate_tokens(sections[0])

        for path in ranked_paths:
            pf = self.files[path]
            lines = [f"\n## {path}"]
            if pf.symbols:
                for sym in pf.symbols:
                    indent = "  " if sym.parent else ""
                    lines.append(f"{indent}- L{sym.start_line}: {sym.signature}")
            else:
                lines.append("  (script / markup / config)")

            block = "\n".join(lines)
            block_tokens = estimate_tokens(block)
            if used_tokens + block_tokens > max_tokens:
                # Add compact filename-only entry if budget is tight
                compact = f"\n## {path} ({len(pf.symbols)} symbols)"
                c_tok = estimate_tokens(compact)
                if used_tokens + c_tok <= max_tokens:
                    sections.append(compact)
                    used_tokens += c_tok
                continue
            sections.append(block)
            used_tokens += block_tokens

        return "\n".join(sections)

    def impact_analysis(self, target_files: list[str], symbol_names: list[str] | None = None) -> dict[str, list[str]]:
        """
        Return files that depend on `target_files` or reference `symbol_names`.
        Used to automatically surface callers before Qwen modifies a signature.
        """
        callers: set[str] = set()
        for tf in target_files:
            if tf in self.graph:
                callers.update(self.graph.predecessors(tf))

        symbol_hits: dict[str, list[str]] = {}
        for sym in symbol_names or []:
            short = sym.split(".")[-1]
            hits = [
                path
                for path, pf in self.files.items()
                if short in pf.references and path not in target_files
            ]
            if hits:
                symbol_hits[sym] = sorted(hits)[:8]

        return {
            "dependent_files": sorted(callers - set(target_files))[:10],
            "symbol_callers": symbol_hits,
        }
