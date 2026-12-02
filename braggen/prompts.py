"""Prompt construction (system persona + query + fused evidence)."""
from __future__ import annotations


def build_user_message(query: str, context: str, cfg, context_chars: int = None) -> str:
    limit = context_chars or cfg.max_context_chars
    query = query.strip()
    if not context.strip():
        return query
    return f"{query}\n\n{cfg.context_header}\n{context[:limit].strip()}"
