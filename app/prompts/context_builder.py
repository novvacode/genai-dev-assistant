"""Context builder for formatting retrieved code chunks as prompt input.

This module transforms a list of :class:`~app.indexing.retriever.RetrievedChunk`
objects into a single text string suitable for injecting into an LLM prompt.
Each chunk is annotated with provenance metadata so the model can reason about
where the code comes from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    # Import for typing only: `retriever` pulls in numpy and faiss, and this
    # module is on the import path of every CLI/API call, including the ones
    # that never touch retrieval.
    from app.indexing.retriever import RetrievedChunk


def _format_chunk(retrieved: RetrievedChunk) -> str:
    """Format a single :class:`RetrievedChunk` with provenance header.

    Args:
        retrieved: The retrieved chunk to format.

    Returns:
        A string containing the provenance header followed by the code text.
    """
    chunk = retrieved.chunk
    header = (
        f"--- File: {chunk.relative_path}, "
        f"Lines: {chunk.start_line}-{chunk.end_line}, "
        f"Symbol: {chunk.symbol_name} ({chunk.symbol_type}) ---"
    )
    return f"{header}\n{chunk.text.strip()}"


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Build a prompt-ready context string from a list of retrieved chunks.

    Chunks are separated by a blank line.  Each chunk is prefixed with a
    provenance header showing the file path, line range, and symbol name.

    Args:
        chunks: Retrieved chunks (ordered by relevance, rank 1 first).

    Returns:
        A single string ready to be injected into a prompt template.  An empty
        list yields an empty string.
    """
    if not chunks:
        return ""

    parts = [_format_chunk(r) for r in chunks]
    return "\n\n".join(parts)
