"""Chunker module for splitting parsed Python files into semantic chunks.

This module converts :class:`ParsedFile` objects into a list of :class:`Chunk`
objects ready for future embedding and retrieval pipelines.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import PurePosixPath

from app.indexing.parser import CodeSymbol, ParsedFile


@dataclass(frozen=True)
class ChunkMetadata:
    """Metadata attached to each chunk for downstream retrieval.

    Attributes:
        parent_class: Name of the enclosing class, or ``None``.
        decorators: Tuple of decorator expression strings.
        has_docstring: Whether the symbol has a docstring.
        line_count: Number of lines in the chunk text.
    """

    parent_class: str | None
    decorators: tuple[str, ...]
    has_docstring: bool
    line_count: int


@dataclass(frozen=True)
class Chunk:
    """A semantic chunk extracted from a Python source file.

    Attributes:
        chunk_id: Deterministic SHA-256 identifier.
        file_path: Absolute path to the source file.
        relative_path: Path relative to the repository root.
        module_name: Dotted module name derived from ``relative_path``.
        symbol_name: Name of the symbol (function, async function, or class).
        symbol_type: Type of the symbol.
        start_line: 1-based start line in the source file.
        end_line: 1-based end line in the source file.
        text: The exact source code of the symbol.
        metadata: Additional metadata about the chunk.
    """

    chunk_id: str
    file_path: str
    relative_path: str
    module_name: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    text: str
    metadata: ChunkMetadata


def _generate_chunk_id(relative_path: str, symbol_name: str, start_line: int) -> str:
    """Generate a deterministic chunk ID using SHA-256.

    Args:
        relative_path: Path of the file relative to the repository root.
        symbol_name: Name of the symbol.
        start_line: Start line number of the symbol.

    Returns:
        Hexadecimal SHA-256 digest string.
    """
    # Normalise separators so the same file yields the same ID on Windows and
    # POSIX, keeping indexes portable between machines.
    key = f"{str(relative_path).replace(chr(92), '/')}:{symbol_name}:{start_line}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _derive_module_name(relative_path: str) -> str:
    """Convert a relative file path to a dotted module name.

    Both POSIX and Windows separators are handled by walking ``PurePath``
    parts rather than doing string replacement on the joined path: a literal
    ``"\\\\"`` in a Python string is *two* backslashes, so replacing it never
    matched the single backslashes that Windows paths actually contain.

    Args:
        relative_path: Relative path string (e.g. ``app/indexing/scanner.py``).

    Returns:
        Dotted module name (e.g. ``app.indexing.scanner``).
    """
    normalised = str(relative_path).replace("\\", "/")
    path = PurePosixPath(normalised)
    if path.suffix == ".py":
        path = path.with_suffix("")
    parts = [part for part in path.parts if part not in ("", ".", "/")]
    return ".".join(parts)


def _calculate_line_count(text: str) -> int:
    """Count the number of lines in *text*.

    An empty string counts as 0 lines. A trailing newline does not add
    an extra line.

    Args:
        text: The source code text.

    Returns:
        Number of lines.
    """
    if not text:
        return 0
    # Splitlines handles trailing newline correctly.
    return len(text.splitlines())


def _build_chunk(parsed_file: ParsedFile, symbol: CodeSymbol) -> Chunk:
    """Create a :class:`Chunk` from a single :class:`CodeSymbol`.

    Args:
        parsed_file: The parent parsed file.
        symbol: The symbol to convert into a chunk.

    Returns:
        A fully populated :class:`Chunk`.
    """
    rel_path = parsed_file.file_metadata.relative_path
    return Chunk(
        chunk_id=_generate_chunk_id(rel_path, symbol.name, symbol.start_line),
        file_path=parsed_file.file_metadata.file_path,
        relative_path=rel_path,
        module_name=_derive_module_name(rel_path),
        symbol_name=symbol.name,
        symbol_type=symbol.symbol_type,
        start_line=symbol.start_line,
        end_line=symbol.end_line,
        text=symbol.source_code,
        metadata=ChunkMetadata(
            parent_class=symbol.parent_class,
            decorators=symbol.decorators,
            has_docstring=symbol.docstring is not None,
            line_count=_calculate_line_count(symbol.source_code),
        ),
    )


def chunk_file(parsed_file: ParsedFile) -> list[Chunk]:
    """Convert a parsed file into a list of semantic chunks.

    Top-level functions, async functions, and classes become individual chunks.
    Nested methods are not chunked separately; they remain inside their
    enclosing class chunk.

    Args:
        parsed_file: The :class:`ParsedFile` to chunk.

    Returns:
        List of :class:`Chunk` objects. Empty if there are no top-level symbols.
    """
    chunks: list[Chunk] = []
    for symbol in parsed_file.symbols:
        if symbol.parent_class is not None:
            # Skip nested methods/classes; they live inside their parent chunk.
            continue
        chunks.append(_build_chunk(parsed_file, symbol))
    return chunks
