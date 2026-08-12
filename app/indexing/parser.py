"""Parser module for extracting symbols from Python source files.

Uses the built-in :mod:`ast` module to parse source code and extract
functions, async functions, and classes along with their metadata.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from app.indexing.scanner import FileMetadata

logger = logging.getLogger(__name__)

#: Type alias for the kinds of symbols we extract.
SymbolType = Literal["function", "async_function", "class"]


class ParserError(Exception):
    """Raised when an error occurs while parsing a Python source file."""

    pass


@dataclass(frozen=True)
class CodeSymbol:
    """Represents a single code symbol extracted from a Python file.

    Attributes:
        name: The name of the symbol.
        symbol_type: The type of the symbol (``function``, ``async_function``,
            or ``class``).
        start_line: The 1-based line number where the symbol begins.
        end_line: The 1-based line number where the symbol ends.
        docstring: The symbol's docstring, or ``None`` if absent.
        source_code: The exact (or best-effort) source code of the symbol.
        parent_class: Name of the enclosing class, or ``None``.
        decorators: Tuple of decorator expression strings.
    """

    name: str
    symbol_type: SymbolType
    start_line: int
    end_line: int
    docstring: str | None
    source_code: str
    parent_class: str | None
    decorators: tuple[str, ...]


@dataclass(frozen=True)
class ParsedFile:
    """Represents the parsed contents of a Python file.

    Attributes:
        file_metadata: Metadata about the parsed file.
        module_docstring: The module-level docstring, or ``None``.
        imports: Tuple of import statements found in the file.
        symbols: Tuple of :class:`CodeSymbol` objects extracted from the file.
    """

    file_metadata: FileMetadata
    module_docstring: str | None
    imports: tuple[str, ...]
    symbols: tuple[CodeSymbol, ...]


class _SymbolExtractor(ast.NodeVisitor):
    """AST visitor that extracts symbols and imports from a Python module."""

    def __init__(self, source: str, source_lines: list[str]) -> None:
        self.source = source
        self.source_lines = source_lines
        self.symbols: list[CodeSymbol] = []
        self.imports: list[str] = []
        self._class_stack: list[str] = []

    def _get_source(self, node: ast.AST) -> str:
        """Extract the source code segment for an AST node.

        Tries :func:`ast.get_source_segment` first for an exact match,
        falls back to :func:`ast.unparse`, and finally line-based slicing.

        Args:
            node: The AST node whose source is required.

        Returns:
            The source code string for the node.
        """
        segment = ast.get_source_segment(self.source, node)
        if segment is not None:
            return segment
        try:
            return ast.unparse(node)
        except Exception:
            start = node.lineno - 1 if node.lineno else 0
            end = getattr(node, "end_lineno", node.lineno)
            return "\n".join(self.source_lines[start:end])

    def _get_decorators(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> tuple[str, ...]:
        """Extract decorator names from an AST node.

        Args:
            node: A function, async function, or class definition node.

        Returns:
            Tuple of decorator expression strings.
        """
        return tuple(ast.unparse(d) for d in node.decorator_list)

    def visit_Import(self, node: ast.Import) -> None:
        """Record an ``import`` statement."""
        self.imports.append(ast.unparse(node))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Record a ``from ... import`` statement."""
        self.imports.append(ast.unparse(node))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Visit a class definition and extract its metadata."""
        self._add_symbol(node, "class")
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Visit a function definition and extract its metadata."""
        self._add_symbol(node, "function")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Visit an async function definition and extract its metadata."""
        self._add_symbol(node, "async_function")
        self.generic_visit(node)

    def _add_symbol(self, node: ast.AST, symbol_type: SymbolType) -> None:
        """Create a :class:`CodeSymbol` and append it to the collection.

        Args:
            node: The AST node representing the symbol.
            symbol_type: The type of the symbol.
        """
        end_line = getattr(node, "end_lineno", node.lineno)
        parent = self._class_stack[-1] if self._class_stack else None
        symbol = CodeSymbol(
            name=node.name,
            symbol_type=symbol_type,
            start_line=node.lineno,
            end_line=end_line,
            docstring=ast.get_docstring(node),
            source_code=self._get_source(node),
            parent_class=parent,
            decorators=self._get_decorators(node),
        )
        self.symbols.append(symbol)


def parse_file(file_path: Path | str, repo_root: Path | str | None = None) -> ParsedFile:
    """Parse a Python source file and extract structured metadata.

    Handles syntax errors, empty files, and encoding issues gracefully.

    Args:
        file_path: Absolute or relative path to the Python file.
        repo_root: Repository root used to compute ``relative_path``.  When
            omitted the bare file name is used.  Passing the root matters for
            indexing: chunk IDs are derived from ``relative_path``, so two
            same-named files in different packages (a very common layout —
            ``api/models.py`` and ``core/models.py``) would otherwise produce
            colliding IDs and identical, wrong module names.

    Returns:
        A :class:`ParsedFile` containing file metadata, imports, and symbols.

    Raises:
        ParserError: If the file cannot be read or parsed.
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise ParserError(f"File not found: {path}")
    if not path.is_file():
        raise ParserError(f"Path is not a file: {path}")

    try:
        source = path.read_text(encoding="utf-8")
        source = source.lstrip("\ufeff")  # Strip UTF-8 BOM if present
        stat = path.stat()
    except UnicodeDecodeError as exc:
        raise ParserError(f"Failed to decode file {path}: {exc}") from exc
    except OSError as exc:
        raise ParserError(f"Failed to read file {path}: {exc}") from exc

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ParserError(f"Failed to parse file {path}: {exc}") from exc

    extractor = _SymbolExtractor(source, source.splitlines())
    extractor.visit(tree)

    module_doc = None
    body = tree.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        module_doc = body[0].value.value

    relative_path = path.name
    if repo_root is not None:
        try:
            relative_path = str(path.relative_to(Path(repo_root).resolve()))
        except ValueError:
            # File lives outside the given root; the bare name is the best we
            # can do, and it is still a valid (if less precise) identifier.
            logger.debug("%s is outside repo root %s", path, repo_root)

    file_metadata = FileMetadata(
        file_path=str(path),
        relative_path=relative_path,
        file_name=path.name,
        size=stat.st_size,
        last_modified=datetime.fromtimestamp(stat.st_mtime),
    )

    return ParsedFile(
        file_metadata=file_metadata,
        module_docstring=module_doc,
        imports=tuple(extractor.imports),
        symbols=tuple(extractor.symbols),
    )
