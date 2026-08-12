"""Scanner module for repository indexing.

This module provides functionality to scan a Python codebase and extract
metadata for all ``.py`` files while ignoring common non-source directories.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

#: Directory names skipped during a scan.
#:
#: Virtual environments and tool caches must be listed here: a ``venv`` inside
#: the repository holds tens of thousands of third-party ``.py`` files, and
#: indexing them would dwarf the project's own code in the vector store while
#: making a scan take minutes instead of seconds.
DEFAULT_IGNORE_PATTERNS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        ".env",
        "virtualenv",
        "site-packages",
        "node_modules",
        "build",
        "dist",
        ".tox",
        ".nox",
        ".eggs",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
        "htmlcov",
    }
)


class RepositoryScanError(Exception):
    """Raised when an error occurs while scanning a repository."""

    pass


@dataclass(frozen=True)
class FileMetadata:
    """Metadata representing a single Python file in a repository.

    Attributes:
        file_path: Absolute path to the file.
        relative_path: Path relative to the repository root.
        file_name: Name of the file including extension.
        size: Size of the file in bytes.
        last_modified: Last modification timestamp as a datetime object.
    """

    file_path: str
    relative_path: str
    file_name: str
    size: int
    last_modified: datetime


class RepositoryScanner:
    """Scans a repository for Python source files and collects metadata.

    This class encapsulates the logic for walking a directory tree,
    ignoring common non-source directories, and extracting file
    metadata for each ``.py`` file found.

    Args:
        repo_path: Absolute or relative path to the repository root.
        ignore_patterns: Optional frozenset of directory/file names to ignore.
            If not provided, :data:`DEFAULT_IGNORE_PATTERNS` is used.

    Raises:
        FileNotFoundError: If ``repo_path`` does not exist.
        NotADirectoryError: If ``repo_path`` is not a directory.
    """

    def __init__(
        self,
        repo_path: str | Path,
        ignore_patterns: frozenset[str] | None = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.ignore_patterns = (
            ignore_patterns if ignore_patterns is not None else DEFAULT_IGNORE_PATTERNS
        )

        if not self.repo_path.exists():
            raise FileNotFoundError(f"Repository path does not exist: {self.repo_path}")
        if not self.repo_path.is_dir():
            raise NotADirectoryError(f"Repository path is not a directory: {self.repo_path}")

    def _is_ignored(self, path: Path) -> bool:
        """Check if any component of the relative path matches an ignore pattern.

        Args:
            path: The path to check (usually absolute under ``repo_path``).

        Returns:
            ``True`` if the path should be ignored, otherwise ``False``.
        """
        try:
            relative = path.relative_to(self.repo_path)
        except ValueError:
            return False
        return any(part in self.ignore_patterns for part in relative.parts)

    def _extract_metadata(self, file_path: Path) -> FileMetadata:
        """Extract metadata from a single file.

        Args:
            file_path: Absolute path to the Python file.

        Returns:
            A :class:`FileMetadata` instance.

        Raises:
            OSError: If the file stat cannot be read.
        """
        stat = file_path.stat()
        return FileMetadata(
            file_path=str(file_path),
            relative_path=str(file_path.relative_to(self.repo_path)),
            file_name=file_path.name,
            size=stat.st_size,
            last_modified=datetime.fromtimestamp(stat.st_mtime),
        )

    def scan_iter(self) -> Iterator[FileMetadata]:
        """Yield metadata for each Python file one at a time.

        Ignores any file whose relative path contains a directory name listed
        in :attr:`ignore_patterns`.

        Yields:
            :class:`FileMetadata` for each discovered ``.py`` file.

        Raises:
            RepositoryScanError: If a filesystem error prevents scanning.
        """
        try:
            for file_path in self.repo_path.rglob("*.py"):
                if self._is_ignored(file_path):
                    continue
                try:
                    yield self._extract_metadata(file_path)
                except OSError as exc:
                    logger.warning("Skipping file due to read error: %s (%s)", file_path, exc)
        except OSError as exc:
            logger.error("Failed to scan repository %s: %s", self.repo_path, exc)
            raise RepositoryScanError(f"Failed to scan repository: {self.repo_path}") from exc

    def scan(self) -> list[FileMetadata]:
        """Recursively scan the repository for Python files.

        Returns:
            A list of :class:`FileMetadata` objects for each ``.py`` file.

        Raises:
            RepositoryScanError: If a filesystem error prevents scanning.
        """
        return list(self.scan_iter())
