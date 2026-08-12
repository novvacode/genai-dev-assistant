"""Command line interface for the GenAI Developer Productivity Assistant.

Commands:
    index     Build the search index for a repository.
    run       Generate docstrings, unit tests, or a code review for a file.
    info      Show the resolved configuration.
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from app.services.generator import VALID_TASKS, GenerationError, generate

cli = typer.Typer(
    help="Repository-aware docstring, test, and code-review generation.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

#: Tasks whose output is source code and should be syntax-highlighted.
_CODE_TASKS = {"docstring", "tests"}


def _configure_logging(verbose: bool) -> None:
    """Send library logs to stderr at the requested level."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)-8s %(name)s: %(message)s",
    )


@cli.command()
def index(
    repo: str = typer.Argument(..., help="Path to the repository to index"),
    no_vectors: bool = typer.Option(
        False,
        "--no-vectors",
        help="Only write chunk metadata; skip embeddings and the FAISS index.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
) -> None:
    """Build the search index a repository needs for `run --repo`.

    Without this step there is no vector index to retrieve from, and
    `run --repo` will tell you to come back here.
    """
    _configure_logging(verbose)

    repo_path = Path(repo)
    if not repo_path.is_dir():
        console.print(f"[bold red]Not a directory:[/bold red] {repo}")
        raise typer.Exit(code=2) from None

    from app.indexing.indexer import IndexingError, RepositoryIndexer

    console.print(f"[bold cyan]Indexing[/bold cyan] {repo_path.resolve()}")
    if not no_vectors:
        console.print("[dim]Loading the embedding model may take a moment...[/dim]")

    try:
        indexer = RepositoryIndexer(build_vectors=not no_vectors)
        stats = indexer.index_repository(repo_path)
    except IndexingError as exc:
        console.print(f"[bold red]Indexing failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Index summary", show_header=False)
    table.add_row("Repository", stats["repository"])
    table.add_row("Files scanned", str(stats["scanned_files"]))
    table.add_row("Files parsed", str(stats["parsed_files"]))
    table.add_row("Files failed", str(stats["failed_files"]))
    table.add_row("Chunks", str(stats["total_chunks"]))
    table.add_row("Index directory", stats["index_dir"])

    vectors = stats["vector_index"]
    if vectors.get("built"):
        table.add_row("Vectors", f"{vectors['vector_count']} (dim {vectors['dimension']})")
        table.add_row("Embedding model", vectors["embedding_model"])
    else:
        table.add_row("Vectors", f"not built ({vectors.get('reason', 'unknown')})")

    table.add_row("Duration", f"{stats['duration_seconds']}s")
    console.print(table)


@cli.command()
def run(
    file: str = typer.Argument(..., help="Path to the Python file"),
    task: str = typer.Option("review", help=f"One of: {', '.join(VALID_TASKS)}"),
    repo: str | None = typer.Option(
        None,
        "--repo",
        help="Repository with an index built by `index`, for extra context.",
    ),
    no_cache: bool = typer.Option(
        False, "--no-cache", help="Bypass the cache and force a fresh model call."
    ),
    output: str | None = typer.Option(
        None, "--output", "-o", help="Write the result to a file instead of stdout."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging"),
) -> None:
    """Generate a docstring rewrite, unit tests, or a code review."""
    _configure_logging(verbose)
    task = task.lower()

    if task not in VALID_TASKS:
        console.print(f"[bold red]Invalid task:[/bold red] {task}")
        console.print(f"[yellow]Available tasks: {', '.join(VALID_TASKS)}[/yellow]")
        # Exit non-zero: a bare `typer.Exit()` reports success, so scripts and
        # CI steps wrapping this command could not detect the failure.
        raise typer.Exit(code=2) from None

    console.print(f"\n[bold cyan]File:[/bold cyan] {file}")
    console.print(f"[bold cyan]Task:[/bold cyan] {task}")
    if repo:
        console.print(f"[bold cyan]Repo:[/bold cyan] {repo}")
    console.print()

    try:
        result = generate(task, file, repo_path=repo, use_cache=not no_cache)
    except FileNotFoundError:
        console.print(f"[bold red]File not found:[/bold red] {file}")
        raise typer.Exit(code=2) from None
    except GenerationError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"[bold red]Unexpected error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if output:
        Path(output).write_text(result, encoding="utf-8")
        console.print(f"[green]Written to {output}[/green]")
        return

    if task in _CODE_TASKS:
        console.print(
            Panel(
                Syntax(result, "python", theme="monokai", line_numbers=True),
                title=f"Generated {task}",
            )
        )
    else:
        console.print(Panel(result, title="Code review"))


@cli.command()
def info() -> None:
    """Show the resolved configuration and the active backends."""
    from app.cache.cache import cache
    from app.config import settings
    from app.providers.factory import available_providers

    table = Table(title="Configuration", show_header=False)
    table.add_row("LLM provider", settings.LLM_PROVIDER)
    table.add_row("Available providers", ", ".join(available_providers()))
    table.add_row("Groq key set", "yes" if settings.GROQ_API_KEY else "no")
    table.add_row("OpenAI key set", "yes" if settings.OPENAI_API_KEY else "no")
    table.add_row("Embedding model", settings.EMBEDDING_MODEL)
    table.add_row("Retrieval top-k", str(settings.RETRIEVAL_TOP_K))
    table.add_row("Index directory name", settings.INDEX_DIRNAME)
    table.add_row("Cache backend", cache.__class__.__name__)
    table.add_row("Cache TTL", str(settings.CACHE_TTL or "no expiry"))
    table.add_row("Allowed root", settings.ALLOWED_ROOT)
    console.print(table)


if __name__ == "__main__":
    cli()
