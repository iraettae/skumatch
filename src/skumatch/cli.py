"""skumatch command line entry point.

Only the pieces that exist are wired. ``match`` is the headline command and lands
once the index and scorer do (stages 3-4); until then it exits with a clear notice
rather than pretending to work.
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from skumatch import data

app = typer.Typer(add_completion=False, help="Fuzzy product-name matching.")


@app.command()
def download(
    tier: str = typer.Argument("small", help="WDC Block tier: small | medium | large"),
    cache_dir: Path = typer.Option(Path("data/raw"), help="Where to cache the snapshot."),
    force: bool = typer.Option(False, help="Refetch and re-extract even if cached."),
) -> None:
    """Download and verify one WDC Block snapshot tier."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    extracted = data.fetch_tier(tier, cache_dir, force=force)
    typer.echo(f"ready: {extracted}")


@app.command()
def match(
    left: Path = typer.Option(..., "--left", help="Dirty offers CSV."),
    right: Path = typer.Option(..., "--right", help="Catalogue offers CSV."),
    out: Path = typer.Option(..., "--out", help="Output pairs parquet."),
) -> None:
    """Match --left against --right (not implemented yet; stages 3-4)."""
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
