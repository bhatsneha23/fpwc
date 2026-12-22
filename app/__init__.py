"""Keep python -m app.check and app.main:app working from the repository root."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "fpwc-updated" / "app")]
