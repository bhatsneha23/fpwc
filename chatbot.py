"""Launch the terminal chatbot from the repository root."""
from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parent / "fpwc-updated" / "chatbot.py"), run_name="__main__")
