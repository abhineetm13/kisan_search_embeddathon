"""Param 2 Embedding API key, from the environment or a file; never printed, never stored in the repository.

Order: $PARAM_API_KEY (the key itself), then the file named by $PARAM_KEY_FILE, then ./bharatgen_param2_embed in the
repository root (git-ignored).
"""
import os, sys
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "bharatgen_param2_embed"


def load_key():
    key = os.environ.get("PARAM_API_KEY", "").strip()
    if key:
        return key
    path = Path(os.environ.get("PARAM_KEY_FILE", DEFAULT_FILE))
    if path.is_file() and path.read_text().strip():
        return path.read_text().strip()
    sys.exit("No Param 2 Embedding API key: set PARAM_API_KEY=<key>, or PARAM_KEY_FILE=<path to a file holding it>, "
             f"or put the key in {DEFAULT_FILE}")
