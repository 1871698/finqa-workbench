import os
from pathlib import Path

ROOT = Path(os.environ.get("FINQA_ROOT", Path.cwd())).resolve()
