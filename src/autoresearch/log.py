from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from threading import Lock

_LOG_LOCK = Lock()


def emit(run_dir: Path | None, message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {message}\n"
    with _LOG_LOCK:
        sys.stderr.write(line)
        sys.stderr.flush()
        if run_dir is not None:
            with (run_dir / "campaign.log").open("a", encoding="utf-8") as handle:
                handle.write(line)
