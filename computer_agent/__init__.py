"""Computer and NES game agents."""

from __future__ import annotations

import contextlib
import io
import sys


def _import_gym_quietly() -> None:
    """Import legacy ``gym`` (pulled in by nes-py) without its deprecation banner.

    gym 0.26 prints a multi-line "Gym has been unmaintained" notice to stderr on
    import, once per process, so every parallel training worker repeats it.
    nes-py only uses gym's Env base class, so the notice does not apply here.
    """
    if "gym" in sys.modules:
        return
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            import gym  # noqa: F401
        except ImportError:
            pass


_import_gym_quietly()
