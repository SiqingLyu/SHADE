#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interface to the private/compiled shadow core.

The public GitHub repository intentionally does NOT contain the implementation of
``project_shadows_graphical``. Users should install a precompiled wheel that
provides a Python module named ``shadow_core`` with this function:

    shadow_core.project_shadows_graphical(height, sun_vector, dx, dy=None, ...)

"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable


class ShadowCoreNotInstalled(RuntimeError):
    """Raised when the private shadow core wheel has not been installed."""


@lru_cache(maxsize=1)
def get_projector() -> Callable[..., Any]:
    """
    Load the private shadow projection function from the installed wheel.

    Expected compiled/private package API:
        module: shadow_core
        function: project_shadows_graphical
    """

    try:
        from shadow_core import project_shadows_graphical as projector
    except ModuleNotFoundError as exc:
        raise ShadowCoreNotInstalled(
            "The private compiled shadow core is not installed.\n\n"
            "Download a matching shadow_core-*.whl asset from GitHub Release "
            "or obtain it from the project owner, place it in wheels/, then run:\n"
            "  pip install wheels/shadow_core-0.1.0-<python-tag>-<platform-tag>.whl\n\n"
            "The public GitHub demo intentionally excludes the source implementation "
            "of the core projection algorithm. See README.md and docs/CORE_API.md."
        ) from exc

    if not callable(projector):
        raise ShadowCoreNotInstalled(
            "Package 'shadow_core' was found, but it does not expose a callable "
            "project_shadows_graphical(...) function. Please reinstall the wheel."
        )

    return projector


def project_shadows_graphical(*args: Any, **kwargs: Any) -> Any:
    """
    Forward a projection request to the private compiled core.

    This wrapper keeps the public demo stable while allowing the core algorithm
    to be distributed as a closed binary wheel.
    """

    return get_projector()(*args, **kwargs)
