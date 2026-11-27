# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Lida
"""Blender addon entry point for Lida Retopo & Bake.

Safe to import outside Blender or during CLI execution without side effects.
"""

from __future__ import annotations

bl_info = {
    "name": "Lida Retopo & Bake",
    "author": "Lida",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Lida Retopo",
    "description": (
        "Non-destructive import, part classification, parametric anime face/mouth "
        "retopology, shrinkwrap, clean UV atlas packing, Cycles group baking, "
        "structural audit, and verification preview rendering."
    ),
    "warning": "",
    "doc_url": "https://github.com/Lida-V/lida-retopo-bake-Skills",
    "category": "Mesh",
}


def register() -> None:
    """Register Blender UI panels, property groups, and operators."""
    from . import ui_panel

    ui_panel.register()


def unregister() -> None:
    """Unregister Blender UI panels, property groups, and operators."""
    from . import ui_panel

    ui_panel.unregister()
