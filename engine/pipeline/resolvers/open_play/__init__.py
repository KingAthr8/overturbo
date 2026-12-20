"""Layered Open-Play resolver package (Phase 1).

Intentionally keeps no eager imports of Layer 2-4 modules so that
defense_behavior.py -> open_play_primitives -> open_play.primitives never
triggers a circular import through __init__.py.
"""
