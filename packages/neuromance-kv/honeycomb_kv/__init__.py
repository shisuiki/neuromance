"""Backward-compatibility shim for `honeycomb_kv` (renamed to `neuromance_kv`)."""

from neuromance_kv import register

__all__ = ["register"]
