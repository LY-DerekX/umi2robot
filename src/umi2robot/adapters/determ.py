"""Configured Determ MCAP ingestion with explicit marker-pose validity.

Consumes already-computed marker poses, widths and images. The adapter does
not estimate AprilTag poses or assume a common sensor clock from topic names.
"""
from __future__ import annotations

from .mcap import McapAdapter


class DetermAdapter(McapAdapter):
    name = "determ"

    def mappings(self):
        streams = super().mappings()
        for name, spec in streams.items():
            if spec.get("kind") == "pose" and not spec.get("valid_field"):
                raise ValueError(f"{name}: Determ marker-derived poses require valid_field to mark lost tracking")
        return streams
