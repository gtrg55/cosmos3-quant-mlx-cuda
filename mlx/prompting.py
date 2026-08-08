#!/usr/bin/env python3
"""Structured Cosmos3 prompts shared by single-image and batch entry points."""

from __future__ import annotations

import math
from typing import Any


def structured_prompt(
    caption: str,
    *,
    height: int,
    width: int,
    context: str = "Game-development concept art",
    artistic_style: str = "Cohesive premium game concept art",
) -> dict[str, Any]:
    divisor = math.gcd(width, height)
    aspect_ratio = f"{width // divisor},{height // divisor}"
    return {
        "subjects": [{"description": caption, "relationship": "Primary visual focus"}],
        "subject_details": {"production_goal": context},
        "background_setting": "A setting appropriate to the described game scene, with clear readable silhouettes.",
        "lighting": {
            "conditions": "Cinematic game-key-art lighting",
            "direction": "Motivated directional key light with controlled fill",
            "shadows": "Readable form-defining shadows",
            "illumination_effect": "Separates the focal subject from the environment",
        },
        "aesthetics": {
            "composition": "Strong production-ready composition with one clear focal hierarchy",
            "color_scheme": "A controlled cohesive palette shared across the asset batch",
            "mood_atmosphere": "Immersive, dramatic, and readable",
            "patterns": "Natural material detail without visual noise",
        },
        "cinematography": {
            "framing": "Purposeful game concept-art framing",
            "camera_angle": "Natural cinematic perspective",
            "depth_of_field": "Controlled depth of field",
            "focus": "Sharp focus on the primary subject",
            "lens_focal_length": "35mm",
        },
        "style_medium": "Digital illustration",
        "artistic_style": artistic_style,
        "context": context,
        "text_and_signage_elements": [],
        "comprehensive_t2i_caption": caption,
        "resolution": {"H": height, "W": width},
        "aspect_ratio": aspect_ratio,
    }
