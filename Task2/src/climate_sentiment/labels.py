"""Canonical sentiment class definitions for the 4-class climate dataset."""

from __future__ import annotations

RAW_TO_INDEX: dict[int, int] = {-1: 0, 0: 1, 1: 2, 2: 3}
INDEX_TO_RAW: dict[int, int] = {v: k for k, v in RAW_TO_INDEX.items()}

CLASS_NAMES: list[str] = ["Anti", "Neutral", "Pro", "News"]
RAW_TO_NAME: dict[int, str] = {-1: "Anti", 0: "Neutral", 1: "Pro", 2: "News"}
NAME_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "Anti": "Rejects or dismisses man-made climate change.",
    "Neutral": "Neither supports nor opposes belief in man-made climate change.",
    "Pro": "Supports belief in man-made climate change or urges action.",
    "News": "Links to or reports factual news about climate change.",
}

CLASS_COLORS: dict[str, str] = {
    "Anti": "#C24A32",
    "Neutral": "#8A8273",
    "Pro": "#1E5C45",
    "News": "#2B5B84",
}

NUM_CLASSES = len(CLASS_NAMES)
