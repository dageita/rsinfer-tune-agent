"""Versioned, bundled proposal guidance for the external model."""
from pathlib import Path

_SKILLS = ("measured-iteration", "gpu-bottlenecks", "serving-impact")


def skill_names():
    return frozenset(_SKILLS)


def load_skills(names):
    root = Path(__file__).with_name("skills")
    return {name: (root / f"{name}.md").read_text(encoding="utf-8") for name in names}
