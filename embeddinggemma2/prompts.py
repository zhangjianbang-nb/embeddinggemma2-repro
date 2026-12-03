"""Task instruction prefixes from Appendix A of the paper.

Asymmetric tasks format queries and targets differently; symmetric tasks use
the same prefix for both.  ``title: none`` is used when a document has no
title, matching the paper's convention.
"""

from __future__ import annotations

from typing import Optional

TASK_INSTRUCTIONS = {
    "search result": {
        "query": "task: search result | query: {text}",
        "target": "title: {title} | text: {text}",
        "symmetric": False,
    },
    "question answering": {
        "query": "task: question answering | query: {text}",
        "target": "title: {title} | text: {text}",
        "symmetric": False,
    },
    "fact checking": {
        "query": "task: fact checking | query: {text}",
        "target": "title: {title} | text: {text}",
        "symmetric": False,
    },
    "code retrieval": {
        "query": "task: code retrieval | query: {text}",
        "target": "title: {title} | text: {text}",
        "symmetric": False,
    },
    "classification": {
        "query": "task: classification | query: {text}",
        "target": "task: classification | query: {text}",
        "symmetric": True,
    },
    "clustering": {
        "query": "task: clustering | query: {text}",
        "target": "task: clustering | query: {text}",
        "symmetric": True,
    },
    "sentence similarity": {
        "query": "task: sentence similarity | query: {text}",
        "target": "task: sentence similarity | query: {text}",
        "symmetric": True,
    },
}

# Short aliases used by the CLI and HTTP server.
TASK_ALIASES = {
    "retrieval": "search result",
    "search": "search result",
    "qa": "question answering",
    "fact": "fact checking",
    "code": "code retrieval",
    "classify": "classification",
    "cluster": "clustering",
    "similarity": "sentence similarity",
    "sts": "sentence similarity",
}


def resolve_task(task: str) -> str:
    task = task.strip().lower()
    task = TASK_ALIASES.get(task, task)
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(
            f"unknown task {task!r}; choose from {sorted(TASK_INSTRUCTIONS)}"
        )
    return task


def format_query(text: str, task: str = "search result") -> str:
    """Apply the query-side task instruction."""

    task = resolve_task(task)
    return TASK_INSTRUCTIONS[task]["query"].format(text=text)


def format_target(
    text: str,
    task: str = "search result",
    title: Optional[str] = None,
) -> str:
    """Apply the target-side task instruction (title defaults to ``none``)."""

    task = resolve_task(task)
    template = TASK_INSTRUCTIONS[task]["target"]
    return template.format(text=text, title=title if title else "none")


def format_symmetric(text: str, task: str = "sentence similarity") -> str:
    """Apply a symmetric task instruction to any input."""

    task = resolve_task(task)
    if not TASK_INSTRUCTIONS[task]["symmetric"]:
        raise ValueError(f"task {task!r} is asymmetric; use format_query/format_target")
    return TASK_INSTRUCTIONS[task]["query"].format(text=text)


__all__ = [
    "TASK_ALIASES",
    "TASK_INSTRUCTIONS",
    "format_query",
    "format_symmetric",
    "format_target",
    "resolve_task",
]
