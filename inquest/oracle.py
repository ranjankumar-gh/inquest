"""The oracle: a report against its incident's label, by string match, with no model judging."""

from __future__ import annotations

import json
import re
from typing import Any


def _objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object in TEXT that parses, outermost ones included, in order of their start."""
    out = []
    for m in re.finditer(r"\{", text):
        depth = 0
        for i in range(m.start(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    obj = json.loads(text[m.start():i + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict):
                    out.append(obj)
                break
    return out


def parse_report(text: str) -> dict[str, Any] | None:
    """The reply's report: the last object with root_causes, else the last flat one with a category.

    The inner root-cause objects also carry a category, so a report object always wins over them;
    otherwise the report's evidence list would be lost.
    """
    objects = _objects(text)
    full = [o for o in objects if "root_causes" in o]
    if full:
        return full[-1]
    flat = [o for o in objects if "category" in o]
    if flat:
        obj = flat[-1]
        return {"root_causes": [{k: obj.get(k) for k in ("category", "component", "summary")}], **obj}
    return None


def score(report: dict[str, Any] | None, label: dict[str, Any]) -> dict[str, bool]:
    """correct: each labelled cause is matched by its own report entry, with the cause's component
    and one of its accepted categories (a cause's own `accepted` list, else the label's).
    cites_evidence: the report names at least one of the label's evidence anchors."""
    if report is None:
        return {"correct": False, "cites_evidence": False, "parsed": False}
    found = [(str(c.get("category", "")).strip(), str(c.get("component", "")).strip())
             for c in report.get("root_causes") or [] if isinstance(c, dict)]
    unused = list(found)
    correct = True
    for cause in label["root_causes"]:
        accepted = set(cause.get("accepted") or label["accepted_categories"])
        if len(label["root_causes"]) > 1 and not cause.get("accepted"):
            accepted = {cause["category"]}          # with several causes, each is named by its own category
        hit = next((f for f in unused if f[0] in accepted and f[1] == cause["component"]), None)
        if hit is None:
            correct = False
            break
        unused.remove(hit)
    blob = json.dumps(report.get("evidence", []))
    cites = any(a["file"] in blob or (a["match"] and a["match"] in blob) for a in label["evidence"])
    return {"correct": correct, "cites_evidence": cites, "parsed": True}
