"""Chapter 10: the listing tax. What every model call pays for having skills, read
or not: the harness's fixed instructions plus one entry per skill.

Offline, the section is measured as the model receives it on a scripted run, beside
the bodies it lists. From run files, the tax is read from the model's own usage: the
first main-agent call's input tokens with skills, less the same incident's without.
Inlining the bodies and a lean template are computed from those, never run.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from inquest.skills import (
    LOCKFILE,
    MOUNT,
    ROOT,
    SECTION,
    Lock,
    body,
    install,
    section_parts,
)

# A short template with the three slots the middleware requires: computed, not run.
LEAN_TEMPLATE = (
    "## Skills\n\n{skills_locations}{skills_load_warnings}\n\n"
    "Read a skill's file with read_file when the incident involves its service.\n\n"
    "{skills_list}"
)
GRADES = ("easy", "medium", "hard", "INC-013")


def measured(lockfile: str | None = None) -> dict[str, Any]:
    """The skills section a scripted run's model received, the entries it lists, and
    the bodies behind them, all in characters."""
    from deepagents.middleware.skills import SkillsMiddleware

    from inquest.skills_drill import _model, _plain

    held = Lock.load(ROOT / (lockfile or LOCKFILE))
    files = install(held)
    model = _model()
    agent, state = _plain(model, files)
    agent.invoke(state)
    system = model.systems()[0]
    section = system[system.index(SECTION) :]
    start = section.index("**Available Skills:**\n\n") + len(
        "**Available Skills:**\n\n"
    )
    listed = section[start : section.index("\n\n**How to Use Skills", start)]
    entries = [e for e in listed.split("\n- **") if e]
    bodies = {
        p.split("/")[2]: body(t) for p, t in files.items() if p.endswith("/SKILL.md")
    }
    inline = "\n\n".join(f"### {n}\n\n{b}" for n, b in sorted(bodies.items()))
    lean = LEAN_TEMPLATE.format(
        # The locations line needs no backend: it formats the sources only.
        skills_locations=SkillsMiddleware(
            backend=cast(Any, None), sources=[MOUNT]
        )._format_skills_locations(),
        skills_load_warnings="",
        skills_list=listed,
    )
    return {
        "lock": held.hash,
        **section_parts(system),
        "entry_sizes": [len(e) + (0 if i == 0 else 4) for i, e in enumerate(entries)],
        "bodies": [len(b) for b in bodies.values()],
        "inline": len(inline),
        "lean": len(lean),
    }


def offline_lines(lockfile: str | None = None) -> list[str]:
    m = measured(lockfile)
    n, bodies = m["entries"], sum(m["bodies"])
    even = (m["fixed"] + m["entry_chars"]) / n
    return [
        (
            f"the listing tax at the pin, offline: SkillsMiddleware's default template, "
            f"{n} skills (lock {m['lock']})"
        ),
        f"section: {m['chars']:,} characters in the system message of every main-agent call",
        f"  fixed text: {m['fixed']:,} (the template and its source line)",
        (
            f"  {n} entries: {m['entry_chars']:,}, {min(m['entry_sizes'])} to "
            f"{max(m['entry_sizes'])} each (name, description, path)"
        ),
        (
            f"bodies: {n}, {bodies:,} characters (SKILL.md without its frontmatter), "
            f"{min(m['bodies'])} to {max(m['bodies'])} each"
        ),
        f"the section is {m['chars'] / bodies:.2f} times the {n} bodies it lists",
        "computed, not run:",
        (
            f"  inline: the {n} bodies in the system prompt with a heading each, "
            f"{m['inline']:,} characters per call"
        ),
        (
            f"  lean template: {m['lean']:,} characters per call "
            f"({m['lean'] - m['entry_chars']:,} fixed)"
        ),
        (
            f"  break-even: listing beats inlining per call only when the bodies average "
            f"more than ({m['fixed']:,} + {m['entry_chars']:,}) / {n} = {even:,.0f} "
            f"characters; these average {bodies / n:,.0f}"
        ),
    ]


def _first_main(record: Mapping[str, Any]) -> int:
    return next(
        (
            int(t["input_tokens"])
            for t in record.get("trajectory") or []
            if t.get("agent") == "main"
        ),
        0,
    )


def _main_calls(record: Mapping[str, Any]) -> int:
    return sum(1 for t in record.get("trajectory") or [] if t.get("agent") == "main")


def _grade(incident: str) -> str:
    from inquest.diff import grade_of

    return "INC-013" if incident == "INC-013" else grade_of(incident)


def _named(incident: str) -> set[str]:
    """The services the incident names, and the labelled components."""
    import yaml

    from inquest.fixtures import FIXTURES, load_label

    meta = yaml.safe_load(
        (
            FIXTURES / "tenants" / "halyard" / "incidents" / incident / "incident.yml"
        ).read_text(encoding="utf-8")
    )
    label = load_label(incident)
    return set(meta.get("services_named") or []) | {
        str(c.get("component")) for c in label.get("root_causes") or []
    }


def _ok(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    from inquest.records import scored

    return [
        r
        for r in scored([dict(r) for r in records])
        if not r.get("error")
        and r.get("arm") != "sentinel"
    ]


def _med(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def live_lines(
    base: Sequence[Mapping[str, Any]],
    arm: Sequence[Mapping[str, Any]],
    section_chars: int,
    inline_chars: int,
    lean_chars: int,
) -> list[str]:
    """R5: the listing tax and the reads, per grade with n, from two run files."""
    base, arm = _ok(base), _ok(arm)
    incidents = sorted({r["incident"] for r in arm} & {r["incident"] for r in base})
    delta = {
        i: _med([_first_main(r) for r in arm if r["incident"] == i])
        - _med([_first_main(r) for r in base if r["incident"] == i])
        for i in incidents
    }
    rows: dict[str, dict[str, list[float]]] = {g: {} for g in GRADES}
    reads: dict[str, int] = {}
    matched = total = with_read = 0
    for r in arm:
        if r["incident"] not in delta:
            continue
        row = rows[_grade(r["incident"])]
        tax = delta[r["incident"]] * _main_calls(r)
        skill_reads = (r.get("skills") or {}).get("reads") or []
        for key, value in (
            ("delta", delta[r["incident"]]),
            ("calls", _main_calls(r)),
            ("tax", tax),
            ("share", tax / r["input_tokens"] if r["input_tokens"] else 0.0),
            ("reads", len(skill_reads)),
        ):
            row.setdefault(key, []).append(value)
        with_read += bool(skill_reads)
        named = _named(r["incident"])
        for x in skill_reads:
            reads[x["skill"]] = reads.get(x["skill"], 0) + 1
            total += 1
            matched += x["skill"] in named
    per_char = _med(list(delta.values())) / section_chars if section_chars else 0.0
    lines = [
        (
            f"the listing tax from runs: {len(arm)} skills runs, {len(base)} baseline runs, "
            f"{len(incidents)} incidents; section {section_chars:,} characters"
        )
    ]
    for g in GRADES:
        v = rows[g]
        if not v:
            continue
        lines.append(
            f"  {g:<8} n={len(v['tax']):<3} first-call delta {_med(v['delta']):+,.0f} tokens; "
            f"main calls {_med(v['calls']):.0f}; tax per run {_med(v['tax']):,.0f} tokens "
            f"({_med(v['share']):.1%} of input); reads per run {_med(v['reads']):.0f}"
        )
    lines += [
        (
            f"runs with a skill read: {with_read} of {len(arm)}; reads {total}, of which "
            f"{matched} matched a service the incident names or the labelled component"
        ),
        "reads by skill: "
        + (
            ", ".join(
                f"{k} {v}"
                for k, v in sorted(reads.items(), key=lambda kv: (-kv[1], kv[0]))
            )
            or "none"
        ),
        (
            f"computed, not run, at {per_char:.3f} tokens per section character: inlining "
            f"the bodies +{inline_chars * per_char:,.0f} tokens per call, the lean template "
            f"+{lean_chars * per_char:,.0f}, the default section +{section_chars * per_char:,.0f}"
        ),
    ]
    return lines


def listing_lines(files: Sequence[str], lockfile: str | None = None) -> list[str]:
    """`inquest listing`: the offline section; with BASELINE and SKILLS@ARM run files,
    the tax from the model's usage too."""
    from inquest.records import read

    lines = offline_lines(lockfile)
    if not files:
        return lines
    if len(files) != 2:
        raise SystemExit(
            "inquest listing takes a baseline file and a skills file (FILE@ARM)"
        )
    m = measured(lockfile)
    loaded = []
    for spec in files:
        f, _, arm = spec.partition("@")
        loaded.append([r for r in read(Path(f)) if not arm or r["arm"] == arm])
    return [
        *lines,
        *live_lines(loaded[0], loaded[1], m["chars"], m["inline"], m["lean"]),
    ]
