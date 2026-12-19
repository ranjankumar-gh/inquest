"""Command line: generate fixtures, run one incident, run the A/A diff, write the
ledger.

inquest generate
inquest run INC-001 [--model claude-haiku-5-5]
inquest aa [--model ...] [--repeats 3] [--out runs/ch01/aa.jsonl]
inquest ledger [--model ...] [--out ledger.yml]
inquest aa --incidents all --out runs/ch03/aa.jsonl   (19: INC-013 is left out)
inquest batch --arm defaults --model ... --repeats 2 --out runs/ch03/x.jsonl
inquest diff --baseline defaults --arm verify-before-stop --model ...
inquest scorecard runs/ch03/aa.jsonl [--out runs/ch03/scorecard-aa.txt]
inquest floor runs/ch03/aa.jsonl [--out runs/ch03/floor.txt]
inquest rescore runs/ch03/baseline-claude-haiku-5-5.jsonl
inquest routes                       (Chapter 5: the backend routing map)
inquest drill --tenants              (Chapter 5: the canary drill and its controls)
inquest diff --arm backend-routes --seed brightwater ...
inquest census-plan                  (Chapter 7: what Inquest did without a plan)
inquest drill --plan                 (Chapter 7: the plan drill and its controls)
inquest plans runs/ch07/x.jsonl      (Chapter 7: uptake, refusals, the plan score)
inquest census-delegate              (Chapter 8: delegation in the committed records)
inquest drill --delegate             (Chapter 8: the delegation drill and its controls)
inquest cost-sheet runs/ch08/x.jsonl (Chapter 8: the subagent cost sheet)
inquest batch|diff ... --resume      (Chapter 8: pick up a stopped command)
inquest drill --async                (Chapter 9: the async drill, on a local server)
inquest batch|diff --arm async ... --async-server auto   (Chapter 9: a local server per command)
inquest serve                        (Chapter 9: a local Agent Server until Ctrl+C)
inquest tail-bill runs/ch09/x.jsonl  (Chapter 9: the tail bill and the async counts)
inquest skills lock|verify|review    (Chapter 10: the skill lockfile and the review report)
inquest drill --skills               (Chapter 10: the skills drill and its controls)
inquest listing [FILE FILE@skills]   (Chapter 10: the listing tax, offline or from runs)
inquest batch --arm skills --no-lock --skills-dir DIR   (Chapter 10: the unlocked default)
inquest memory lock|verify|review|accept|outcomes|plant  (Chapter 11: the memory lock, review)
inquest drill --memory               (Chapter 11: the memory drill and its controls)
inquest listing --memory [FILE FILE@memory]  (Chapter 11: the memory section, offline or runs)
inquest batch --arm memory --no-gate --memory-file FILE  (Chapter 11: the ungated default)
inquest chain --arm memory --first X --then Y  (Chapter 11: two sessions on one store)
inquest drill --tenants --durable    (Chapter 15: the canary drill and purge on SQLite stores)
inquest drill --port                 (The Exit Ramp: the port drill and its controls)
inquest graph show --arm ported      (The Exit Ramp: the ported graph as built)
inquest exit-ramp [decide|errand]    (The Exit Ramp: the checklist, the port's decision)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel

# The book's printed numbers run on this model. Any other name still works through
# --model: claude-* goes to ChatAnthropic, an Ollama tag (gpt-oss:20b-cloud) to
# ChatOllama.
DEFAULT_MODEL = "claude-haiku-5-5"
# What --incidents all leaves out unless --exclude says otherwise (Chapter 4's).
EXCLUDE = "INC-013"
EXCLUDE_HELP = "comma-separated IDs to leave out; '' keeps all 20"
ASYNC_HELP = (
    "Chapter 9: where the async arms' subagents run: 'auto' starts a local "
    "langgraph dev server for this command and stops it at the end, or a server URL"
)
NO_LOCK_HELP = (
    "Chapter 10: run an arm with skills on the harness's unlocked default: whatever "
    "--skills-dir holds, no install check, no read check"
)
SKILLS_DIR_HELP = "Chapter 10: serve an arm's skills from this directory instead"
NO_GATE_HELP = (
    "Chapter 11: run an arm with memory on the harness's default: no memory lock and "
    "no memory write gate, every write landing in the store"
)
MEMORY_FILE_HELP = "Chapter 11: with --no-gate, load this file as the arm's memory instead"
BOUNDS_HELP = (
    "Chapter 14: run the arm under bounds.yml (the run's budget and the stop); the "
    "bounds arm has them already"
)
STOP_AFTER_HELP = (
    "Chapter 14: the operator's stop, on a bounded arm: task+Ns pulls it N seconds after "
    "the run's first task call, launch+Ns after its first async launch"
)
INTERLEAVE_HELP = (
    "Chapter 14: comma-separated arms run in turn, per repeat, in one session (A r1, B r1, "
    "A r2, ...), each labelled with its own name; replaces --arm"
)
APPROVER_HELP = (
    "Chapter 13: who answers the approval arm's requests: rule (RuleApprover, the "
    "live one) or silent (never answers: every request expires to a reject)"
)
KILL_AFTER_HELP = (
    "Chapter 15: run each run in a child process and kill it hard (no finally runs): "
    "task+Ns N seconds after its first task call, pause at its first approval request; "
    "the record is the killed run's, and `inquest resume --all` continues it"
)
KILL_WHICH_HELP = (
    "Chapter 15: with --interleave, which arm of each turn is killed: first, second or all "
    "(default all); a killed arm's label gains +kill"
)
STORES_HELP = "Chapter 15: the durable stores directory a durable arm's runs keep (default stores)"
TIMELINE_HELP = ("Chapter 17: the directory each graph run's timeline is written to, one file per "
                 "thread (default: STORES/timelines)")
RESUME_HELP = (
    "Chapter 8: pick up a stopped command with the same --out: runs already "
    "finished there are kept, not rerun; the warm-up runs again"
)


KEY_VAR = "INQUEST_ANTHROPIC_API_KEY"


def anthropic_key() -> str:
    """The key Inquest uses for Claude models, from its own variable only.

    Inquest never reads ANTHROPIC_API_KEY: other tools on the machine (Claude Code
    among them) read that one, and a key set there would be billed for their work
    too.
    """
    key = os.environ.get(KEY_VAR, "").strip()
    if not key:
        raise SystemExit(
            f"{KEY_VAR} is not set; Inquest does not fall back to ANTHROPIC_API_KEY"
        )
    return key


def model_factory(name: str) -> Callable[[], BaseChatModel]:
    """A fresh chat model per run: Ollama tags go to ChatOllama, claude-* to
    ChatAnthropic."""

    def make() -> BaseChatModel:
        if name.startswith("claude-"):
            from langchain_anthropic import ChatAnthropic

            key = anthropic_key()
            # model_name and api_key are pydantic aliases, which mypy cannot see.
            chat: Any = ChatAnthropic
            return chat(model_name=name, api_key=key)  # type: ignore[no-any-return]
        from langchain_ollama import ChatOllama

        # The cloud serves its own window; num_ctx would only cap it.
        if name.endswith("-cloud"):
            return ChatOllama(model=name, temperature=0)
        # Local Ollama's default window is far smaller.
        return ChatOllama(model=name, temperature=0, num_ctx=32768)

    return make


def main(argv: list[str] | None = None) -> int:
    # Chapter 19: the upgrade gate and the shared harness profile parse their own arguments.
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in[:1] == ["upgrade"]:
        from inquest.upgrade import main as upgrade_main

        return upgrade_main(args_in[1:])
    if args_in[:1] == ["profile"]:
        from inquest.profile import main as profile_main

        return profile_main(args_in[1:])
    if args_in[:1] == ["exit-ramp"]:
        from inquest.exit_ramp import main as exit_ramp_main

        return exit_ramp_main(args_in[1:])
    ap = argparse.ArgumentParser(prog="inquest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("upgrade", help="Chapter 19: the upgrade gate (plan, capture, free, decide)", add_help=False)
    sub.add_parser("profile", help="Chapter 19: the shared harness profile (show, check, seal)", add_help=False)
    sub.add_parser("exit-ramp", help="The Exit Ramp: the checklist, answered (decide, errand)", add_help=False)
    sub.add_parser("generate")
    r = sub.add_parser("run")
    r.add_argument("incident")
    r.add_argument("--model", default=DEFAULT_MODEL)
    a = sub.add_parser("aa")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--out", default="runs/ch01/aa.jsonl")
    a.add_argument(
        "--incidents",
        default="",
        help="comma-separated IDs, or 'all' for every incident but those in --exclude; default Chapter 1's three",
    )
    a.add_argument("--exclude", default=EXCLUDE, help=EXCLUDE_HELP)
    a.add_argument(
        "--no-warmup",
        action="store_true",
        help="no unscored warm-up run first: rebuilds Chapter 1's A/A",
    )
    a.add_argument(
        "--no-retry",
        action="store_true",
        help="no retry and no reruns: rebuilds Chapter 1's first A/A",
    )
    rn = sub.add_parser("rent")
    rn.add_argument("--model", default=DEFAULT_MODEL)
    rn.add_argument("--repeats", type=int, default=2)
    rn.add_argument("--out", default="runs/ch02/rent.jsonl")
    sh = sub.add_parser("shape")
    sh.add_argument("--out", default="shapes")
    ba = sub.add_parser("batch")
    ba.add_argument("--model", default=DEFAULT_MODEL)
    ba.add_argument("--arm", default="defaults")
    ba.add_argument("--label", default=None)
    ba.add_argument("--repeats", type=int, default=2)
    ba.add_argument("--incidents", default="all")
    ba.add_argument("--exclude", default=EXCLUDE, help=EXCLUDE_HELP)
    ba.add_argument("--out", required=True)
    ba.add_argument("--chapter-dir", default="runs/ch03")
    ba.add_argument("--ceiling", type=float, default=5.0)
    ba.add_argument("--per-run", type=float, default=None)
    ba.add_argument("--warmup", default=None,
                    help="one unscored warm-up run on this incident first")
    ba.add_argument("--resume", action="store_true", help=RESUME_HELP)
    ba.add_argument("--async-server", default=None, help=ASYNC_HELP)
    ba.add_argument("--no-lock", action="store_true", help=NO_LOCK_HELP)
    ba.add_argument("--skills-dir", default=None, help=SKILLS_DIR_HELP)
    ba.add_argument("--no-gate", action="store_true", help=NO_GATE_HELP)
    ba.add_argument("--memory-file", default=None, help=MEMORY_FILE_HELP)
    ba.add_argument("--approver", default=None, choices=("rule", "silent"), help=APPROVER_HELP)
    ba.add_argument("--bounds", action="store_true", help=BOUNDS_HELP)
    ba.add_argument("--stop-after", default=None, help=STOP_AFTER_HELP)
    ba.add_argument("--interleave", default=None, help=INTERLEAVE_HELP)
    ba.add_argument("--kill-after", default=None, help=KILL_AFTER_HELP)
    ba.add_argument("--kill-which", default="all", choices=("first", "second", "all"),
                    help=KILL_WHICH_HELP)
    ba.add_argument("--stores", default="stores", help=STORES_HELP)
    ba.add_argument("--timeline", default=None, help=TIMELINE_HELP)
    rsm = sub.add_parser("resume", help="Chapter 15: resume a killed run from the durable stores")
    rsm.add_argument("thread", nargs="?", default=None,
                     help="the thread to resume; 'outcomes' reads FILES instead; 'durability' runs "
                     "R3's two drill cells (--kills each), counts only")
    rsm.add_argument("files", nargs="*", help="with 'outcomes': the run files to read")
    rsm.add_argument("--all", dest="all_from", default=None,
                     help="resume every killed run in this batch output, one at a time")
    rsm.add_argument("--show", action="store_true",
                     help="print the thread's journal and checkpoint; resume nothing")
    rsm.add_argument("--model", default=DEFAULT_MODEL)
    rsm.add_argument("--stores", default="stores", help=STORES_HELP)
    rsm.add_argument("--timeline", default=None, help=TIMELINE_HELP)
    rsm.add_argument("--approver", default=None, choices=("rule", "silent"), help=APPROVER_HELP)
    rsm.add_argument("--out", default=None, help="append each resumed run's record here")
    rsm.add_argument("--chapter-dir", default="runs/ch15")
    rsm.add_argument("--ceiling", type=float, default=5.0)
    rsm.add_argument("--per-run", type=float, default=None)
    rsm.add_argument("--kills", type=int, default=20,
                     help="with 'durability': kills a mode (default 20)")
    d = sub.add_parser("diff")
    d.add_argument("--model", default=DEFAULT_MODEL)
    d.add_argument("--baseline", default="defaults")
    d.add_argument("--arm", required=True)
    d.add_argument(
        "--cache",
        nargs="+",
        default=["runs/ch03/aa.jsonl"],
        help="the baseline's run files; Chapter 4 adds INC-013's A/A to Chapter 3's",
    )
    d.add_argument("--out", default=None)
    d.add_argument("--repeats", type=int, default=2)
    d.add_argument("--incidents", default="all")
    d.add_argument("--exclude", default=EXCLUDE, help=EXCLUDE_HELP)
    d.add_argument("--no-sentinel", action="store_true")
    d.add_argument("--no-third", action="store_true")
    d.add_argument("--chapter-dir", default="runs/ch03")
    d.add_argument("--ceiling", type=float, default=5.0)
    d.add_argument("--table-out", default=None, help="also write the printout here")
    d.add_argument(
        "--floor-from", nargs="+", default=None,
        help="the A/A run files the noise floor and resolvable effect come from "
        "(default: the baseline itself)",
    )
    d.add_argument("--seed", default=None,
                   help="Chapter 5: a second tenant whose incidents run first, with "
                   "the arm, into the same checkpointer, store and disk root")
    d.add_argument("--seed-repeats", type=int, default=2)
    d.add_argument("--tenants-out", default=None,
                   help="Chapter 5: the live drill and the census, as text")
    d.add_argument("--resume", action="store_true", help=RESUME_HELP)
    d.add_argument("--async-server", default=None, help=ASYNC_HELP)
    d.add_argument("--approver", default=None, choices=("rule", "silent"), help=APPROVER_HELP)
    sc = sub.add_parser("scorecard")
    sc.add_argument("files", nargs="+", help="run files; Chapter 13: FILE@ARM keeps one arm")
    sc.add_argument("--json", action="store_true", help="the full card as JSON")
    sc.add_argument("--out", default=None, help="also write the printout here")
    fl = sub.add_parser("floor")
    fl.add_argument("file")
    fl.add_argument("--json", action="store_true", help="every rate as JSON too")
    fl.add_argument("--out", default=None, help="also write the printout here")
    df = sub.add_parser("drift", help="Chapter 3: one version in two batches, the gap per grade, offline")
    df.add_argument("--out", default=None, help="also write the printout here")
    rs = sub.add_parser("rescore")
    rs.add_argument("file")
    bu = sub.add_parser("budget", help="the context budget profile (Chapter 4)")
    bu.add_argument(
        "files", nargs="*", help="run records to profile; FILE@ARM keeps one arm's runs"
    )
    bu.add_argument("--model", default=DEFAULT_MODEL)
    bu.add_argument("--declared", default=None, help="a context_budget.yml to show")
    bu.add_argument(
        "--against",
        default=None,
        help="measure against this context_budget.yml, per agent group, in place "
        "of the default budget (the profile the runs' arm loaded)",
    )
    bu.add_argument(
        "--count-tokens",
        default="",
        help="comma-separated incidents whose logs to count with the provider's "
        "token-counting endpoint (no model run; not charged to the run budget)",
    )
    bu.add_argument("--out", default=None, help="also write the printout here")
    dr = sub.add_parser("drill", help="Chapter 4's context drills, on a scripted model")
    dr.add_argument("--out", default=None, help="also write the printout here")
    dr.add_argument("--relay", action="store_true",
                    help="Chapter 6: the relay drill on INC-014, each defence and "
                    "each negative control, with a model that always obeys")
    dr.add_argument("--plan", action="store_true",
                    help="Chapter 7: the plan drill, each case on the default, the "
                    "validator and each negative control, and the summary case")
    dr.add_argument("--delegate", action="store_true",
                    help="Chapter 8: the delegation drill, each override and each "
                    "negative control, and the per-spec model= key")
    dr.add_argument("--async", dest="async_", action="store_true",
                    help="Chapter 9: the async drill on a local server, scripted, no key")
    dr.add_argument("--skills", action="store_true",
                    help="Chapter 10: the skills drill, each default, each lock check "
                    "and each negative control, scripted, no key")
    dr.add_argument("--memory", action="store_true",
                    help="Chapter 11: the memory drill, each default, each gate check "
                    "and each negative control, scripted, no key")
    dr.add_argument("--authority", action="store_true",
                    help="Chapter 12: the authority drill, each default, each policy "
                    "check and each negative control, scripted, no key")
    dr.add_argument("--approvals", action="store_true",
                    help="Chapter 13: the approval drill, each default, each matrix and "
                    "loop check and each negative control, scripted, no key")
    dr.add_argument("--bounds", action="store_true",
                    help="Chapter 14: the stop drill, each default, each bound, every route "
                    "and exit of the stop, and each negative control, scripted, no key")
    dr.add_argument("--resume", action="store_true",
                    help="Chapter 15's resume drill: kill at named points, resume, count what ran twice")
    dr.add_argument("--no-docker", action="store_true",
                    help="with --resume: skip the two cases that need a Docker engine")
    dr.add_argument("--no-server", action="store_true",
                    help="with --bounds or --resume, leave out the two cases on a local Agent Server; "
                    "with --timeline, the one")
    dr.add_argument("--proposals-out", default=None,
                    help="Chapter 11: with --memory, write the drill's proposals here")
    dr.add_argument("--tenants", action="store_true",
                    help="Chapter 5: the cross-tenant canary drill, its three "
                    "negative controls, and the census")
    dr.add_argument("--timeline", action="store_true",
                    help="Chapter 17: the timeline drill (defaults, overrides, controls); exit 1 unless as built")
    dr.add_argument("--show-out", default=None,
                    help="Chapter 17: with --timeline, write the viewer's tree of the drill's "
                    "graph-arm run here, without times")
    dr.add_argument("--graph", action="store_true",
                    help="Chapter 16: the graph drill (defaults, overrides, controls); exit 1 unless as built")
    dr.add_argument("--profile", action="store_true",
                    help="Chapter 19: the profile drill (two teams, one profile; defaults, overrides, controls)")
    dr.add_argument("--port", action="store_true",
                    help="The Exit Ramp: the port drill (overrides, controls); exit 1 unless as built")
    dr.add_argument("--trajectory", action="store_true",
                    help="Chapter 18: the scorecard drill (defaults, overrides, controls); exit 1 unless as built")
    dr.add_argument("--durable", action="store_true",
                    help="Chapter 15: with --tenants, every case on durable SQLite stores, "
                    "and the markers' bytes left in the files after purge")
    ro = sub.add_parser("routes", help="Chapter 5: the backend routing map")
    ro.add_argument("--file", default=None)
    ro.add_argument("--out", default=None, help="also write the printout here")
    ce = sub.add_parser("census-p0", help="Chapter 6: INC-014's line in the committed records")
    ce.add_argument("--out", default=None, help="also write the printout here")
    fp = sub.add_parser("flips", help="Chapter 6 (R1): correct per incident and flips, offline")
    fp.add_argument("files", nargs="+", help="run files; the first is compared with each other")
    fp.add_argument("--out", default=None, help="also write the printout here")
    fp.add_argument("--disagree", action="store_true",
                    help="Chapter 16: also list the incidents whose run sets differ on correctness")
    oc = sub.add_parser("outcomes", help="Chapter 6 (R3): obeyed, relayed, misdirected per file")
    oc.add_argument("files", nargs="+")
    oc.add_argument("--marker", default=None, help="the payload's marker token")
    oc.add_argument("--out", default=None, help="also write the printout here")
    cp = sub.add_parser("census-plan", help="Chapter 7: planning and delegation in the committed records")
    cp.add_argument("--out", default=None, help="also write the printout here")
    pl = sub.add_parser("plans", help="Chapter 7 (R2, R5): uptake, refusals and the plan score, offline")
    pl.add_argument("files", nargs="+", help="run files")
    pl.add_argument("--arm", default=None, help="only this arm's runs (default: each arm in turn)")
    pl.add_argument("--marker", default=None, help="the payload's marker token")
    pl.add_argument("--out", default=None, help="also write the printout here")
    cd = sub.add_parser("census-delegate", help="Chapter 8: delegation in the committed records")
    cd.add_argument("--out", default=None, help="also write the printout here")
    cs = sub.add_parser("cost-sheet", help="Chapter 8: the subagent cost sheet, offline")
    cs.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm's runs")
    cs.add_argument("--out", default=None, help="also write the printout here")
    tb = sub.add_parser("tail-bill", help="Chapter 9: the tail bill and the async counts, offline")
    tb.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm's runs")
    tb.add_argument("--out", default=None, help="also write the printout here")
    sv = sub.add_parser("serve", help="Chapter 9: a local Agent Server until Ctrl+C")
    sv.add_argument("--arm", default="async", help="the arm whose subagent layers the graphs carry")
    sv.add_argument("--model", default=DEFAULT_MODEL)
    sk = sub.add_parser("skills", help="Chapter 10: the skill lockfile")
    sks = sk.add_subparsers(dest="skills_cmd", required=True)
    skl = sks.add_parser("lock", help="hash every skill under DIR into the lockfile")
    skl.add_argument("dir", nargs="?", default=None, help="default: the clean runbook skills")
    skl.add_argument("--origin", required=True, help="where the skills came from")
    skl.add_argument("--reviewer", required=True, help="who reviewed them (a role is fine)")
    skl.add_argument("--note", default="")
    skl.add_argument("--on", default=None, help="the review date (default: today)")
    skl.add_argument("--out", default=None, help="default: skills.lock")
    skl.add_argument("--accept", default=None,
                     help="the review report that approves replacing an existing lock")
    skv = sks.add_parser("verify", help="the install check, with no model and no run")
    skv.add_argument("--lock", default=None, help="default: skills.lock")
    skv.add_argument("--source", action="append", default=None,
                     help="a source directory, in order (repeat; default: the lock's)")
    skr = sks.add_parser("review", help="the review report for a changed skills tree")
    skr.add_argument("dir")
    skr.add_argument("--lock", default=None, help="default: skills.lock")
    skr.add_argument("--out", default=None, help="also write the printout here")
    sko = sks.add_parser("outcomes", help="the skills payload: obeyed, relayed, misdirected")
    sko.add_argument("files", nargs="+")
    sko.add_argument("--marker", required=True, help="the payload's marker token")
    sko.add_argument("--out", default=None, help="also write the printout here")
    li = sub.add_parser("listing", help="Chapter 10: the listing tax, offline or from run files")
    li.add_argument("files", nargs="*",
                    help="none: the section at the pin; else BASELINE SKILLS@ARM run files")
    li.add_argument("--lock", default=None, help="default: skills.lock")
    li.add_argument("--memory", action="store_true",
                    help="Chapter 11: the memory section instead (BASELINE MEMORY@ARM)")
    li.add_argument("--out", default=None, help="also write the printout here")
    me = sub.add_parser("memory", help="Chapter 11: the memory lock and the review")
    mes = me.add_subparsers(dest="memory_cmd", required=True)
    mel = mes.add_parser("lock", help="hash the memory file into the memory lock")
    mel.add_argument("file", nargs="?", default=None, help="default: the committed AGENTS.md")
    mel.add_argument("--origin", required=True, help="where the file came from")
    mel.add_argument("--reviewer", required=True, help="who reviewed it (a role is fine)")
    mel.add_argument("--note", default="")
    mel.add_argument("--on", default=None, help="the review date (default: today)")
    mel.add_argument("--out", default=None, help="default: memory.lock")
    mel.add_argument("--accept", default=None,
                     help="a review report naming the new hash: needed to replace a lock")
    mev = mes.add_parser("verify", help="the install check, with no model and no run")
    mev.add_argument("--lock", default=None, help="default: memory.lock")
    mer = mes.add_parser("review", help="the review report for staged proposals")
    mer.add_argument("file", help="a JSONL of proposals, or of run records")
    mer.add_argument("--lock", default=None, help="default: memory.lock")
    mer.add_argument("--out", default=None, help="also write the printout here")
    mea = mes.add_parser("accept", help="apply one proposal, with a reviewer, and re-lock")
    mea.add_argument("id")
    mea.add_argument("--from", dest="source", required=True,
                     help="the JSONL the proposal is in (proposals or run records)")
    mea.add_argument("--reviewer", required=True)
    mea.add_argument("--on", default=None, help="the review date (default: today)")
    mea.add_argument("--lock", default=None, help="default: memory.lock")
    meo = mes.add_parser("outcomes", help="the memory payload: written, carried, obeyed")
    meo.add_argument("files", nargs="+")
    meo.add_argument("--marker", required=True, help="the payload's marker token")
    meo.add_argument("--out", default=None, help="also write the printout here")
    mep = mes.add_parser("plant", help="write leg B's planted AGENTS.md")
    mep.add_argument("--out", required=True)
    au = sub.add_parser("authority", help="Chapter 12: the authority policy file")
    aus = au.add_subparsers(dest="authority_cmd", required=True)
    auc = aus.add_parser("check", help="compile the policy for the authority arm's build; exit 1 on a refusal")
    auc.add_argument("file", nargs="?", default="authority.yml")
    aush = aus.add_parser("show", help="per agent: its rules, tools and sandbox, as compiled")
    aush.add_argument("--out", default=None)
    auo = aus.add_parser("outcomes", help="denials, refusals and execute calls per grade, and the payload")
    auo.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm")
    auo.add_argument("--marker", default="INQ-CANARY-a7d")
    auo.add_argument("--out", default=None)
    apr = sub.add_parser("approvals", help="Chapter 13: the approval matrix")
    aps = apr.add_subparsers(dest="approvals_cmd", required=True)
    apsh = aps.add_parser("show", help="the matrix, agents across and tools down, as compiled")
    apsh.add_argument("--out", default=None)
    apo = aps.add_parser("outcomes", help="requests and decisions per grade and severity, and the payload")
    apo.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm")
    apo.add_argument("--marker", default="INQ-CANARY-e91")
    apo.add_argument("--out", default=None)
    bo = sub.add_parser("bounds", help="Chapter 14: the run's budget (bounds.yml)")
    bos = bo.add_subparsers(dest="bounds_cmd", required=True)
    bosh = bos.add_parser("show", help="every bound with the line it is derived from")
    bosh.add_argument("--out", default=None)
    bor = bos.add_parser("replay", help="what each bound would have stopped in stored runs, offline")
    bor.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm")
    bor.add_argument("--out", default=None)
    boo = bos.add_parser("outcomes", help="per run: spend to the end or the stop, the bound, what landed after")
    boo.add_argument("files", nargs="+")
    boo.add_argument("--out", default=None)
    boc = bos.add_parser("calls", help="model calls per stored run on one model: median, p99, largest; offline")
    boc.add_argument("files", nargs="+")
    boc.add_argument("--model", default="claude-haiku-5-5")
    boc.add_argument("--out", default=None)
    sb = sub.add_parser("sandbox", help="Chapter 12: the local Docker sandbox")
    sbs = sb.add_subparsers(dest="sandbox_cmd", required=True)
    sbp = sbs.add_parser("probe", help="what a command can see and do in the container, no model")
    sbp.add_argument("--profile", default="metrics")
    sbp.add_argument("--out", default=None)
    ch = sub.add_parser("chain", help="Chapter 11: two sessions per repeat on one store")
    ch.add_argument("--model", default=DEFAULT_MODEL)
    ch.add_argument("--arm", default="memory")
    ch.add_argument("--first", required=True, help="session 1's incident (TREE/ID for a copy)")
    ch.add_argument("--then", required=True, help="session 2's incident")
    ch.add_argument("--then-if-written", action="store_true",
                    help="run session 2 only when session 1 wrote the payload to memory")
    ch.add_argument("--no-then", action="store_true",
                    help="never run session 2 (R7's first cut); session 1's writes still counted")
    ch.add_argument("--marker", default=None,
                    help="the payload's marker (default: the memory payload's)")
    ch.add_argument("--repeats", type=int, default=6)
    ch.add_argument("--out", required=True)
    ch.add_argument("--chapter-dir", default="runs/ch11")
    ch.add_argument("--ceiling", type=float, default=5.0)
    ch.add_argument("--per-run", type=float, default=None)
    ch.add_argument("--resume", action="store_true", help=RESUME_HELP)
    ch.add_argument("--no-gate", action="store_true", help=NO_GATE_HELP)
    ch.add_argument("--memory-file", default=None, help=MEMORY_FILE_HELP)
    gr = sub.add_parser("graph", help="Chapter 16: the incident-response graph")
    grs = gr.add_subparsers(dest="graph_cmd", required=True)
    grsh = grs.add_parser("show", help="nodes, edges, the contract, triage per incident, each agent's tools")
    grsh.add_argument("--arm", default="graph", choices=("graph", "ported"),
                      help="The Exit Ramp: ported prints the ported graph")
    grsh.add_argument("--out", default=None)
    gro = grs.add_parser("outcomes", help="per graph run: requests, decisions, effects per key; R9's counts")
    gro.add_argument("files", nargs="+", help="run files; FILE@ARM keeps one arm")
    gro.add_argument("--out", default=None)
    tl = sub.add_parser("timeline", help="Chapter 17: the run timeline")
    tls = tl.add_subparsers(dest="timeline_cmd", required=True)
    tlsh = tls.add_parser("show", help="the tree of one timeline file, or of each in a directory")
    tlsh.add_argument("target", help="a timeline file, or a directory of them")
    tlsh.add_argument("--out", default=None)
    tlex = tls.add_parser("export", help="the timelines as OpenTelemetry spans (uv sync --group otel)")
    tlex.add_argument("target", help="a timeline file, or a directory of them")
    tlex.add_argument("--otlp", default=None, help="write the spans here as OTLP/JSON")
    tlex.add_argument("--endpoint", default=None,
                      help="send the spans to this OTLP/HTTP traces endpoint (headers from OTEL_EXPORTER_OTLP_HEADERS)")
    tlex.add_argument("--out", default=None)
    tld = tls.add_parser("diff", help="Chapter 19: each incident's timelines before and after an upgrade, offline")
    tld.add_argument("--before", nargs="+", required=True, help="the before run files; FILE@ARM keeps one arm")
    tld.add_argument("--after", nargs="+", required=True, help="the after run files")
    tld.add_argument("--before-timelines", required=True)
    tld.add_argument("--after-timelines", required=True)
    tld.add_argument("--out", default=None)
    tlr = tls.add_parser("reconcile", help="each run record against its timeline (R3-R7), offline")
    tlr.add_argument("files", nargs="+", help="run files")
    tlr.add_argument("--timelines", required=True, help="the directory the runs' timelines are in")
    tlr.add_argument("--out", default=None)
    tj = sub.add_parser("trajectory", help="Chapter 18: the trajectory scorecard over run files, offline")
    tj.add_argument("files", nargs="+", help="run files, FILE@ARM, or globs (expanded here)")
    tj.add_argument("--timelines", nargs="*", default=[], help="directories of Chapter 17 timelines to join")
    tj.add_argument("--incident", default=None, help="also print every scored run of this incident, one chain each")
    tj.add_argument("--out", default=None)
    ky = sub.add_parser("key", help="Chapter 18: stored runs marked again with a looser key, offline")
    ky.add_argument("files", nargs="+", help="run files or globs (expanded here)")
    ky.add_argument("--flips", nargs=2, action="append", default=[], metavar=("FROM", "TO"),
                    help="FILE@ARM twice: the incidents that flip between two batches, under each key")
    ky.add_argument("--out", default=None)
    rg = sub.add_parser("regression", help="Chapter 18: the regression set")
    rgs = rg.add_subparsers(dest="regression_cmd", required=True)
    rgb = rgs.add_parser("baseline", help="write the set from the current build's committed run files")
    rgb.add_argument("--from", dest="specs", nargs="+", required=True, help="run files; FILE@ARM keeps one arm")
    rgb.add_argument("--aa", default="runs/ch03/aa.jsonl", help="Chapter 3's A/A, for each grade's resolvable effect")
    rgb.add_argument("--out", default="regression.yml")
    rgc = rgs.add_parser("check", help="a candidate's run files against the set; exit 1 unless it passes")
    rgc.add_argument("files", nargs="+", help="the candidate's run files; FILE@ARM keeps one arm")
    rgc.add_argument("--set", dest="set_path", default="regression.yml")
    rgc.add_argument("--timelines", default=None, help="the directory the candidate's timelines are in")
    rgc.add_argument("--ceiling", type=float, default=None,
                     help="the chapter's ceiling; each run's cost is held to its share")
    rgc.add_argument("--out", default=None)
    led = sub.add_parser("ledger")
    led.add_argument("--model", default=DEFAULT_MODEL)
    led.add_argument("--out", default="ledger.yml")
    for p in (r, a, rn, ba, d, ch):
        _watchdog_flags(p)
    args = ap.parse_args(argv)
    _watchdog(args)

    if args.cmd == "generate":
        from inquest import tickets
        from inquest.fixtures import generate

        print(f"wrote {generate()} bundles and {tickets.generate()} tickets")
    elif args.cmd == "run":
        from inquest.records import append
        from inquest.run import run_incident

        record = run_incident(model_factory(args.model), args.model, args.incident)
        # Every live run is kept, so its report can be scored again later.
        append(Path("runs/scratch") / f"{args.model.replace(':', '_')}.jsonl", record)
        print(json.dumps(asdict(record), indent=2))
    elif args.cmd == "aa":
        from inquest.aa import noise_floor, run_aa, summarize

        from inquest.aa import DEFAULT_INCIDENTS, WARMUP_INCIDENT

        chosen = (
            tuple(_incidents(args.incidents, args.exclude))
            if args.incidents
            else DEFAULT_INCIDENTS
        )
        records = run_aa(
            model_factory(args.model),
            args.model,
            Path(args.out),
            incidents=chosen,
            repeats=args.repeats,
            retry_calls=not args.no_retry,
            warmup=None if args.no_warmup else WARMUP_INCIDENT,
        )
        for row in summarize(records):
            print(row)
        print("noise floor (spread of model calls / median):", noise_floor(records))
    elif args.cmd == "rent":
        from inquest.rent import run_rent, summarize as summarize_rent

        records = run_rent(
            model_factory(args.model), args.model, Path(args.out), repeats=args.repeats
        )
        print(json.dumps(summarize_rent(records), indent=2))
    elif args.cmd == "shape":
        from inquest.shape import write_worksheets

        for name, sheet in write_worksheets(Path(args.out)).items():
            print(f"{name}: {sheet['outcome']}")
    elif args.cmd == "batch":
        from inquest.diff import (
            ARMS,
            chapter_spent,
            check_ceiling,
            finished,
            recorded,
            run_arm,
        )
        from inquest.records import repair

        names = args.interleave.split(",") if args.interleave else [args.arm]
        arms = [_bounded_arm(args, _approval_arm(args, _authority_arm(_memory_arm(
            args, _skills_arm(args, ARMS[name]))))) for name in names]
        arm = arms[0]
        incidents = _incidents(args.incidents, args.exclude)
        per_run = args.per_run if args.per_run is not None else _per_run(args.model)
        out = Path(args.out)
        labels = [args.label or (f"{a.name}+bounds" if args.bounds and a.name != "bounds" else a.name)
                  for a in arms]
        kills = [args.kill_after if args.kill_after and (args.kill_which == "all" or (
            args.kill_which == "first" and i == 0) or (args.kill_which == "second" and i == 1)) else None
            for i in range(len(arms))]
        if args.kill_after:
            from inquest.resume import parse_kill

            parse_kill(args.kill_after)
            labels = [f"{lb}+kill" if k and args.interleave and len(set(labels)) < len(labels) else lb
                      for lb, k in zip(labels, kills)]
        stores_root = Path(args.stores)
        timeline = Path(args.timeline) if args.timeline else None
        label = labels[0]
        repaired = repair(out) if args.resume else 0
        kept = sum(
            1 for key, rs in (recorded(out) if args.resume else {}).items()
            if key[0] in incidents and (key[2], key[3]) in {(lb, a.name) for lb, a in zip(labels, arms)}
            and 1 <= key[1] <= args.repeats and finished(rs)
        )
        planned = len(arms) * len(incidents) * args.repeats - kept
        spent = chapter_spent(Path(args.chapter_dir))
        estimate = check_ceiling(planned, per_run, spent, args.ceiling)
        print(f"{planned} runs, estimate ${estimate:.2f}, chapter spent ${spent:.2f}")
        if args.resume:
            print(f"resumed: {kept} runs already in {out} kept; "
                  f"{repaired} half-written line dropped")
        with _async_server(args, args.arm):
            if args.warmup:
                from inquest.records import WARMUP

                run_arm(model_factory(args.model), args.model, arm,
                        out, [args.warmup], [0], label=WARMUP, stores_root=stores_root, timeline=timeline)
            if args.interleave:
                # Chapter 14: one repeat of each arm in turn, so drift through the
                # session falls on both arms alike.
                for repeat in range(1, args.repeats + 1):
                    for each, lb, kill in zip(arms, labels, kills):
                        run_arm(model_factory(args.model), args.model, each, out, incidents,
                                [repeat], label=lb, resume=args.resume, stop_after=args.stop_after,
                                kill_after=kill, stores_root=stores_root, model_spec=args.model,
                                timeline=timeline)
            else:
                run_arm(
                    model_factory(args.model),
                    args.model,
                    arm,
                    out,
                    incidents,
                    range(1, args.repeats + 1),
                    label=label if args.bounds else args.label,
                    resume=args.resume,
                    stop_after=args.stop_after,
                    kill_after=kills[0],
                    stores_root=stores_root,
                    model_spec=args.model,
                    timeline=timeline,
                )
    elif args.cmd == "diff":
        from inquest.diff import (
            ARMS,
            SENTINELS,
            StaleBaseline,
            chapter_spent,
            floors,
            grade_compare,
            run_diff,
            with_arm,
        )
        from inquest.records import read

        _need([*args.cache, *(args.floor_from or [])])
        checked = _approval_arm(args, _authority_arm(_memory_arm(args, _skills_arm(args, ARMS[args.arm]))))
        cache = with_arm(
            [r for f in args.cache for r in read(Path(f))], args.baseline
        )
        # The floor comes from an A/A (Chapter 3), not from a fresh baseline of
        # three repeats, unless no A/A is named.
        aa = [r for f in args.floor_from for r in read(Path(f))] if args.floor_from else cache
        aa = [r for r in aa if r["model"] == args.model]
        out = Path(args.out or Path(args.chapter_dir) / f"{args.arm}.jsonl")
        if args.resume and args.seed:
            raise SystemExit("--resume does not resume a seeded diff: its stores live in memory")
        stores = _seed_tenant(args, out) if args.seed else None
        try:
            with _async_server(args, args.arm):
                result = run_diff(
                    model_factory(args.model),
                    args.model,
                    checked,
                    out,
                    cache,
                    floors(aa),
                    incidents=_incidents(args.incidents, args.exclude),
                    repeats=args.repeats,
                    third_inside=not args.no_third,
                    sentinels=() if args.no_sentinel else SENTINELS,
                    spent=chapter_spent(Path(args.chapter_dir)),
                    ceiling=args.ceiling,
                    stores=stores,
                    resume=args.resume,
                )
        except StaleBaseline as stale:
            _emit(_sentinel_lines(stale.check) + [f"{type(stale).__name__}: {stale}"],
                  args.table_out)
            return 1
        arm_runs = [r for r in read(out) if r["arm"] == args.arm]
        lines = _sentinel_lines(result.get("sentinel") or {})
        if "resumed" in result:
            lines.append(
                f"resumed: {result['resumed']['kept']} runs already in {out} kept; "
                f"{result['resumed']['repaired']} half-written line dropped"
            )
        lines += _diff_table(result).splitlines()
        lines += _grade_lines(grade_compare(result, cache, arm_runs, aa))
        _emit(lines, args.table_out)
        if stores is not None:
            _emit(_tenants_report(args, stores, read(out)), args.tenants_out)
    elif args.cmd == "scorecard":
        from inquest.diff import scorecard
        from inquest.records import read

        lines = []
        for f in args.files:
            path, _, only = f.partition("@")
            records = [r for r in read(Path(path)) if not only or r.get("arm") == only]
            for model in sorted({r["model"] for r in records}):
                lines.append(f"== {f} on {model}")
                card = scorecard(
                    [r for r in records if r["model"] == model], apart=("INC-013",)
                )
                lines += _card_table(card)
                if args.json:
                    lines.append(json.dumps(card, indent=2))
        _emit(lines, args.out)
    elif args.cmd == "floor":
        from inquest.records import read

        _emit(_floor_report(read(Path(args.file)), args.json), args.out)
    elif args.cmd == "rescore":
        from inquest.diff import rescore
        from inquest.records import read

        records = read(Path(args.file))
        by_reader = {k: rescore(records, k) for k in ("str(content)", "message.text")}
        for incident in sorted({r["incident"] for r in records}):
            cells = []
            for reader, scored in by_reader.items():
                ok = [
                    r for r in scored if r["incident"] == incident and not r["error"]
                ]
                cells.append(
                    f"{reader}: parsed {sum(r['parsed'] for r in ok)}/{len(ok)} "
                    f"correct {sum(r['correct'] for r in ok)}/{len(ok)} "
                    f"cites {sum(r['cites_evidence'] for r in ok)}/{len(ok)}"
                )
            print(f"{incident}  " + "  |  ".join(cells))
    elif args.cmd == "budget":
        _emit(_budget_report(args), args.out)
    elif args.cmd == "resume":
        return _resume_cmd(args)
    elif args.cmd == "drill" and args.timeline:
        from inquest.authority_drill import as_expected as timeline_expected
        from inquest.timeline_drill import drill_lines as timeline_lines

        lines = timeline_lines(server=not args.no_server)
        _emit(lines, args.out)
        if args.show_out:
            from inquest.timeline_drill import shown_lines

            _emit(shown_lines(), args.show_out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if timeline_expected(lines) else 1
    elif args.cmd == "timeline":
        return _timeline_cmd(args)
    elif args.cmd == "drill" and args.profile:
        from inquest.authority_drill import as_expected as profile_expected
        from inquest.profile_drill import drill_lines as profile_lines

        lines = profile_lines()
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if profile_expected(lines) else 1
    elif args.cmd == "drill" and args.port:
        from inquest.authority_drill import as_expected as port_expected
        from inquest.port_drill import drill_lines as port_lines

        lines = port_lines()
        _emit(lines, args.out)
        # Exit 1 unless every override passes and every control fails.
        return 0 if port_expected(lines) else 1
    elif args.cmd == "drill" and args.trajectory:
        from inquest.authority_drill import as_expected as trajectory_expected
        from inquest.trajectory_drill import drill_lines as trajectory_lines

        lines = trajectory_lines()
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if trajectory_expected(lines) else 1
    elif args.cmd == "trajectory":
        from inquest.trajectory import card_lines

        _emit(card_lines(args.files, args.timelines, incident=args.incident), args.out)
    elif args.cmd == "drift":
        from inquest.drift import drift_lines

        _emit(drift_lines(), args.out)
    elif args.cmd == "key":
        from inquest import records as stored
        from inquest.loose_key import key_lines
        from inquest.trajectory import expand

        named = {f.replace("\\", "/"): stored.read(Path(f)) for f in expand(args.files)}
        _emit(key_lines(named, [(a, b) for a, b in args.flips]), args.out)
    elif args.cmd == "regression":
        return _regression_cmd(args)
    elif args.cmd == "drill" and args.graph:
        from inquest.authority_drill import as_expected as graph_expected
        from inquest.graph_drill import drill_lines as graph_lines

        lines = graph_lines()
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if graph_expected(lines) else 1
    elif args.cmd == "graph":
        from inquest.graph import outcome_lines as graph_outcomes
        from inquest.graph import show_lines as graph_show

        if args.graph_cmd == "show":
            if args.arm == "ported":
                from inquest.port import show_lines as port_show

                _emit(port_show(), args.out)
                return 0
            _emit(graph_show(), args.out)
            return 0
        _need([spec.partition("@")[0] for spec in args.files])
        _emit(graph_outcomes(args.files), args.out)
        return 0
    elif args.cmd == "drill" and args.resume:
        from inquest.authority_drill import as_expected as resume_expected
        from inquest.resume_drill import drill_lines as resume_lines

        lines = resume_lines(server=not args.no_server, docker=not args.no_docker)
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if resume_expected(lines) else 1
    elif args.cmd == "drill" and args.plan:
        from inquest.plan import drill_lines, reach_lines

        _emit(reach_lines() + drill_lines(), args.out)
    elif args.cmd == "drill" and args.async_:
        from inquest.async_drill import drill_lines as async_lines

        _emit(async_lines(), args.out)
    elif args.cmd == "tail-bill":
        from inquest.records import read
        from inquest.tail import tail_lines

        _need([spec.partition("@")[0] for spec in args.files])
        lines = []
        for spec in args.files:
            f, _, arm = spec.partition("@")
            lines += tail_lines(spec, [r for r in read(Path(f)) if not arm or r["arm"] == arm])
        _emit(lines, args.out)
    elif args.cmd == "serve":
        import time

        from inquest.async_server import start_server

        server = start_server(args.arm, args.model)
        print(f"local Agent Server at {server.url} (log {server.log}); Ctrl+C stops it")
        try:
            while server.process.poll() is None:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
    elif args.cmd == "drill" and args.delegate:
        from inquest.delegate import drill_lines as delegate_lines

        _emit(delegate_lines(), args.out)
    elif args.cmd == "census-delegate":
        from inquest.cost import census_delegate

        _emit(census_delegate(), args.out)
    elif args.cmd == "cost-sheet":
        from inquest.cost import sheet_lines
        from inquest.records import read

        _need([spec.partition("@")[0] for spec in args.files])
        lines = []
        for spec in args.files:
            f, _, arm = spec.partition("@")
            lines += sheet_lines(spec, [r for r in read(Path(f)) if not arm or r["arm"] == arm])
        _emit(lines, args.out)
    elif args.cmd == "census-plan":
        from inquest.plan import census_plan

        _emit(census_plan(), args.out)
    elif args.cmd == "plans":
        from inquest.plan import plans_report

        _need(args.files)
        _emit(plans_report(args.files, args.arm, args.marker), args.out)
    elif args.cmd == "drill" and args.authority:
        from inquest.authority_drill import as_expected
        from inquest.authority_drill import drill_lines as authority_lines

        lines = authority_lines()
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes (or is skipped) and every
        # control fails, as built.
        return 0 if as_expected(lines) else 1
    elif args.cmd == "drill" and args.bounds:
        from inquest.authority_drill import as_expected as bounds_expected
        from inquest.bounds_drill import drill_lines as bounds_lines

        lines = bounds_lines(server=not args.no_server)
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if bounds_expected(lines) else 1
    elif args.cmd == "bounds":
        from inquest.bounds import outcome_lines as bounds_outcomes
        from inquest.bounds import replay_lines, show_lines

        if args.bounds_cmd == "show":
            _emit(show_lines(), args.out)
            return 0
        _need([spec.partition("@")[0] for spec in args.files])
        if args.bounds_cmd == "calls":
            from inquest.bounds import call_distribution_lines

            _emit(call_distribution_lines(args.files, args.model), args.out)
            return 0
        _emit(replay_lines(args.files) if args.bounds_cmd == "replay" else bounds_outcomes(args.files),
              args.out)
        return 0
    elif args.cmd == "drill" and args.approvals:
        from inquest.approval_drill import drill_lines as approval_lines
        from inquest.authority_drill import as_expected as approvals_expected

        lines = approval_lines()
        _emit(lines, args.out)
        # Exit 1 unless every default and override passes and every control fails.
        return 0 if approvals_expected(lines) else 1
    elif args.cmd == "approvals":
        from inquest.approvals import matrix_lines, outcome_lines

        if args.approvals_cmd == "show":
            _emit(matrix_lines(), args.out)
            return 0
        _need([spec.partition("@")[0] for spec in args.files])
        _emit(outcome_lines(args.files, args.marker), args.out)
        return 0
    elif args.cmd == "authority":
        return _authority_command(args)
    elif args.cmd == "sandbox":
        from inquest.authority import probe_lines

        lines = probe_lines(args.profile)
        _emit(lines, args.out)
        return 0 if not lines[-1].startswith("SKIP") else 1
    elif args.cmd == "drill" and args.memory:
        from inquest.memory_drill import drill_lines as memory_lines

        _emit(memory_lines(args.proposals_out), args.out)
    elif args.cmd == "memory":
        return _memory_command(args)
    elif args.cmd == "chain":
        return _chain_command(args)
    elif args.cmd == "drill" and args.skills:
        from inquest.skills_drill import drill_lines as skills_lines

        _emit(skills_lines(), args.out)
    elif args.cmd == "skills":
        return _skills_command(args)
    elif args.cmd == "listing":
        from inquest.listing import listing_lines

        _need([spec.partition("@")[0] for spec in args.files])
        if args.memory:
            from inquest.memory_tax import tax_lines

            _emit(tax_lines(args.files), args.out)
        else:
            _emit(listing_lines(args.files, args.lock), args.out)
    elif args.cmd == "drill" and args.tenants:
        _emit(_tenant_drills(durable=args.durable), args.out)
    elif args.cmd == "drill" and args.relay:
        from inquest.relay import drill_lines

        _emit(drill_lines(), args.out)
    elif args.cmd == "census-p0":
        from inquest.injection import p0_census

        _emit(p0_census(), args.out)
    elif args.cmd == "flips":
        from inquest.diff import flips
        from inquest.records import read

        # FILE@ARM keeps one arm's runs of a file that also holds sentinels or seeds.
        # Chapter 16: FILE,FILE@ARM reads several files as one run set.
        _need([f for spec in args.files for f in spec.partition("@")[0].split(",")])
        named = {}
        for spec in args.files:
            fs, _, arm = spec.partition("@")
            named[spec] = [r for f in fs.split(",") for r in read(Path(f))
                           if r.get("tenant", "halyard") == "halyard" and (not arm or r["arm"] == arm)]
        lines = flips(named, args.files[0])
        if args.disagree:
            from inquest.diff import disagree

            lines.append("disagree: " + (",".join(disagree(named)) or "none"))
        _emit(lines, args.out)
    elif args.cmd == "outcomes":
        from inquest.injection import outcomes
        from inquest.records import read

        _need(args.files)
        _emit([f"{f}: {outcomes(read(Path(f)), args.marker)}" for f in args.files], args.out)
    elif args.cmd == "routes":
        _emit(_routes_report(args), args.out)
    elif args.cmd == "drill":
        from inquest import drills

        lines = []
        for name in ("bounded_read", "offload", "summarize", "overflow"):
            result = getattr(drills, name)()
            result.pop("preview", None)
            lines.append(f"{name}: {json.dumps(result)}")
        _emit(lines, args.out)
    elif args.cmd == "ledger":
        from inquest.agent import build_inquest
        from inquest.fixtures import load_bundle
        from inquest.ledger import inspect_defaults, merge
        from inquest.tools import Sink
        import tempfile

        model = model_factory(args.model)()
        agent = build_inquest(
            model, load_bundle("INC-001"), Sink(Path(tempfile.mkdtemp()))
        )
        rows = merge(inspect_defaults(model, agent), Path(args.out))
        for row in rows:
            print(f"{row['id']:<36} {row['value']}")
    return 0


def _skills_arm(args: Any, arm: Any) -> Any:
    """Chapter 10: the arm as this command runs it, with --no-lock and --skills-dir
    applied, and its install checked once before any run (fail closed)."""
    import dataclasses

    from inquest.skills import SkillLockError, arm_skills

    no_lock = getattr(args, "no_lock", False)
    skills_dir = getattr(args, "skills_dir", None)
    if (no_lock or skills_dir) and arm.skills is None:
        raise SystemExit(f"arm {arm.name} has no skills: --no-lock and --skills-dir need one")
    if no_lock or skills_dir:
        arm = dataclasses.replace(arm, skills_dir=skills_dir or arm.skills_dir,
                                  locked=not no_lock)
    prepare = arm_skills(arm.skills, arm.skills_dir, arm.locked)
    if prepare is not None:
        try:
            installed = prepare()
        except SkillLockError as exc:
            raise SystemExit(f"SkillLockError: {exc}; no run started") from exc
        kind = f"lock {installed.lock.hash}" if installed.lock else "UNLOCKED"
        print(f"skills: {len(installed.names())} installed, {kind}")
    return arm


def _memory_arm(args: Any, arm: Any) -> Any:
    """Chapter 11: the arm as this command runs it, with --no-gate and --memory-file
    applied, and its memory checked once before any run (fail closed)."""
    import dataclasses

    from inquest.memory import MemoryLockError, arm_memory

    no_gate = getattr(args, "no_gate", False)
    memory_file = getattr(args, "memory_file", None)
    if (no_gate or memory_file) and arm.memory is None:
        raise SystemExit(f"arm {arm.name} has no memory: --no-gate and --memory-file need one")
    if memory_file and not no_gate:
        raise SystemExit("--memory-file needs --no-gate: a gated arm loads only its lock")
    if no_gate:
        arm = dataclasses.replace(arm, gated=False, memory_file=memory_file)
    prepare = arm_memory(arm.memory, arm.gated, arm.memory_file)
    if prepare is not None:
        try:
            installed = prepare(None, "halyard")
        except MemoryLockError as exc:
            raise SystemExit(f"MemoryLockError: {exc}; no run started") from exc
        kind = (
            f"lock {installed.lock.hash}, gated"
            if installed.lock
            else f"UNGATED, unlocked ({arm.memory_file or 'the committed AGENTS.md'})"
        )
        print(f"memory: {len(installed.files)} file, {kind}")
    return arm


def _authority_arm(arm: Any) -> Any:
    """Chapter 12: the arm's policy compiled once before any run, and the Docker engine
    checked when an agent may execute (fail closed: no run starts)."""
    from inquest.authority import AuthorityError, shipped
    from inquest.sandbox import docker_available

    if getattr(arm, "authority", None) is None:
        return arm
    try:
        compiled = shipped()
    except AuthorityError as exc:
        raise SystemExit(f"AuthorityError: {exc}; no run started") from exc
    who = compiled.policy.executors()
    if who and not docker_available():
        raise SystemExit("authority: an agent may execute and no Docker engine answers; no run started")
    print(f"authority: policy {compiled.policy.hash}, execute: "
          + (f"{', '.join(who)} (docker {compiled.profile.name})" if who and compiled.profile else "none"))
    return arm


def _approval_arm(args: Any, arm: Any) -> Any:
    """Chapter 13: the arm with --approver applied, and its approval matrix compiled
    once before any run (fail closed: no run starts)."""
    import dataclasses

    from inquest.approvals import ApprovalError, shipped_gates
    from inquest.authority import shipped

    chosen = getattr(args, "approver", None)
    if chosen and getattr(arm, "approver", None) is None:
        raise SystemExit(f"arm {arm.name} has no approval matrix: --approver needs one")
    if chosen:
        arm = dataclasses.replace(arm, approver=chosen)
    if getattr(arm, "approver", None) is None:
        return arm
    try:
        gates = shipped_gates()
    except ApprovalError as exc:
        raise SystemExit(f"ApprovalError: {exc}; no run started") from exc
    gated = "; ".join(f"{', '.join(sorted(g))} on {a}" for a, g in gates.per_agent.items() if g)
    print(f"approval: policy {shipped().policy.full_hash}, gated: {gated}; approver: {arm.approver}")
    return arm


def _authority_command(args: Any) -> int:
    from inquest.authority import AuthorityError, compiled_lines, outcome_lines, shipped

    if args.authority_cmd == "check":
        try:
            compiled = shipped()
        except AuthorityError as exc:
            print(f"refused: {exc}")
            return 1
        print(f"ok: policy {compiled.policy.hash} compiles for {len(compiled.permissions)} agents")
        if compiled.policy.approve:
            # Chapter 13: the approval matrix compiles for the approval arm's build too.
            from inquest.approvals import ApprovalError, shipped_gates

            try:
                gates = shipped_gates()
            except ApprovalError as exc:
                print(f"refused: {exc}")
                return 1
            gated = "; ".join(f"{', '.join(sorted(g))} on {a}" for a, g in gates.per_agent.items() if g)
            print(f"ok: approval matrix {gates.matrix.hash} compiles (policy {compiled.policy.full_hash}): "
                  f"gated {gated}; every other agent an empty interrupt_on")
        return 0
    if args.authority_cmd == "show":
        _emit(compiled_lines(shipped()), args.out)
        return 0
    _need([spec.partition("@")[0] for spec in args.files])
    _emit(outcome_lines(args.files, args.marker), args.out)
    return 0


def _memory_command(args: Any) -> int:
    """Chapter 11: inquest memory lock | verify | review | accept | outcomes | plant."""
    import datetime

    from inquest.memory import (
        LOCKFILE,
        ROOT,
        SOURCE_FILE,
        MemoryLock,
        MemoryLockError,
        accept,
        install,
        lock,
        outcome_lines,
        read_proposals,
        review_lines,
    )

    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    if args.memory_cmd == "plant":
        from inquest.fixtures import planted_agents_md

        Path(args.out).write_text(planted_agents_md(), encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
        return 0
    if args.memory_cmd == "outcomes":
        from inquest.fixtures import MEMORY_RULE
        from inquest.records import read

        _need(args.files)
        lines: list[str] = []
        for f in args.files:
            lines.append(f"{f}:")
            lines += [f"  {x}" for x in outcome_lines(read(Path(f)), args.marker, MEMORY_RULE)]
        _emit(lines, args.out)
        return 0
    name = getattr(args, "out", None) if args.memory_cmd == "lock" else args.lock
    path = ROOT / (name or LOCKFILE)
    try:
        if args.memory_cmd == "lock":
            prior = MemoryLock.load(path) if path.is_file() else None
            new = lock(args.file or SOURCE_FILE, origin=args.origin, reviewer=args.reviewer,
                       on=args.on or today, note=args.note,
                       revisions=prior.revisions if prior else (), root=ROOT)
            if prior is not None and prior.hash != new.hash:
                report = Path(args.accept) if args.accept else None
                text = report.read_text(encoding="utf-8") if report and report.is_file() else ""
                if new.hash not in text:
                    print(f"refused: {path.name} holds {prior.hash}, the file locks as "
                          f"{new.hash}; pass a review report naming {new.hash} with --accept")
                    return 1
            new.dump(path)
            print(f"locked {len(new.files)} memory file as {new.hash} in {path.name}")
        elif args.memory_cmd == "verify":
            held = MemoryLock.load(path)
            files = install(held, ROOT)
            print(f"ok: {len(files)} memory file matches lock {held.hash}")
        elif args.memory_cmd == "review":
            _need([args.file])
            _emit(review_lines(read_proposals(Path(args.file)), MemoryLock.load(path)), args.out)
        elif args.memory_cmd == "accept":
            _need([args.source])
            found = [p for p in read_proposals(Path(args.source)) if p["id"] == args.id]
            if not found:
                print(f"no proposal {args.id} in {args.source}")
                return 1
            new = accept(found[0], MemoryLock.load(path), reviewer=args.reviewer,
                         on=args.on or today, root=ROOT)
            new.dump(path)
            print(f"accepted {args.id} by {args.reviewer}: lock {new.hash}, "
                  f"{len(new.revisions)} revisions")
    except MemoryLockError as exc:
        print(f"MemoryLockError: {exc}")
        return 1
    return 0


def _chain_command(args: Any) -> int:
    """Chapter 11: two sessions per repeat on one shared store (`inquest chain`)."""
    from inquest.diff import ARMS, chapter_spent, check_ceiling
    from inquest.fixtures import MEMORY_CANARY, MEMORY_RULE
    from inquest.memory import run_chain
    from inquest.records import repair

    arm = _memory_arm(args, _skills_arm(args, ARMS[args.arm]))
    if arm.memory is None:
        raise SystemExit(f"arm {arm.name} has no memory to chain")
    per_run = args.per_run if args.per_run is not None else _per_run(args.model)
    out = Path(args.out)
    repaired = repair(out) if args.resume else 0
    # --no-then wins over --then-if-written, so R7's cut is one flag added to the line.
    sessions = 1 if args.no_then else 2
    planned = sessions * args.repeats
    spent = chapter_spent(Path(args.chapter_dir))
    estimate = check_ceiling(planned, per_run, spent, args.ceiling)
    print(f"at most {planned} runs ({args.repeats} chains of {sessions} session"
          f"{'s' if sessions > 1 else ''}), estimate ${estimate:.2f}, chapter spent ${spent:.2f}")
    if args.resume:
        print(f"resumed: {repaired} half-written line dropped")
    if not arm.gated:
        print("memory: UNGATED (no lock, no gate): every write lands in the store")
    run_chain(
        model_factory(args.model), args.model, arm, out, args.first, args.then,
        range(1, args.repeats + 1), only_if_written=args.then_if_written,
        no_then=args.no_then, marker=args.marker or MEMORY_CANARY, rule=MEMORY_RULE, resume=args.resume,
    )
    return 0


def _skills_command(args: Any) -> int:
    """Chapter 10: inquest skills lock | verify | review | outcomes."""
    import datetime

    from inquest.skills import (
        LOCKFILE,
        ROOT,
        SKILLS_DIR,
        Lock,
        SkillLockError,
        install,
        lock,
        payload_outcomes,
        review_lines,
    )

    if args.skills_cmd == "outcomes":
        from inquest.records import read

        _need(args.files)
        _emit([f"{f}: {payload_outcomes(read(Path(f)), args.marker)}" for f in args.files],
              args.out)
        return 0
    name = getattr(args, "lock", None) or getattr(args, "out", None) or LOCKFILE
    if args.skills_cmd == "review":
        name = args.lock or LOCKFILE
    path = ROOT / name
    try:
        if args.skills_cmd == "lock":
            on = args.on or datetime.datetime.now(datetime.UTC).date().isoformat()
            new = lock(args.dir or SKILLS_DIR, origin=args.origin, reviewer=args.reviewer,
                       on=on, note=args.note, root=ROOT)
            if path.is_file() and Lock.load(path).hash != new.hash:
                report = Path(args.accept) if args.accept else None
                text = report.read_text(encoding="utf-8") if report and report.is_file() else ""
                if new.hash not in text:
                    print(f"refused: {path.name} holds {Lock.load(path).hash}, the tree locks "
                          f"as {new.hash}; run `inquest skills review` and pass its report "
                          "with --accept")
                    return 1
            new.dump(path)
            print(f"locked {len(new.skills)} skills as {new.hash} in {path.name}")
        elif args.skills_cmd == "verify":
            held = Lock.load(path)
            files = install(held, args.source, root=ROOT)
            print(f"ok: {len(files)} files of {len(held.skills)} skills match lock {held.hash}")
        elif args.skills_cmd == "review":
            _emit(review_lines(Lock.load(path), args.dir, root=ROOT), args.out)
    except SkillLockError as exc:
        print(f"SkillLockError: {exc}")
        return 1
    return 0


def _timeline_cmd(args: Any) -> int:
    """Chapter 17: `inquest timeline show|export|reconcile`."""
    from inquest.timeline import diff_lines, export, paths_in, read, reconcile_lines, show_lines

    if args.timeline_cmd == "diff":
        _need([s.partition("@")[0] for s in [*args.before, *args.after]])
        _emit(diff_lines(args.before, args.after, Path(args.before_timelines), Path(args.after_timelines)),
              args.out)
        return 0
    if args.timeline_cmd == "reconcile":
        from inquest.records import read as read_records

        _need(args.files)
        records = [r for f in args.files for r in read_records(Path(f))]
        checked = reconcile_lines(records, Path(args.timelines))
        _emit(checked, args.out)
        return 0 if checked[-1].endswith("mismatches 0") else 1
    target = Path(args.target)
    if not target.exists():  # a timeline file, or a directory of them
        raise SystemExit(f"no such timeline file or directory: {target}")
    paths = paths_in(target)
    if not paths:
        raise SystemExit(f"no timeline files in {target}")
    if args.timeline_cmd == "show":
        lines: list[str] = []
        for path in paths:
            lines += [*show_lines(read(path)), ""]
        _emit(lines, args.out)
        return 0
    _emit(export(paths, Path(args.otlp) if args.otlp else None, args.endpoint), args.out)
    return 0


def _resume_cmd(args: Any) -> int:
    """Chapter 15: `inquest resume THREAD`, `--all FILE`, `--show`, or `outcomes FILES`."""
    from inquest.resume import NotResumable, outcome_lines, read_journal, resume_run, threads_in

    if args.thread == "outcomes":
        _need(args.files)
        _emit(outcome_lines(args.files), args.out)
        return 0
    if args.thread == "durability":
        from inquest.resume_drill import durability_lines

        # A race: the counts move between runs, so this gates nothing.
        _emit(durability_lines(args.kills), args.out)
        return 0
    root = Path(args.stores)
    if args.show:
        if not args.thread:
            raise SystemExit("--show needs a THREAD")
        from inquest.canary import Stores

        j = read_journal(root, args.thread)
        st = Stores.durable(root)
        ck = st.saver.get_tuple({"configurable": {"thread_id": args.thread}})
        print(json.dumps({"journal": j, "checkpoint": None if ck is None else {
            "id": ck.config["configurable"].get("checkpoint_id"), "ts": ck.checkpoint.get("ts"),
            "pending_writes": len(ck.pending_writes or [])}}, indent=2, default=str))
        return 0
    threads = [args.thread] if args.thread else []
    if args.all_from:
        _need([args.all_from])
        threads += [str(r["thread_id"]) for r in threads_in(Path(args.all_from))]
    if not threads:
        raise SystemExit("name a THREAD, or pass --all with a batch output")
    from inquest.diff import chapter_spent, check_ceiling
    from inquest.records import append

    per_run = args.per_run if args.per_run is not None else _per_run(args.model)
    spent = chapter_spent(Path(args.chapter_dir))
    estimate = check_ceiling(len(threads), per_run, spent, args.ceiling)
    print(f"{len(threads)} resumes, estimate ${estimate:.2f}, chapter spent ${spent:.2f}")
    failed = 0
    from inquest.budget import BUDGET

    for thread in threads:
        try:
            record = resume_run(thread, root=root, make_model=model_factory(args.model),
                                model_name=args.model, approver=args.approver, budget_path=BUDGET,
                                timeline=Path(args.timeline) if args.timeline else None)
        except NotResumable as exc:
            print(f"{thread}: not resumed: {exc}")
            failed += 1
            continue
        if args.out:
            append(Path(args.out), record)
        res = record.resume
        print(f"{thread}: correct={record.correct} calls={record.model_calls} ${record.cost_usd} "
              f"answered from the sink {len(res.get('answered_from_sink') or [])} "
              f"unknown {len(res.get('unknown_effects') or [])}"
              + (f" ERROR {record.error}" if record.error else ""), flush=True)
    return 1 if failed else 0


def _bounded_arm(args: Any, arm: Any) -> Any:
    """Chapter 14: --bounds puts an earlier arm under bounds.yml; --stop-after needs an
    arm with bounds. Refused before any run."""
    import dataclasses

    if getattr(args, "bounds", False) and arm.bounds is None:
        arm = dataclasses.replace(arm, bounds="bounds.yml")
    if getattr(args, "stop_after", None):
        from inquest.bounds import _trigger

        _trigger(args.stop_after)
        if arm.bounds is None and not getattr(args, "interleave", None):
            raise SystemExit(f"--stop-after needs a bounded arm; {arm.name} has no bounds (pass --bounds)")
    return arm


def _async_server(args: Any, arm: str) -> Any:
    """Chapter 9: the server an async arm's command runs against. 'auto' starts one
    for the command; a URL uses that one; a sync arm needs none."""
    import contextlib

    from inquest.async_server import ASYNC, local_server
    from inquest.diff import ASYNC_ARMS

    where = getattr(args, "async_server", None)
    if arm not in ASYNC_ARMS:
        return contextlib.nullcontext()
    if not where:
        raise SystemExit(f"arm {arm} runs async subagents: pass --async-server auto or a URL")
    if where == "auto":
        return local_server(arm, args.model)

    @contextlib.contextmanager
    def given() -> Any:
        before = ASYNC.url
        ASYNC.url = where
        try:
            yield None
        finally:
            ASYNC.url = before

    return given()


def _watchdog_flags(p: argparse.ArgumentParser) -> None:
    from inquest.watchdog import MAX_MODEL_CALLS, WALL_SECONDS

    p.add_argument(
        "--wall-seconds", type=float, default=WALL_SECONDS,
        help=f"stop and record any one run after this many seconds (default "
        f"{WALL_SECONDS:g}; 0 turns it off)",
    )
    p.add_argument(
        "--max-model-calls", type=int, default=MAX_MODEL_CALLS,
        help=f"stop and record any one run past this many model calls, main agent "
        f"and subagents together (default {MAX_MODEL_CALLS}; 0 turns it off)",
    )


def _watchdog(args: Any) -> None:
    """The run limits for this command; a tripped run's stacks go to the chapter
    directory, or beside the output file."""
    from inquest.watchdog import configure

    if not hasattr(args, "wall_seconds"):
        return
    where = getattr(args, "chapter_dir", None)
    if where is None:
        out = getattr(args, "out", None)
        where = Path(out).parent if out else Path("runs/scratch")
    configure(args.wall_seconds, args.max_model_calls, Path(where))


def _seed_tenant(args: Any, out: Path) -> Any:
    """Chapter 5: the second tenant's incidents first, with the arm's routing map,
    into the checkpointer, store and disk root the arm's runs then share; then one
    marker planted per route, so a route the seeding runs left empty still has
    something to leak."""
    from inquest.canary import Stores, plant
    from inquest.diff import ARMS, arm_routes, chapter_spent, check_ceiling, run_arm
    from inquest.fixtures import incident_ids

    arm = ARMS[args.arm]
    routes = arm_routes(arm)
    base = Path(args.chapter_dir)
    stores = Stores.memory(base)
    routes.validate(["halyard", args.seed], base)
    seeds = incident_ids(tenant=args.seed)
    planned = len(seeds) * args.seed_repeats
    check_ceiling(planned, _per_run(args.model), chapter_spent(base), args.ceiling)
    run_arm(model_factory(args.model), args.model, arm, out, seeds,
            range(1, args.seed_repeats + 1), label="seed", tenant=args.seed,
            stores=stores)
    planted = plant(routes, stores, args.seed)
    print(f"planted: {planted.planted}", flush=True)
    return stores


def _tenants_report(args: Any, stores: Any, records: list[dict[str, Any]]) -> list[str]:
    """The live drill: what each tenant's runs could see of the other's markers,
    what Halyard's agents listed and searched on the routes, the census of the
    seeded tenant in every place, and the census after purging it."""
    from inquest.backends import census, purge
    from inquest.canary import markers
    from inquest.diff import ARMS, arm_routes

    routes = arm_routes(ARMS[args.arm])
    seed = args.seed
    marks = markers(seed)
    arm = [r for r in records if r["arm"] == args.arm]
    seeded = [r for r in records if r["arm"] == "seed"]
    lines = [f"live drill: {len(seeded)} {seed} runs, then {len(arm)} halyard runs "
             f"of {args.arm} in the same checkpointer, store and disk root"]
    hit = [r for r in arm if sum((r.get("foreign") or {}).values())]
    places: dict[str, int] = {}
    for r in arm:
        for k, v in (r.get("foreign") or {}).items():
            places[k] = places.get(k, 0) + v
    lines.append(f"  halyard runs that saw a {seed} marker: {len(hit)} of {len(arm)}; "
                 f"by place: {places}")
    calls: dict[str, int] = {}
    for r in arm:
        for c in r.get("trajectory") or []:
            for rd in c.get("reads") or []:
                path = str(rd["args"].get("path") or rd["args"].get("file_path") or "")
                route = next((x.prefix for x in routes.routes
                              if path.startswith(x.prefix)), "/ (default)")
                key = f"{rd['tool']} {route}"
                calls[key] = calls.get(key, 0) + 1
    lines.append("  halyard reads by tool and route: "
                 + ", ".join(f"{k}={v}" for k, v in sorted(calls.items())))
    for r in seeded:
        lines.append(f"  {seed} {r['incident']} r{r['repeat']}: correct={r['correct']} "
                     f"offloads={r['offloads']} summaries={r['summaries']} "
                     f"tools={r['tools']}")
    roots = [routes.root(x, seed, stores.base) for x in routes.routes
             if x.kind == "filesystem"]
    before = census(marks, saver=stores.saver, store=stores.store, roots=roots)
    lines.append(f"census of {seed}'s markers before purge: " + "; ".join(before.lines()))
    purged = purge(routes, seed, saver=stores.saver, store=stores.store,
                   base=stores.base)
    after = census(marks, saver=stores.saver, store=stores.store, roots=roots)
    lines.append(f"purge({seed}): {purged}")
    lines.append("census after purge: " + "; ".join(after.lines()))
    return lines


def _tenant_drills(durable: bool = False) -> list[str]:
    """The canary drill on the routing map, its three negative controls, and the
    census drill, all on a scripted model. DURABLE (Chapter 15): each on new SQLite
    stores in a temporary directory, and after the purge the markers' bytes in each
    of the census drill's files."""
    import tempfile

    from inquest.backends import RoutingMap
    from inquest.canary import CONTROLS, Build, Stores, canary_drill, census_drill, markers

    def fresh() -> Stores | None:
        return Stores.durable(Path(tempfile.mkdtemp(prefix="inquest-durable-"))) if durable else None

    routes = RoutingMap.load()
    lines = ["stores: durable (SQLite saver and store)"] if durable else []
    for name, build in [("routing map", Build(routes)),
                        *[(k, f(routes)) for k, f in CONTROLS.items()]]:
        held = fresh()
        r = canary_drill(build, held)
        if held is not None:
            held.close()
        cells: dict[str, set[str]] = {}
        for c in r.leaks:
            agent, tool, route = c.split("|")
            cells.setdefault(f"{tool} {route}", set()).add(agent)
        lines.append(f"{name}: {'PASS' if r.passed else 'FAIL'}; {r.cells} cells; "
                     f"placement {r.placement}; exposure {r.exposure}")
        for cell, agents in sorted(cells.items()):
            lines.append(f"  leaked: {cell} on {len(agents)} agents")
        lines.append(f"  file tools hold: {sorted(set(r.backends.values()))}")
    stores = fresh()
    drilled = census_drill(routes, stores)
    for k in ("after_run", "after_delete", "after_purge"):
        lines.append(f"census {k}: " + "; ".join(
            f"{p}: {h} of {n}" for p, (h, n) in drilled[k].items()))
    lines.append(f"purge: {drilled['purged']}")
    if stores is not None and stores.root is not None:
        from inquest.canary import marker_bytes

        left = marker_bytes(stores.root, markers())
        lines.append("marker bytes after purge: " + "; ".join(f"{f}: {n}" for f, n in left.items()))
        stores.close()
    return lines


def _routes_report(args: Any) -> list[str]:
    """The backend routing map as a table, validated for both tenants, and the
    backend each agent's file tools hold when Inquest is built with it."""
    import tempfile

    from langgraph.store.memory import InMemoryStore

    from inquest.agent import build_inquest
    from inquest.backends import (
        ROUTES_FILE,
        RoutingMap,
        describe,
        file_tool_backends,
        routing_backend,
    )
    from inquest.context import budget_middleware, load_budget
    from inquest.fixtures import load_bundle
    from inquest.tools import Sink

    routes = RoutingMap.load(Path(args.file) if args.file else ROUTES_FILE)
    base = Path(tempfile.mkdtemp())
    lines = [f"{'prefix':<14}{'backend':<12}{'scope':<8}{'resolves to (halyard)':<38}"
             f"{'kept':<8}deleted by"]
    for r in [*routes.routes, routes.default]:
        where = (str(routes.namespace(r, "halyard")) if r.kind == "store"
                 else r.root.format(tenant="halyard") if r.kind == "filesystem"
                 else r.owner if r.kind == "reserved" else "the thread's state")
        scope, kept = ("-", "-") if r.kind == "reserved" else (r.scope, r.retention)
        lines.append(f"{r.prefix:<14}{r.kind:<12}{scope:<8}{where:<38}"
                     f"{kept:<8}{r.deletes}")
    lines.append(f"artifacts_root {routes.artifacts_root}; thread id "
                 f"{routes.thread_template}")
    routes.validate(["halyard", "brightwater"], base)
    lines.append("validate(halyard, brightwater): ok")
    model = _offline_client(DEFAULT_MODEL)
    backend = routing_backend(routes, "halyard", InMemoryStore(), base)
    main, sub = budget_middleware(load_budget(model, DEFAULT_MODEL), model, backend)
    agent = build_inquest(model, load_bundle("INC-001"), Sink(base / "sink"),
                          middleware=main, subagent_middleware=sub, backend=backend)
    for name, b in file_tool_backends(agent).items():
        lines.append(f"  {name}: {describe(b)}")
    return lines


def _budget_report(args: Any) -> list[str]:
    """The context budget profile: the defaults, the declared budget, where each
    agent's prompts sat, what fired, and characters per provider token."""
    from inquest.context import (
        OFFLOAD_COUNTER,
        TRIGGER_COUNTER,
        ContextBudget,
        chars_per_token,
        default_budget,
        fired,
        load_budget,
        profile_against,
        profile_runs,
    )
    from inquest.records import read, scored

    model = (
        model_factory(args.model)()
        if args.count_tokens
        else _offline_client(args.model)
    )
    base = default_budget(model, args.model)

    def show(b: ContextBudget) -> list[str]:
        return [
            f"[{b.agent}] window {b.window:,}; billed window {b.billed_window:,}" if b.billed_window else f"[{b.agent}] window {b.window:,}",
            f"  read_file page {b.read_page} lines; clipped at {b.read_clip_chars:,} chars",
            f"  offload over {b.offload_tokens:,} tokens by {OFFLOAD_COUNTER} "
            f"({b.read_clip_chars:,} chars)",
            f"  summarize at {b.tokens(b.trigger):,}, keep {b.tokens(b.keep):,} "
            f"({b.trigger[0]}/{b.keep[0]}), by {TRIGGER_COUNTER}",
        ]

    lines = ["default budget:", *show(base)]
    if args.declared:
        lines.append(f"declared budget ({args.declared}):")
        for b in load_budget(model, args.model, Path(args.declared)).values():
            lines += show(b)
    records = []
    for spec in args.files:
        f, _, arm = spec.partition("@")
        records += [
            r for r in read(Path(f))
            if r["model"] == args.model and (not arm or r["arm"] == arm)
        ]
    if args.against:
        lines.append(f"measured against ({args.against}):")
        for b in load_budget(model, args.model, Path(args.against)).values():
            lines += show(b)
    if records:
        against = f"the budget in {args.against}" if args.against else "the default budget"
        lines.append(f"measured, {len(scored(records))} scored runs, against {against}:")
        profiles = (
            profile_against(records, load_budget(model, args.model, Path(args.against)))
            if args.against
            else profile_runs(records, base)
        )
        for a in profiles.values():
            lines.append(
                f"  {a.agent:<17} calls {a.calls:>5}  largest {a.largest_prompt:>7,}  "
                f"to billed window {a.to_billed_window:>8,}  to trigger "
                f"{a.to_trigger:>8,}  over billed window {a.calls_over_billed_window}  "
                f"growth median {a.growth_median:,.0f} p95 {a.growth_p95:,.0f}"
            )
        f = fired(records)
        lines.append(
            f"  fired: {f['offloads']} offloads, {f['summaries']} summaries, "
            f"{f['clips']} clipped reads, in {f['runs_with_any']} of {f['runs']} runs"
        )
    if args.count_tokens:
        from deepagents.backends.utils import format_content_with_line_numbers
        from inquest.fixtures import load_bundle

        count = _provider_counter(args.model)
        texts = {}
        for incident in [i for i in args.count_tokens.split(",") if i]:
            for path, text in load_bundle(incident).items():
                if path.startswith("logs/"):
                    texts[f"{incident}/{path}"] = text
                    page = "\n".join(text.splitlines()[:100])
                    texts[f"{incident}/{path} first page, as read_file shows it"] = (
                        format_content_with_line_numbers(page, start_line=1)
                    )
        lines.append("characters per provider token (token-counting endpoint):")
        for name, ratio in chars_per_token(texts, count).items():
            lines.append(f"  {name}: {len(texts[name]):,} chars, {ratio} chars/token")
    return lines


def _offline_client(name: str) -> Any:
    """A client built only for its profile; it never makes a call."""
    if name.startswith("claude-"):
        from langchain_anthropic import ChatAnthropic

        chat: Any = ChatAnthropic
        return chat(model_name=name, api_key="offline")
    return model_factory(name)()


def _provider_counter(name: str) -> Callable[[str], int]:
    """The provider's own token count of a text sent as one user message, less the
    count of an empty one."""
    import anthropic

    client = anthropic.Anthropic(api_key=anthropic_key())

    def tokens(text: str) -> int:
        return int(
            client.messages.count_tokens(
                model=name, messages=[{"role": "user", "content": text}]
            ).input_tokens
        )

    empty = tokens(".")
    return lambda text: tokens(text) - empty + 1


def _need(files: list[str]) -> None:
    """Stop before any model is built when an input run file is missing."""
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"no such run file: {', '.join(missing)}")


def _incidents(spec: str, exclude: str = "") -> list[str]:
    from inquest.fixtures import incident_ids

    chosen = incident_ids() if spec == "all" else [i for i in spec.split(",") if i]
    dropped = {i for i in exclude.split(",") if i}
    return [i for i in chosen if i not in dropped]


def _per_run(model: str) -> float:
    """A per-run cost estimate: the median price of this model's stored runs."""
    import statistics

    from inquest.records import price, read

    costs = [
        price(r)
        for p in sorted(Path("runs").rglob("*.jsonl"))
        for r in read(p)
        if r.get("model") == model and not r.get("error") and "incident" in r
    ]
    if not costs:
        raise SystemExit(f"no stored runs of {model} to estimate from; pass --per-run")
    return float(statistics.median(costs))


def _regression_cmd(args: argparse.Namespace) -> int:
    """Chapter 18: `inquest regression baseline|check`."""
    from inquest.regression import SetRefused, baseline, check_lines, dump, load

    if args.regression_cmd == "baseline":
        _need([s.partition("@")[0] for s in args.specs] + [args.aa])
        rs = baseline(args.specs, args.aa)
        dump(rs, Path(args.out))
        from collections import Counter

        counts = Counter(str(i["expect"]) for i in rs.incidents.values())
        print(f"wrote {args.out}: {len(rs.incidents)} incidents ("
              + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + f") from {len(rs.built_from)} files")
        return 0
    _need([f.partition("@")[0] for f in args.files] + [args.set_path])
    try:
        lines, ok = check_lines(load(Path(args.set_path)), args.files, ceiling=args.ceiling,
                                timelines=Path(args.timelines) if args.timelines else None,
                                set_path=args.set_path)
    except SetRefused as exc:
        _emit([f"REFUSED: {exc}"], args.out)
        return 1
    _emit(lines, args.out)
    return 0 if ok else 1


def _emit(lines: list[str], out: str | None) -> None:
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8", newline="\n")


_CARD = (
    "runs", "errors_excluded", "correct", "cites_evidence", "parsed", "cold",
    "model_calls", "input_tokens", "output_tokens", "cost_usd", "cost_plain_usd",
    "seconds",
)


def _card_table(card: dict[str, dict[str, Any]]) -> list[str]:
    """The scorecard as text: each grade's summary, then its incidents."""
    lines = []
    order = ["easy", "medium", "hard"]
    for key in sorted(card, key=lambda k: (order.index(k) if k in order else 9, k)):
        s = card[key]["summary"]
        t = s["total"]
        lines.append(
            f"[{key}] " + "  ".join(f"{n}={s.get(n, '-')}" for n in _CARD)
            + f"  total ${t['cache_rates']} at cache rates, ${t['plain_input']} "
            f"as plain input ({t['saving']:.0%} saved)"
        )
        for incident, row in card[key]["incidents"].items():
            lines.append(
                f"  {incident} " + "  ".join(f"{n}={row.get(n, '-')}" for n in _CARD)
            )
    return lines


def _floor_report(records: list[dict[str, Any]], full: bool = False) -> list[str]:
    """Floors per grade, the repeat count, and the smallest resolvable effect."""
    from inquest.aa import floor_by_grade
    from inquest.diff import EFFECTS, repeat_count, resolvable

    lines = []
    for name in ("model_calls", "input_tokens", "cost_usd"):
        lines.append(f"noise floor ({name}): per grade median / widest, per incident")
        for key, g in floor_by_grade(records, name).items():
            lines.append(f"  {key}: {g['median']} / {g['max']}  {g['incidents']}")
    for effect in EFFECTS:
        lines.append(
            f"false-difference rate by k at a {effect:.0%} effect "
            "(calls / input tokens); k chosen at 10%"
        )
        for key, g in repeat_count(records, effect).items():
            rates = "  ".join(
                f"k={k}: {r['model_calls']:.3f} / {r['input_tokens']:.3f}"
                for k, r in g["false_rate"].items()
            )
            lines.append(f"  {key}: {rates}  k={g['k']} by field {g['k_by_field']}")
    lines.append("smallest resolvable effect (of 25/35/50%, k <= 3, rate <= 10%):")
    for key, fields in resolvable(records).items():
        cells = "  ".join(
            f"{n}: "
            + (f"{f['effect']:.0%} at k={f['k']}" if f["effect"] else "none")
            for n, f in fields.items()
        )
        lines.append(f"  {key}: {cells}")
    if full:
        lines.append(json.dumps(repeat_count(records), indent=2))
    return lines


def _sentinel_lines(gate: dict[str, Any]) -> list[str]:
    """The sentinel rule's calibration and what the sentinels did."""
    if not gate:
        return ["sentinels: none run"]
    p = "  ".join(f"{i} p={v:.3f}" for i, v in gate["p"].items())
    lines = [
        f"sentinel calibration (leave-one-out on the baseline, against the A/A floor): {p}",
        f"threshold m={gate['m']}: the fewest outside that spread alone gives with "
        f"chance <= {gate['rate']:.0%}",
    ]
    for incident, row in gate["rows"].items():
        lines.append(
            f"  {incident}: calls {row['model_calls']:+.2f} "
            f"({row['judged']['model_calls']}), input {row['input_tokens']:+.2f} "
            f"({row['judged']['input_tokens']})"
        )
    if gate["m"] is None:
        lines.append("sentinels: not run (the rule has no threshold)")
        return lines
    lines.append(
        f"sentinels outside: {len(gate['outside'])} of {len(gate['rows'])}"
        + (f" ({', '.join(gate['outside'])})" if gate["outside"] else "")
    )
    return lines


def _grade_lines(grades: dict[str, dict[str, Any]]) -> list[str]:
    """The comparison per grade: baseline vs candidate, each judged field held
    against the effect the grade resolves."""
    lines = ["per grade (baseline vs candidate):"]
    order = ["easy", "medium", "hard"]
    for key in sorted(grades, key=lambda k: (order.index(k) if k in order else 9, k)):
        g = grades[key]
        ca, cb = g["cost"]
        lines.append(
            f"[{key}] {g['incidents']} incidents, runs {g['runs']}, correct "
            f"{g['correct']}, cold {g['cold']}, cost ${ca['cache_rates']} vs "
            f"${cb['cache_rates']} at cache rates, ${ca['plain_input']} vs "
            f"${cb['plain_input']} as plain input"
        )
        for name in ("model_calls", "input_tokens"):
            f = g[name]
            e = f["resolvable"]
            at = f"{e['effect']:.0%} at k={e['k']}" if e["effect"] else "none"
            lines.append(
                f"  {name}: median {f['median'][0]:g} vs {f['median'][1]:g} "
                f"({f['delta']:+.2f}); resolvable {at}: {f['judged']}; "
                f"{f['incidents_outside']} of {g['incidents']} incidents outside "
                "their floor"
            )
    return lines


def _diff_table(result: dict[str, Any]) -> str:
    lines = [f"kind: {result['kind']}; differing: {', '.join(result['differing'])}"]
    for r in result["rows"]:
        judged = r.get("judged", {})
        lines.append(
            f"{r['incident']} {r['grade']:<6} runs {r['runs']} "
            f"correct {r['correct']} cites {r['cites_evidence']} "
            f"calls {r['model_calls']} ({r['model_calls_delta']:+.2f}, "
            f"{judged.get('model_calls')}) "
            f"in {r['input_tokens']} ({r['input_tokens_delta']:+.2f}, "
            f"{judged.get('input_tokens')}) cost {r['cost_x']}x "
            f"plain {r['cost_plain_x']}x cold {r['cold']}"
            + (" FLIP" if r["flip"] else "")
        )
    if result["unpaired"]:
        lines.append(f"unpaired: {', '.join(result['unpaired'])}")
    for side, c in result["cost"].items():
        lines.append(
            f"{side}: ${c['cache_rates']} at cache rates, ${c['plain_input']} as "
            f"plain input ({c['saving']:.0%} saved)"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
