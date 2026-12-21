# Errata

Confirmed corrections to *Deep Agents in Production*, newest first.

Every listing in the book matches this repository at its chapter's tag. If something on the page and
the code at that tag disagree, that's an error in the book. If the code behaves differently with a
newer release of a library than the one pinned in `uv.lock`, that's drift, and the pinned version is
the one the book measured.

To report a problem, open an issue: <https://github.com/ranjankumar-gh/inquest/issues>. For a printed
number, say which one, the command you ran and what you got.

Each entry names the edition it was printed in. Chapters are located by title, since page numbers
differ between formats.

### E-003: Chapter 18, "Upgrading and Sharing the Harness on Purpose", on the run that went over its cost
- Printed in: book-v1.1
- Was: "went over by about a hundredth of a cent"
- Now: "went over by about a twentieth of a cent". The run cost $0.020969 against Chapter 17's share of about $0.0205, which is about $0.00047 over.
- Kind: fact
- Fixed in: book-v1.1.1
- Reported: 2026-12-21, by a cold read

### E-002: Chapter 1, "A Deep Agent Is a Harness You Rent", on what the prompt says about actions
- Printed in: book-v1.1
- Was: Chapter 12 says "Until now its prompt has told it to list the actions it would take and to call none of them", but no earlier chapter says so.
- Now: Chapter 1 adds "The main agent's prompt tells it not to call them: it lists the actions it would take in its report, under `actions_requested`. Chapter 12 is the first to let it act." The code has always had this rule (`MAIN_PROMPT` in `inquest/agent.py`).
- Kind: cross-reference
- Fixed in: book-v1.1.1
- Reported: 2026-12-21, by a cold read

### E-001: Chapter 17, "Evaluate the Plan, Not Just the Answer", on LangChain's articles
- Printed in: book-v1.1
- Was: "LangChain has written two articles on testing these agents" and "Neither traces a wrong answer to the step that broke, or sets a rule for when a release must stop, so those are yours to write."
- Now: LangChain has written more than two. "How We Benchmark Deep Agents" (July 2026) describes its benchmarks and runs each task several times. Its "Agent Evaluation Readiness Checklist" (March 2026), about agents in general, says to group failures into a taxonomy and to promote to production only if all quality gates pass. What the chapter says about the two articles it names still holds, and you still have to choose the rule for your own gate.
- Kind: fact
- Fixed in: book-v1.1.1
- Reported: 2026-12-21, by the author
