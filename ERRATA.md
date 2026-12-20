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

### E-001: Chapter 17, "Evaluate the Plan, Not Just the Answer", on LangChain's articles
- Printed in: book-v1.1
- Was: "LangChain has written two articles on testing these agents" and "Neither traces a wrong answer to the step that broke, or sets a rule for when a release must stop, so those are yours to write."
- Now: LangChain has written more than two. "How We Benchmark Deep Agents" (July 2026) describes its benchmarks and runs each task several times. Its "Agent Evaluation Readiness Checklist" (March 2026), about agents in general, says to group failures into a taxonomy and to promote to production only if all quality gates pass. What the chapter says about the two articles it names still holds, and you still have to choose the rule for your own gate.
- Kind: fact
- Fixed in: pending: next edition
- Reported: 2026-12-21, by the author
