# How the docs work

What each doc holds and the rules for writing them. Rules specific to this
project go in [design.md](design.md) (or [AGENTS.md](../AGENTS.md) if they
bind coding agents only).

## Where things go

| Thing | Lives in |
|---|---|
| where we want to go, and why | [goal.md](goal.md) |
| a decision, boundary, or invariant across the project | [design.md](design.md) |
| a rule only this project needs | [design.md](design.md) |
| a decision, public surface, boundary, or invariant inside one module | `docs/modules/<module>.md`, once modules exist |
| a fact checked (a library has X, a source says Y) | beside the decision or open question it bears on, with its source and date |
| notes from exploring (a spike, a reading, an experiment) | outside `docs/`; only the facts they establish come in, beside what they bear on |
| an open question | [todo.md](todo.md), *Open questions* |
| the next piece of work | [todo.md](todo.md), *Next* |
| work with a decision behind it and no slot yet | [todo.md](todo.md), *Later* |
| the plan of a todo item | `docs/plans/<item>.md` |
| what this is and how to run it | [README.md](../README.md) |
| credit for a method or inspiration taken from others' work, with citations | [README.md](../README.md), *Credits* |
| credit for software the project compares itself against, with a link and the citation it asks for | beside that comparison |
| rules that bind coding agents only | [AGENTS.md](../AGENTS.md) |

## How we work

1. **The goal is only where we want to go.** No decisions, facts, open
   questions or plans in it. It changes when the human says so; an agent
   proposes an edit and waits.

2. **Surface rule changes; don't absorb them.** When a request implies a
   new rule, or a change to one in any doc, propose the edit explicitly
   before applying it.

3. **An open question is closed in two places.** The answer goes to
   [design.md](design.md) or the module doc, with its reason, and the
   todo entry is deleted in the same commit.

4. **A decision is recorded with its reason.** The decision, why, and the
   alternative rejected where there was one. Every decision can change:
   what would change it is part of stating it, not future work. A
   question nobody has answered yet is not a decision; it stays in the
   todo.

5. **Docs hold commitments, not lookups.** Commitments are decisions (what
   was chosen and why), boundaries (which piece owns what, and what does
   not depend on what), and invariants (what must stay true across edits,
   and what breaks if it does not). The test: would someone with the code
   in front of them answer this on their own, and would the answer change
   under an ordinary edit with no decision behind it? Yes to both is a
   lookup (a signature, a parameter list, the steps of an algorithm), and
   it belongs in a docstring, not a doc.

6. **Docs stay true on every commit.** A commit that changes a decision, a
   module's public surface, boundaries or invariants, or a command the
   README shows updates that doc in the same commit.

7. **Future work lives only in the todo.** Other docs say what the
   project *is*. A doc may name a deferral the todo carries, in a
   clause, so the gap reads as deliberate; the plan stays in the todo.
   A todo item too large for its entry may have a plan in
   `docs/plans/<item>.md`, in any form. The commit that finishes the item
   deletes it, and anything decided in it that still holds is in
   design.md or a module doc by then.

8. **Check conventions before locking a decision.** For a new public name,
   type or layout, look up the ecosystem's current conventions, and note
   the source beside the decision where a reader would question the
   choice -- not for every name.

9. **Code comments do not restate the docs.** A docstring states the
   contract of what it is attached to; a comment explains the code it sits
   on. A passage that would stay true with the code deleted belongs in a
   doc.

10. **The README says what this is and how to run it.** A paragraph, then
    commands, each one actually run, then credits for the work it builds
    on. No decisions or invariants.

<!-- ws scaffold 5e91d0c -->
