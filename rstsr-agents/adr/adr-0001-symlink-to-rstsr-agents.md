---
sidebar_label: 0001 - Symlink to rstsr-agents
sidebar_position: 1
rstsr_meta:
  date: 2026-08-08
  rstsr_version: "0.7.9"
  ai_generated: true
---

# ADR 0001 - Ecosystem-wide agent config via symlink to rstsr-agents

## Context

The rstsr ecosystem is many repos (rstsr, rstsr-book, rstsr-ffi, device
crates) that all need the same agent configuration - instructions, skills,
rules. Per-repo copies drift out of sync; there is no Cargo-style workspace
include, because agent runtimes do not resolve such paths.

## Decision

All repos share one agent configuration by symlinking `.agents/`, `.claude/`,
and `AGENTS.md` to the single `rstsr-agents` repo. No repo keeps local agent
config, skills, or rules. A relative `../` symlink is the one mechanism every
agent runtime follows, and skills are auto-discovered through
`.claude/skills/`.

## Considered

- Copy-on-bootstrap - rejected (drift).
- Per-repo config - rejected (no single source of truth).

## Consequences

A broken upstream `rstsr-agents` breaks every repo at once. Accepted for
simplicity.

## Amendment (2026-09-06)

- Links point directly at the sibling repository (`.claude -> ../rstsr-agents`,
  `CLAUDE.md -> ../rstsr-agents/AGENTS.md`, and so on), not through intermediate
  pack-root links; the `agent-setup` skill (`skills/agent-setup/scripts/link.sh`)
  in rstsr-agents bootstraps and repairs them. Uniform four links in every repo
  and at the pack root.
- The per-repo override layer now exists, via the gitignored `*.local*` catch-all:
  `AGENTS.local.md` (per-developer instructions, read in addition to
  `AGENTS.md`/`CLAUDE.md`) and `settings.local.json` (personal Claude Code
  settings placed inside rstsr-agents).
- See the AI Agent Workflow page of rstsr-book (`dev/agent-workflow.mdx`, online:
  https://restgroup.github.io/rstsr-book/dev/agent-workflow) for setup.

## Amendment (2026-12-08) - the workflow moved into rstsr

The canonical home is now `rstsr-agents/` inside the `rstsr` repository
([rstsr-agents](https://github.com/RESTGroup/rstsr/tree/main/rstsr-agents));
the standalone `RESTGroup/rstsr-agents` repository is archived and kept
read-only for its history. The decision above is unchanged: every repository
still consumes one symlinked source. The targets are now relative to the
checkout that contains it:

| Consumer | `.claude` / `.agents` target |
| --- | --- |
| `rstsr` | `rstsr-agents` |
| `rstsr/book` | `../rstsr-agents` |
| a sibling repository | `../rstsr/rstsr-agents` |
| pack root | `rstsr/rstsr-agents` |

`CLAUDE.md` and `AGENTS.md` point at the `AGENTS.md` of the same target. A
sibling-repository checkout therefore needs an `rstsr` checkout to use the
workflow. The `agent-setup` skill's script detects these layouts and remains
the supported way to create or repair the links.

The book no longer keeps copies of the ADR corpus: `book/dev/adr/*.mdx` are
symlinks to `rstsr-agents/adr/*.md`, and the book build sets
`resolve.symlinks: false` so Docusaurus keeps the symlink path as the document
identity. The 2026-09-06 pointer to the old `rstsr-book` site is now
[the AI Agent Workflow page](https://restgroup.github.io/rstsr/dev/agent-workflow).

Consequence: the workflow now arrives with an `rstsr` update rather than as an
independent repository, and a workflow change can only be reverted through
`rstsr` history.
