---
name: agent-setup
description: Bootstrap or repair the rstsr agent symlinks (.claude, .agents, CLAUDE.md, AGENTS.md -> the rstsr-agents/ directory in rstsr) in a repository checkout or pack root. Use when setting up a new checkout, when skills or instructions are not discovered, or when links dangle after moving or renaming directories.
---

# agent-setup: symlink bootstrap for the rstsr agent workflow

Every rstsr checkout carries four gitignored symlinks pointing at the
`rstsr-agents/` directory in the `rstsr` repository; this skill creates and
repairs them with its script.

| Symlink | Points to | Consumer |
| --- | --- | --- |
| `.claude` | `rstsr-agents` (relative to the checkout) | Claude Code: skill discovery, `settings.json` |
| `.agents` | `rstsr-agents` (relative to the checkout) | agent-agnostic convention |
| `CLAUDE.md` | `<target>/AGENTS.md` | Claude Code instruction entry |
| `AGENTS.md` | `<target>/AGENTS.md` | Codex, OpenCode, other AGENTS.md-aware tools |

The target depends on the checkout: `rstsr-agents` from `rstsr`,
`../rstsr-agents` from `book/`, `../rstsr/rstsr-agents` from a sibling
repository, and `rstsr/rstsr-agents` from the pack root. Relative links keep
the pack directory movable as a whole. Full rationale and troubleshooting:
`rstsr-agents/README.md`.

## Usage

```bash
# from the rstsr checkout (root)
rstsr-agents/skills/agent-setup/scripts/link.sh

# from book/
../rstsr-agents/skills/agent-setup/scripts/link.sh

# from a sibling repository (needs the rstsr checkout beside it)
../rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh

# at the pack root
rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh

# standalone: point at the rstsr-agents directory explicitly
bash /path/to/rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh \
  --source /path/to/rstsr/rstsr-agents
```

Run it once per checkout (including `book/`) and once at the pack root if
sessions are opened there. It is idempotent: correct links are skipped,
foreign symlinks are re-pointed with a report, `--check` dry-runs.

## Safety rules

- A **real file** occupying a link name (e.g. the developer's own `CLAUDE.md`)
  is **refused** - never overwrite it. With `--force` it is moved to
  `<name>.agents-backup` first. Say what you are about to replace and why.
- Symlink creation needs no special confirmation; report what was created.

## When things look broken

- Skills or instructions not discovered: `ls .claude/skills/` through the
  symlink; if it fails, re-run this script (it repoints dangling links), then
  restart the agent session.
- After moving or renaming a checkout (the `rstsr` checkout relative to the
  consumer): re-run this script per repository with `--check` first.
- Links still point at the old standalone `../rstsr-agents`: re-run the script
  from the consumer; it repoints foreign symlinks to the new target.
