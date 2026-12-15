---
name: git-commit-coauthor
description: Generate the correct git commit Co-authored-by trailers for the AI code agent and all contributing models (Claude Code, Codex, OpenCode, ZCode, or DeepSeek Harness with qwen, glm, minimax, deepseek, kimi, step, claude, or gpt models). Use when preparing or writing a commit or squash-merge message, staging a commit, opening a pull request, or attributing AI-assisted changes. Also enforces the RSTSR commit subject convention (`<crate>: <summary>`); PR titles and bodies follow skill `pr-writeup`.
---

## When to add co-authors

Add `Co-authored-by` trailers only when the AI agent materially authored or modified the committed change. Skip for trivial one-liners the user wrote.

## Commit message shape

```
<crate>: <imperative subject>

<body details>

Co-authored-by: Agent Name <Agent Email>
Co-authored-by: Model Name <Model Email>
Co-authored-by: Additional Model Name <Model Email>
```

- Subject better start with the main affected crate, e.g. `rstsr-core: add reshape function`, or better `rstsr-core (fix): correct bug in reshape function`. If many crates are non-trivially affected, just start with `fix/refactor/feat/...` is also okay. This affects non-doc crates.
- Prefer details in the body.
- The trailer block contains the **agent once** and **one trailer per distinct
  contributing model**, with no blank lines between them, after one blank line
  following the body. A single-model change has exactly two trailers.
- Multi-agent changes credit every model that materially implemented, reviewed,
  re-reviewed, or fixed the change. The final squash commit always includes the
  main-session model, plus implementation/fix and review models. Deduplicate a
  model that filled several roles. Purely exploratory unused scouts need no
  trailer.
- Never amend a commit automatically (e.g. to fix style or fold in forgotten
  changes); only amend when the human user explicitly requested it. If the
  commit is already pushed, a follow-up commit is the default fix; force-pushing
  always requires the human user's explicit approval first.

## Resolve agent and models

1. Identify the agent: `Claude Code`, `Codex`, `OpenCode`, `ZCode`, or `DeepSeek Harness` (whichever is running this skill).
2. Identify the main-session model **with version**, e.g. `glm-5.2`,
   `qwen3.5-plus`, and each contributing worker/reviewer model:
   - Claude Code: from the `/model` property.
   - Codex: from `model` in `~/.codex/config.toml`, or the session's active model.
   - ZCode: from the session's active model.
   - DeepSeek Harness: from the session's active model.
3. Use registry-recognized display model names, not provider/model route IDs
   unless both happen to match. For example, a raw route ending in `/k3.1-pro`
   uses display name `Kimi K3.1 Pro`; raw `k3.1-pro` is not a registered family.
4. Resolve emails from the registry below. **Do not guess an email.** If the agent or model is not listed, ask the user explicitly.

## Registry

Authoritative source is `scripts/coauthor.sh` in this skill. Keep this table in sync with it.

Agents:
| Agent | Email |
| --- | --- |
| Claude Code | noreply@anthropic.com |
| Codex | noreply@openai.com |
| OpenCode | 219766164+opencode-agent[bot]@users.noreply.github.com |
| ZCode | service@zhipuai.cn |
| DeepSeek Harness | service@deepseek.com |
| Step Code | opensource@stepfun.com |

Models (match by prefix, case-insensitive):
| Family | Example | Email |
| --- | --- | --- |
| `glm*` | glm-5.2 | service@zhipuai.cn |
| `deepseek*` | deepseek-v4-pro | service@deepseek.com |
| `qwen*` | qwen3.5-plus | qwen-coder@alibabacloud.com |
| `minimax*` | MiniMax-M2.5 | model@minimax.io |
| `kimi*` | kimi-k2.5 | support@moonshot.ai |
| `step*` | step-3.5-flash | opensource@stepfun.com |
| `claude*` | claude-4.6-opus | noreply@anthropic.com |
| `gpt*` | gpt-5.5 | noreply@openai.com |

## Generator

Run the script to get the exact trailer block (avoids mis-typing emails):

```bash
# path via the agent symlink (`.claude` or `.agents`, whichever your setup has):
bash .claude/skills/git-commit-coauthor/scripts/coauthor.sh --agent "Codex" --model "glm-5.2"
```

Output (no blank line between co-authors):

```
Co-authored-by: Codex <noreply@openai.com>
Co-authored-by: glm-5.2 <service@zhipuai.cn>
```

Append it after one blank line at the end of the commit message.

For additional models, run the script once per model with `--model` only and
append each generated line to the first output. Keep the agent trailer once,
put the main-session model next, then list other distinct models in contribution
order:

```bash
bash .claude/skills/git-commit-coauthor/scripts/coauthor.sh --agent "DeepSeek Harness" --model "Kimi K3.1 Pro"
bash .claude/skills/git-commit-coauthor/scripts/coauthor.sh --model "step-5"
bash .claude/skills/git-commit-coauthor/scripts/coauthor.sh --model "glm-5.4"
```

Use this complete block explicitly in a squash-merge body; neither the PR footer
nor GitHub's generated squash body replaces it.

## Pull requests

PR title and body conventions live in skill `pr-writeup`. End the PR body with
the attribution block below (agent and model resolved as above): the canonical
footer, rather than a vendor `Generated with ...` footer.

```md
---

PR summarized by
- Agent: <Agent Name>
- Model: <Model Name>
```
