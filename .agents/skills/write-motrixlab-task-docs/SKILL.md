---
name: write-motrixlab-task-docs
description: Write, restructure, or review bilingual Sphinx/MyST user documentation for MotrixLab — task environments (from simple single-page tasks to reusable task families) and framework-level tutorial pages (concepts, building environments, training, advanced topics) under docs/source/{zh_CN,en}/user_guide/. Use when documenting a registered environment, its runtime contract, configuration, presets, training evidence, or an implemented extension workflow, or when authoring or restructuring tutorial pages and tutorial navigation.
---

# Write MotrixLab Task Docs

Create user-facing MotrixLab documentation from current repository evidence. Keep Chinese and English pages aligned,
state exact runtime semantics, and validate the rendered Sphinx output. Two surfaces are covered:

- **Task-environment pages** (`user_guide/envs/`): follow [references/writing-standard.md](references/writing-standard.md).
- **Framework tutorial pages** (`user_guide/tutorial/`): follow
  [references/tutorial-standard.md](references/tutorial-standard.md) — layered information architecture, macro-before-detail
  ordering, SVG pipeline diagram rules (compact snake layout, chip sub-items, light/dark pairs), and toctree hygiene.

The evidence, bilingual, and validation rules below apply to both surfaces.

## Read the standard

Read the standard for the target surface completely before drafting or restructuring:
[references/writing-standard.md](references/writing-standard.md) for task-environment pages,
[references/tutorial-standard.md](references/tutorial-standard.md) for framework tutorial pages. Apply only sections
supported by the target; do not add empty boilerplate.

## Establish evidence

1. Read repository instructions, the current documentation page, and the closest maintained task page.
2. Locate the environment registration, config factory, environment implementation, relevant model or scene config, training
   config, tests, and referenced media. Skip surfaces that do not exist for the task.
3. Treat current code and declarative config as authoritative. Use tests as supporting evidence, not as a substitute for the
   implementation.
4. Separate shared environment behavior from model-, preset-, algorithm-, and terrain-specific values when those variants
   exist.
5. Verify every dimension, formula, reward term, reset randomization, termination condition, command, path, and performance
   claim before writing it.

Prefer `rg` and concrete source paths. Useful starting searches include:

```bash
rg -n "registry\.env|registry\.envcfg" motrix_envs/src configs/task
rg -n "action_space|observation_space|reward|terminated|truncated|reset|random" motrix_envs/src
rg -n "<env-id>|<environment-class>" docs motrix_envs/tests
```

## Classify the task first

Choose documentation depth from the implemented reuse boundary and user needs, not from a fixed template:

- **Simple task:** one main implementation or preset, few meaningful knobs, and no supported extension contract. Use one page.
  Keep action, observation, reward, termination, and reset explanations concise on that page.
- **Configurable task:** users need substantial runtime-contract or tuning guidance. Keep an overview and add only the design or
  tuning page that answers a distinct user question.
- **Reusable task family:** one stable environment contract intentionally supports multiple models, assets, terrains, or task
  variants. A multi-page structure may include overview, design, tuning, and extension guidance as justified.

Extend the current navigation rather than inventing a second hierarchy. Do not split a short section into its own page. Do not
create an adding-a-robot, adding-a-model, or adding-a-task page unless the repository implements a stable extension workflow
and users are expected to use it.

Keep model/config responsibility boundaries in a short opening explanation when needed. Do not create a standalone boundary,
lifecycle, or configuration-schema chapter by default.

## Write for users

- Lead with what the task does and what the user can configure or run.
- Use exact public names, Env IDs, config fields, units, shapes, and source-derived formulas.
- Use tables for repeated mappings and comparisons. Prefer concise prose or a list when a simple task has only one or two
  obvious items. Follow the table shapes in the writing standard when a table is warranted.
- Explain why each reward or randomization exists, not only how it is computed.
- Distinguish `terminated` failures from `truncated` time limits.
- Distinguish task, initial-state, and observation randomization from physical domain randomization. State explicitly when
  physical parameters are not randomized.
- Describe only implemented capability. Do not turn a plausible design, unused config, or test fixture into a current claim.
- Avoid internal lifecycle narration, implementation history, compatibility notes, and `dataclasses.replace` examples unless
  the user explicitly asks for them.

## Keep bilingual pages aligned

Edit `docs/source/zh_CN/` and `docs/source/en/` together unless the user explicitly scopes the work to one language. Preserve
technical identifiers across languages and translate meaning rather than sentence structure. Use established terminology from
the neighboring pages. Keep section order, figures, tables, and toctree/link changes mirrored on both sides — restructure one
language only together with the other.

## Handle media and performance evidence

Generate videos and posters with the dedicated `docs/scripts/` tools, never placeholder images or ad-hoc `play.py`
recordings; verify camera framing by actually looking at the output before embedding. The exact commands, camera-framing
acceptance rules, and directive syntax are specified in [writing-standard.md](references/writing-standard.md) section 8.
Performance prose must match plot/log evidence.

## Validate and proofread

Run the build checks in [writing-standard.md](references/writing-standard.md) section 10, at minimum:

```bash
git diff --check -- <changed-docs>
.venv/bin/sphinx-build -W --keep-going -b html docs/source <zh-output-dir>
.venv/bin/sphinx-build -W --keep-going -D language=en -b html docs/source <en-output-dir>
```

Use `uv run --extra docs sphinx-build` if the repository virtual environment is unavailable. If registration or generated
environment overview content changed, also run `docs/scripts/generate_env_docs.py --check`.

Then perform the content proofread required by section 10: re-read the finished page and re-derive every quantitative
claim (observation dimensions per group, noise/randomization interval semantics, weights, thresholds, scales, durations)
from the current implementation, and confirm the Chinese and English pages state identical numbers. Do not trust what was
written from memory during drafting.

Inspect the final HTML for the changed page, especially wide tables, formulas, captions, navigation titles, and internal
links. Report warnings or unrelated failures precisely; do not claim an unobserved build succeeded.

## Independent review before submission

After changing user documentation, including small additions and PR-review fixes, obtain a read-only review from a
subagent that did not write the documentation before committing or pushing. One focused reviewer is sufficient; do not
create a multi-reviewer workflow for a small change. Author proofreading and build checks do not replace this review.

Give the reviewer the final diff or commit range, affected bilingual pages, relevant implementation paths, and validation
results with unexecuted checks identified. Require it to read applicable repository/docs instructions, this skill, and the
standard for the target surface. The review must check:

- **User perspective:** answer the user's question; omit unnecessary implementation internals, change history and debugging
  narration. Retain user-relevant safety, compatibility and input/output constraints.
- **Information architecture:** follow the standard's example-first and macro-before-detail guidance; reuse the shared
  workflow rather than presenting an algorithm variant as a parallel process. Do not split thin content into extra pages
  or top-level sections.
- **Evidence:** verify public commands, installation requirements, supported capabilities and limitations against current
  code/configuration. Separate runtime evidence from fixtures, static checks and untested claims.
- **Bilingual alignment:** match structure, examples, technical meaning, numbers and limitations in Chinese and English,
  unless the user explicitly scoped the change to one language.
- **Validation honesty:** distinguish strict builds, generated-HTML/content inspection and visual inspection. A successful
  build or HTML text assertion does not establish visual correctness; report unavailable checks and unrelated failures.

Require concrete findings with file/line, the applicable rule or source evidence, impact and the smallest correction.
Separate factual errors/clear standard violations, nonblocking readability suggestions, and pre-existing issues or
unverified areas. If no actionable findings remain, state that explicitly and list residual validation gaps; a generic
"looks good" is not sufficient. Do not demand unrelated page-wide restructuring or treat stylistic preferences as bugs.

Address factual errors and clear violations, then inspect the final diff. If a correction or later edit changes structure,
examples or technical meaning, ask the same reviewer to recheck the affected portions; if that reviewer is unavailable,
use another reviewer who did not write the documentation. Whitespace-only fixes do not require another review.
Report which suggestions were intentionally not adopted and why. Do not claim documentation completion with unresolved
factual errors or clear violations. If subagents are unavailable, report that independent
review was not performed rather than presenting author self-review as independent review.
