## Target branch

- [ ] This is a normal PR from a fork targeting upstream `main`.
- [ ] This is a `hotfix/*` PR from a fork targeting upstream `stable`.
- [ ] This is a maintainer release PR from `main` to `stable`.
- [ ] This is a maintainer stable-patch back-merge from upstream `stable` to
      `main`.
- [ ] I selected `Motphys/MotrixLab` as the base repository and the correct base
      branch in GitHub's compare-across-forks UI.
- [ ] For a fork PR, I synchronized my topic branch with the latest upstream
      target branch before opening or updating this PR.

## Summary

<!-- What changed and why? -->

## Issue

<!-- Link the issue, discussion, or design document. Use `Fixes #123` when the
     PR should close an issue automatically. -->

## Validation

<!-- Record exact commands and results below, including skips and checks not run
     with reasons. Select tests by affected behavior; do not mark an unexecuted
     check as passed. Documentation-only changes may use documentation checks
     instead of Python tests. See CONTRIBUTING.md#tests-and-checks. -->

- [ ] Fast tests: `python -m pytest -q -m "not slow and not integration"`
- [ ] Relevant slow regressions: `python -m pytest -q -m "not integration and slow"`
- [ ] Relevant integration tests: `python -m pytest -q -m integration`
- [ ] `prek run --all-files`
- [ ] CI checks pass for this PR
- [ ] Documentation updated (if applicable)
- [ ] Third-party attribution updated (if applicable)

Commands, results, and reasons for skipped or unexecuted checks:

<!-- Include affected test paths and required runtimes/hardware. Distinguish
     dependency resolution, dry-run/install plans, actual installation, and
     runtime/hardware execution. Skips or static checks do not prove runtime
     compatibility. -->

## Privacy and sensitive information

<!-- Applies to human contributors and AI agents. Review before committing,
     pushing, or publishing PR content; do not paste unreviewed local output.
     See CONTRIBUTING.md#privacy-and-sensitive-information. -->

- [ ] I reviewed the diff and all commits to be pushed, plus the PR text, logs,
      screenshots, and attachments, for sensitive and private local information.
- [ ] No credentials, tokens, keys, `.env` contents, private URLs, internal or
      customer data, or sensitive robot data are included.
- [ ] Unnecessary local usernames, home paths, hostnames, email addresses,
      private IPs, and device identifiers are removed or replaced with neutral
      placeholders; no unintended local configuration or generated artifacts
      are included.

## Compatibility and migration

<!-- Describe breaking changes, configuration changes, supported platforms, or
     migration steps. Write "None" when not applicable. -->

## Safety and release impact

<!-- Mention platform/backend changes, performance impact, migration steps,
     asset/license changes, hardware testing, and safety limitations. -->
