# Privacy And IP Review

This repository is a curated public subset of a larger research workspace.

## Excluded

- raw HDF5 datasets
- model checkpoints and learned `.pt` artifacts
- generated videos, full logs, and environment snapshots
- private server names, private IPs, usernames, and absolute local paths
- shell histories, secrets, tokens, and credential material
- vendored third-party repositories

## Included

- experiment scripts needed to reproduce the TRM paper diagnostics
- small published CSV summaries and figures
- lightweight self-contained non-TwoRoom benchmark
- reusable pairwise-head utility code

## Suggested Pre-Push Checks

```bash
rg -n "(server-100|science-center|gyx@|100\\.64|10\\.80|/home/|/root/|Users[\\\\/]lcc43|ghp_|github_pat_|PRIVATE KEY)" . -g "!docs/privacy_review.md"
rg -n "[A-Za-z]:\\\\" . -g "!docs/privacy_review.md"
rg -n "(?i)(api[_-]?key|password|secret|token)\\s*[:=]" . -g "!docs/privacy_review.md"
git status --short
```

Any real finding should be removed before pushing. Result table labels that mention generic experiment names are acceptable; machine-specific paths and credentials are not.
