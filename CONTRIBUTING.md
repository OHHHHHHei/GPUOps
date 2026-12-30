# Contributing to GPUOps

GPUOps is a CLI-first scheduler for trusted Unix accounts on Linux NVIDIA
servers, controlled from a POSIX machine. See [README](README.md) for setup and
[Architecture](docs/ARCHITECTURE.md) for component and ownership boundaries.

## Develop locally

```bash
uv sync --all-extras
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
node --test tests/test_web_polling.cjs
uv build --wheel
```

Use Python 3.10+ and Node.js 22+ for the browser polling tests. Linux supervisor
tests exercise actual process behavior with synthetic GPU observations. A local
test pass does not establish live SSH, driver, or CUDA readiness.

Type checking covers `src/` with mypy's default settings; strict mode is not
enabled. Run `uv run ruff format .` to format Python files. To omit the bulk
formatting commit from local blame output, configure this checkout once:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

Keep changes focused, explain the behavior they change, and include the checks
you ran. Add tests for meaningful behavior changes. UI changes should include a
local browser check or a screenshot when useful to review the result.

## Preserve the integration contract

The CLI and `--json` output are the public integration surface. Read
[CLI contract](docs/CLI_CONTRACT.md) before changing result fields, exit codes,
manifest semantics, or default host selection. Target a single current release across the controller and Workers.
Preserve existing queues, receipts, submission journals and experiment history
during upgrades. Document any required conversion or rollback limits. Keep examples and the optional Codex skill consistent with the CLI.

Experiment code, environments, data, metrics, and checkpoints belong in the
experiment project. Keep job submission, allocation, logs, recovery, and
cancellation within GPUOps' existing scope.

## Check a built distribution

When changing packaging, installation, or packaged resources, install the built
wheel in a temporary environment and run it outside the checkout:

```bash
uv run python scripts/smoke-installed-distribution.py
```

This existing CI check builds once, installs clients through pip and uv, and
tests Worker installation from both a source archive and a wheel. It checks
isolated environments, runnable entry points, and bundled resources. Regular
`pytest` checks deployment state transitions without rebuilding or installing
GPUOps. All installation checks use temporary directories and require no server.

When changing the skill, run the skill-creator `quick_validate.py` tool if it is
available and review its links and authorization boundaries.

Remote execution or deployment changes also need the
[remote acceptance procedure](docs/ROADMAP.md#remote-acceptance-gate) on an
authorized test server. Documentation and local Web changes do not require a
Worker rollout or GPU use. Record what was actually checked and leave unavailable
checks unverified.

## Share reproducible reports

Include the GPUOps version, operating systems, relevant command, expected and
observed behavior, and a small manifest or JSON error when relevant. Remove
credentials and private experiment data before sharing logs. Do not commit
server registries, SSH keys, remote state, generated logs, or experiment outputs.
Keep host-specific acceptance records private. Share a redacted summary of
results and limitations without usernames, SSH routes, experiment data, or
process command lines from other users.

Contributions are provided under the project's [MIT License](LICENSE).
