# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| 1.x | yes: security fixes go into the latest minor version |
| < 1.0 | no; these versions were never tagged |

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it privately through GitHub's [security advisories](https://github.com/breskos/gopher-reward/security/advisories/new) for this repository. Include the version, the package, what an attacker controls (for example a saved file or an HTTP request to `gopher-reward serve`) and, if you can, a small program that shows the problem.

You get an answer within a week. A confirmed problem is fixed in a patch release, and the advisory is published with the release.

## Scope

The parts that read data from outside are the most exposed:

- the readers of saved formats (agents, bandits, checkpoints, transition logs, normalization statistics, ONNX models): they check versions, sizes and values and refuse what they do not expect, and the transition-log reader is fuzz-tested;
- `gopher-reward serve`, which takes decisions and rewards over HTTP and has no authentication of its own: run it behind your service's own access control.

A learned policy that behaves badly on inputs it was not trained on is a limit of learning, not a vulnerability; the [agents guide](docs/agents.md) describes the guardrails for putting a policy live.
