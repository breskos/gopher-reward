# Ideas

This file collects what gopher-reward could build but does not plan yet. Nothing here is a commitment. An idea moves to the [roadmap](ROADMAP.md) when it has a user, a gate and a version. The focus that decides this is in the [README](README.md): agents that run inside a Go service, learn from delayed outcomes, and change their policy only after a check.

Three kinds of entries follow: candidates (small additions that fit the focus), not planned (things that are outside the focus, with the reason and what would have to change), and visions (larger directions that need research first).

## Candidates

These fit the focus and are small enough to be a version when someone needs them.

- **C1. Categorical return distributions (C51).** The quantile variant covers the distributional case. A categorical head would be an option for users who need fixed support between known bounds. Effort: small.
- **C2. Implicit quantile networks (IQN).** A head variant of the quantile network with sampled quantile levels. Effort: small to medium.
- **C3. More safety test environments.** Environments with hard limits, for example a battery that must not run empty, a stock that must not go negative, a queue with a service level. They test constrained learning (v0.25) with a known answer.
- **C4. More standard environments.** Acrobot, a small taxi task, a frozen lake with slipping, a multi-step inventory. Each with a known optimum and a seeded reset, for tests and examples.
- **C5. Advantage-weighted regression for continuous actions (AWAC).** An offline method that stays close to the logged policy. An alternative to the offline learners of v0.12.
- **C6. Posterior sampling for tabular problems.** For small discrete problems with a known transition model. Useful as a baseline for the bandits and the chain environment.
- **C7. Phasic policy updates, MPO, D4PG.** Policy-gradient and actor-critic variants for continuous control. Each adds code without a new use case, so each waits for a user.

## Not planned

These are outside the focus. Each entry says what would have to change for it to be reconsidered.

- **Model-based learning with image inputs.** World models with convolutional encoders need convolution and a GPU-sized memory budget. Reconsider only with convolution in gopher-learn and a use case that has images.
- **Learning from images and Atari-type environments.** Same reason. Observations are vectors.
- **Multi-agent learning.** The agent of the focus acts alone in one service. Reconsider if a use case needs several agents that share a state.
- **Training clusters and several machines.** The focus is one service on one machine. Reconsider if a use case is too large for one machine, which is not expected for small policies.
- **GPU and cgo backends.** The library stays pure Go and embeddable. A backend could be an optional package, never a requirement.
- **Attention and sequence transformers, including decision transformers.** They need attention layers in gopher-learn. The recurrent networks of v0.6 cover the memory needs of the focus.

## Visions

These are directions that need research first. Each one would start with a short design note and a use case.

- **Shields for actions.** A rule layer that vetoes an action when a learned or written constraint would be broken, beyond the masks of v0.13. The veto is logged, so the decision can be audited.
- **Policies that can be read.** Distilling a trained policy into a small decision tree or a rule list for review by people who own the decision, with the fidelity measured on the logged states.
- **Canary rollouts for policies.** Send a fraction of the traffic to a candidate, judged by the guardrail of v0.5 on the live events, and widen the share only while the guardrail holds.
- **Learned simulators from logs.** A model fitted to the logged transitions of a service, used to test a policy before the guardrail is asked. Its error must be measured against held-out logs, or the test means nothing.
- **Human approval in the loop.** A policy change that waits for a named person to approve it, with the evidence attached: estimates, intervals and the drift history.
- **Preference-based reward learning.** A reward model fitted to pairwise human preferences over logged outcomes, for decisions where no number describes success.
- **Several objectives.** A front of policies for two or more rewards, with a choice made by a stated rule, for example a fixed trade-off between revenue and waiting time.
- **Semi-Markov decisions with real time.** Decisions whose actions take a random time, with the discount depending on the elapsed time. Common in queues and maintenance.
- **Options and hierarchies.** Temporally extended actions, for example a repair that takes several steps and is handled as one decision.
- **Fairness constraints in bandits.** The constrained learning of v0.25 applied to exposure or price fairness across groups.
- **Compiling policies for browsers and devices.** A policy as a small WebAssembly module, using the pure-Go build that the library already checks in CI.
- **Learning across services under privacy limits.** Sharing value functions or statistics between services without sharing the logged records.
