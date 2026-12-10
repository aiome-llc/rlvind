# RLVIND: A Training Gym for Neural Computation

**Reinforcement Learning with Verifiable Inverse Nonlinear Dynamics**

## The idea

Train a model to make other models better.

RLVIND trains agents through experiments on neural computation. Its environments cover neural network training,
checkpoint intervention and weight programming, and empirical evaluation. The immediate objective is transferable
competence in investigating and improving unfamiliar neural systems. The longer-term hypotheses are that this
competence can support recursive self-improvement and generalize to understanding and controlling other nonlinear
systems, including those in biology, chemistry, and physics.

The core loop is simple:

1. Build many reproducible target models, each with a task, tools, an evaluation, and a strict compute budget.
2. Ask a capable learner to investigate and improve them. Reward measured held-out results and train the learner
   with RL.
3. As tasks become easy, increase target difficulty, baseline quality, and architectural diversity.
4. Repeat, continuously measuring transfer on unfamiliar targets held out from training.

This is **the bitter lesson squared**: targets learn to solve problems, while the learner learns how to make learning
and computation work better. Supply tasks, tools, compute, and verifiable rewards; let RL discover the strategies.

## Why neural computation comes first

Neural computation provides a renewable supply of meaningful experiments. We can construct architectures, datasets,
training runs, checkpoints, and inference setups; ask a learner to diagnose and improve them; and measure the outcome.
Every episode yields a verifiable training signal without requiring a human to supply the solution.

It is also an unusually controllable laboratory. We can snapshot a network's state, clone it, inspect activations and
gradients, modify weights or code, and run controlled comparisons. Neural systems are both a practical subject in
their own right and an ideal first instrument for training experimental agents.

A motivating existence proof is
[*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/), which reported that
a frontier model improved Qwen3.5-0.8B on MATH-500 from 7.9% to 48.1% under their
[evaluation protocol](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) through targeted
weight edits guided by practice feedback without gradient-based training. Follow-on benchmarks such as
[WeightProgramBench](https://huggingface.co/datasets/neilkale/WeightProgramBench) package single-turn weight
construction on small games as a lightweight reference point, though single-turn synthetic construction isolates only
one narrow slice of the problem (and WeightProgramBench has published solutions for three of its five held-out MinAtar
games in the [Experiment 5 logs](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp5_write_from_scratch), as
well as undeclared licenses on its converted training games).

RLVIND moves beyond isolated demonstrations and toy weight puzzles to ask what happens when we systematically train
multi-turn experimental competence on realistic neural systems, then progressively raise the bar.

## The gym

There are two roles:

- **Learner:** the capable model receiving RL updates across episodes.
- **Target:** the network, checkpoint, or training process the learner investigates and improves within an episode.

### Episode contract

Each environment defines a fixed contract before the episode starts:

| Component | Contents |
| --- | --- |
| Target | A reproducible model snapshot or training setup, with its task and baseline score |
| Objective | The target metric, required behavior, and any quality, preservation, or cost constraints |
| Development access | Dev data, probing tools, tensors/activations, and execution feedback inside the sandbox |
| Actions | Code, data, architecture, training recipe, inference settings, or weights the learner may modify |
| Budget | Hard caps on target compute (FLOPs/tokens/steps) and learner inference turns |
| Submission | An executable change, model artifact, candidate selection, or quantitative prediction |
| Evaluation | An environment-owned procedure that scores the submission independently on held-out cases |

The environment controls the scoring rule, held-out data, and isolation boundary. A learner's own development tests
inform its decisions, while final scoring runs independently outside the learner's workspace. State is restored
cleanly between attempts and baseline comparisons, and all actions, resource consumption, and artifacts are logged
for reproducibility.

### Environment families

The gym spans three complementary families of neural computation work:

| Family | Example actions | Measured outcome |
| --- | --- | --- |
| Training & adaptation | Probe diagnostics; change optimization, initialization, data selection, regularization, or architecture | Held-out quality at a fixed compute budget, or compute to reach a target quality |
| Checkpoint intervention & weight programming | Inspect weights, activations, and failure modes; edit, repair, merge, prune, or recover quantized checkpoints | Task performance under compute, data, and capability-preservation constraints |
| Evaluation & generalization | Probe checkpoints or candidate interventions under a tight budget; select candidates or predict outcomes | Selection quality or prediction accuracy on hidden experiments committed in advance |

Rather than relying on brittle syntactic prohibitions (such as banning gradients), budgets are enforced primarily
through **physical compute and data limits**. When total target compute for an entire episode is tightly bounded—for
example, a small multiple of a single baseline run—blind hyperparameter search cannot brute-force the problem; the
learner must spend a fraction of its budget on informative white-box diagnostics and make targeted interventions.
Specific tasks can still restrict actions when isolating a capability (such as direct weight repair or inference-only
optimization), and preservation checks guard against improvements that quietly break other capabilities.

### Training loop

```text
initialize a capable learner
initialize a population of reproducible neural computation tasks
reserve separate validation and untouched final test families

repeat:
    sample targets and objectives from the training population
    provision each attempt with an isolated starting state and compute budget
    let the learner probe, run experiments, and submit a result
    score submissions independently on held-out cases for training rewards
    update the learner with RL from the measured rewards
    periodically measure transfer on reserved validation families
    increase target difficulty and diversity as performance saturates
```

### Rewards and budget accounting

For improvement tasks, reward measures held-out score gain over the starting target under the fixed episode budget,
accounting for meaningful regressions on preservation checks. For efficiency tasks, reward measures reduced compute
or latency at a required quality floor. For selection and prediction tasks, reward uses a fixed outcome or calibration
metric on predictions committed before hidden runs execute.

All experimental attempts—including failed runs, discarded edits, and noisy probes—count against the episode budget.
Learner inference compute and target compute are tracked separately, alongside the cost of environment generation and
final evaluation. Stochastic targets are evaluated across matched seeds and repeated runs so RL optimizes genuine
improvements rather than evaluation noise.

An episode can yield a verifiable reward without requiring a complete theoretical explanation. Measured gains
establish effects under tested conditions; deeper understanding can be tested directly through out-of-distribution
predictions and interventions.

## Progressive overload

Start with targets cheap enough to support large RL rollout volumes yet realistic enough to reflect genuine neural
optimization and failure modes. As competence grows, increase load along five dimensions:

| Dimension | Progression |
| --- | --- |
| Model complexity | Small real architectures to larger, more varied, and hybrid/sparse models |
| Task difficulty | Controlled workloads to realistic language, vision, algorithmic, and dynamical-system tasks |
| Improvement difficulty | Flawed or naive setups to strong, well-tuned baselines |
| Experimental horizon | Short diagnostic interventions to decisions whose payoffs emerge over longer runs |
| Transfer | Familiar architectures and datasets to unseen model families, domains, and external codebases |

Retain a mixture of easier and harder tasks so the curriculum keeps producing clean RL gradients as capabilities
advance. Coding agents can assist in constructing and maintaining the task population, while held-out evaluation
suites remain strictly isolated.

## Measuring transfer

Training episodes use episode-level held-out cases to compute RL rewards. A completely separate evaluation suite
measures generalization and supplies no RL updates, organized at three levels:

1. **In-family generalization:** new instances, seeds, and datasets within familiar task families.
2. **Unfamiliar targets:** architectures, domains, and externally authored training/model code excluded from training.
3. **Cross-family transfer:** entire environment families excluded from training (for example, evaluating prediction
   and selection competence after training on improvement tasks).

Validation tasks guide curriculum adjustments, while a final test suite stays untouched for reporting. Progress is
measured against three baselines under matched experimental budgets:

- **Starting learner:** the pre-RL checkpoint with the same tools and episode budget.
- **Standard search/optimization:** equal-budget black-box HPO (such as random search, Optuna, or ASHA) where
  applicable.
- **Equal-compute conventional RL:** the same starting learner trained with equal RL compute on standard coding and
  math tasks, testing whether neural-computation environments provide signal that general coding/math RL does not.

The central empirical question for the first phase is:

> As we spend more RL compute on progressively harder neural computation tasks, does the learner become measurably
> better at improving unfamiliar models at a matched experimental budget?

The first milestone is a reproducible gym and a rising held-out transfer curve that beats both the starting checkpoint
and equal-budget black-box search, with uncertainty reported across repeated runs.

## Two longer-term hypotheses

### Recursive self-improvement

Initially, the learner improves external targets. As its competence grows, targets can progress toward larger models
and eventually checkpoints, inference paths, and training procedures related to the learner itself.

The test for recursion is empirical: does an improved successor produce stronger subsequent improvements under
comparable resource budgets, verified across unfamiliar targets as well as its own capabilities? The central
uncertainty is whether experimental skills learned on smaller targets transfer up the capability ladder. RLVIND
treats this as a curve to measure rather than an assumption.

### Understanding nonlinear systems

The broader scientific ambition is to train agents that understand nonlinear dynamical systems through active
experimentation: choosing informative probes, detecting hidden structure, predicting out-of-regime behavior, and
designing effective interventions.

Within neural computation, these habits can be tested directly by asking the learner to predict which regimes an
intervention will help before testing those predictions on new regimes. Transfer to biology, chemistry, and physics
is a separate hypothesis that must earn its own evidence under those domains' observation noise, intervention limits,
and evaluation rules. Recursive self-improvement and scientific transfer can each be evaluated independently on their
own merits.

## Why RLVIND

- **Verifiable:** rewards come from independent execution and held-out measurement, scoped clearly to the conditions
  tested.
- **Inverse:** the learner works backward from observed or desired behavior toward the parameters, architectures, and
  training procedures that produce it.
- **Nonlinear dynamics:** expresses the long-term scientific horizon, starting from neural networks—the most
  controllable and renewable nonlinear systems available—and following the evidence wherever it transfers.

See the [execution plan](plan.md) for the concrete Pilot 1 architecture, task suite, compute setup, and milestones.
