# SkillState

SkillState accumulates evidence from one interaction trajectory at a time. It keeps source-indexed constraints over executable candidate rules and queries which predictions remain compatible with the observations. For example, one unsuccessful submission can eliminate a label, a successful packing step can confirm that an item is required, and a failed seal can rule out one complete set of item decisions.

A read can identify agreement within the declared rule class, prefer a prediction with a shallower explanation, or preserve competing predictions. Each instance has its own state. See the [algorithm specification](ALGORITHM.md) for the update, search, and evidence attribution procedures.

## Quick start

Clone this repository and run the following commands from its root. The core and demo use Python 3.10 or newer and the standard library.

```sh
python -m skillstate.demo
```

The demo queries a nonmember's first order after each of three observations. Before the third observation, multiple predictions fit the evidence. After the third, all compatible rules agree that the sample should be omitted.

## Generate a skill with vLLM

Use a running vLLM OpenAI-compatible endpoint serving Qwen3-8B. The endpoint must support JSON-schema response constraints. The client uses Qwen3's non-thinking chat template.

```sh
python -m skillstate.demo --stage runs/demo
python -m skillstate.vllm_stream runs/demo --endpoint http://127.0.0.1:8000/v1 --model Qwen3-8B
```

The runner sends one new trajectory per request, along with prior constraints, the previous proposals, and their counterexamples. Instances can run in parallel. The demo skill is written to `runs/demo/skills/demo/packing/SKILL.md`. Each round saves the request, model response, and state checkpoint. Run the same command again to reuse matching saved responses.

For your own environment, stage a run with this layout.

```text
run/
  instances.json
  inputs/<family>/<instance>/
    schema.json
    01.json
    02.json
    ...
```

- `instances.json` is an array of objects with `family`, `instance`, and `rounds`.
- `schema.json` defines a public `contract`, `max_depth`, and `schema`. The schema maps each decision slot to a pair consisting of ordered Boolean feature names and a finite output domain.
- Each numbered JSON file contains one `trajectory` and its `constraints`. Each key in `constraints` is a source ID such as a trajectory and step. Its value is a disjunction of atoms. Each atom is `[slot, feature_bits, permitted_values]`. Feature bits follow the slot's declared feature order. The state requires every sourced clause to hold.

## Benchmark adapters

The included adapters support 16 benchmark environments across Boolean classification, multi-select, state prediction, and action dependency. Their entry points consume the original public training inputs.

```sh
# Replay the four archived examples using the deterministic engine.
python -m skillstate.check_histories PATH_TO_PUBLIC_ARCHIVES

# Extract the four public trajectory streams in the legacy archive layout.
python -m skillstate.induce_stream prepare PATH_TO_PUBLIC_ARCHIVES runs/four

# Run the original four-instance client with a signed-in Codex CLI.
python -m skillstate.induce_stream run runs/four all

# Stage the 16 benchmark streams, then run them through vLLM.
python -m skillstate.first16_inputs PATH_TO_SINGLE_TRAJECTORY_REQUESTS runs/four/public runs/first16
python -m skillstate.vllm_stream runs/first16 --model Qwen3-8B --concurrency 16
```

`PATH_TO_SINGLE_TRAJECTORY_REQUESTS` has a `<family>/<instance>/*.json` layout with twenty public single-trajectory message arrays per instance. The four original instances use the corresponding extracted archive trajectories to preserve their original order.

## Scope of verification

The engine checks whether the accumulated constraints are jointly satisfiable within the configured depth. The model-assisted runners also record contradictions in the model's proposed rules under `issues` in each checkpoint. The current runners export the model's final Markdown even when those diagnostics contain contradictions. A completed file therefore records an induction result. Rule recovery and held-out task success require separate verification.
