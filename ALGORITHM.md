# Learning skills as constraints on executable rules

**Inputs.** The public observation and action contract, training trajectories for an instance, and a fixed rule language and search budget shared across instances. The persistent output is a SkillState. The execution-time output is a short instruction for the decisions involved in the current task.

## Representation

A prediction point is a named decision or observable quantity with its context. Each point has an output type. For example, a point can ask for the label of a message, the inclusion of an item, the change in a quantity given an action, or the legality of an action given the available resources. Each decision is represented by a program taking public context features as inputs. A complete hypothesis assigns a program to every decision. A hypothesis can therefore predict a vector, a set, or a series of steps by evaluating its component programs. The prototype uses finite-valued decision trees over Boolean features, with the same maximum depth for every decision in all four families.

An observation yields zero or more constraints. Each constraint is a disjunction of permitted values at prediction points, with its source trajectory and step. The state combines all constraints by conjunction. This retains information from failures that only identify a mistake somewhere in a multi-action result. Fields without relevant feedback impose no constraint. Two raw observations with the same context can describe different stages, so action, stage and observable inventory must be included wherever the contract makes them relevant.

The state stores the public vocabulary, rule class and budget, and source-indexed constraints. Together they define all compatible hypotheses. Witness programs and explanations can be cached without changing the meaning of the state. Each instance has its own state. Persisting and restoring it preserves the distinction between an excluded answer, a merely disfavored answer and an unexamined context.

## Update and read

```text
UPDATE(S, trajectory, public_contract):
    for observed step in trajectory order:
        extract only constraints licensed by the public contract
        attach source IDs and append the constraints to S
    if no hypothesis satisfies S:
        flag inconsistent and retain the conflicting sources
    return S

READ(S, prediction point q):
    for each value v in the public output type of q:
        search for a hypothesis satisfying all constraints and h(q) = v
        if one exists, record the shallowest depth permitting v
    render agreement, tentative preference, or remaining alternatives for q
    return guidance; preserve S for the next update
```

The search may return concrete competing rules, one for each answer. A singleton is determined only within the declared class. When multiple outputs fit, a unique shallowest answer is tentative. When several answers tie at the shallowest depth, report the tie. A bounded search returning no model warrants a conflict report only after the permitted class has been exhausted. Resource-limited incomplete searches must report unknown. If all hypotheses are ruled out, inspect a subset of conflicting observations, the decoder, and the rule language. A change of vocabulary or depth requires replaying the stored observations under the new version.

In the reference engine a decision-tree leaf holds a constant of the declared output type. A split on a public feature is legal when both children admit a consistent subtree within the remaining depth. Joint constraints are checked against a complete assignment of trees. A failed disjunction branches on each alternative that could satisfy it. Certificates of exclusion are obtained by deleting observations while checking that the excluded answer is still impossible. The result is subset-minimal, and can contain more than one trajectory.

For a multi-step task the executor supplies a set of currently relevant prediction points, for example legality of candidate actions or outcomes after a specified action. The reader returns local conditions, effects and remaining alternatives. Jointly constrained recommendations must be checked together against one compatible assignment before emitting a complete plan. Individual possible answers cannot in general be combined arbitrarily. The current prototype exposes per-point text and a joint witness query. It does not implement natural-language goal decomposition or a general planner.

## Protocol boundary and verification

Only observation decoding, value domains and vocabulary depend on the public environment contract. A decoder may extract an order flag, read a submitted label, distinguish a first placement from a duplicate, or preserve an observed before/after vector. It may not supply hidden item predicates, required prerequisites or reference transitions. The same search, evidence update, ranking and readout apply to all families. A learned front end could propose grounded features with source spans; its extraction accuracy and search coverage would need separate evaluation.

`python -B -m skillstate.check_histories PATH_TO_ARCHIVES` reads 20 public histories from each of MX01, GB01, TK01 and W01, reusing public field decoders from the preceding replay. The four views cover message labels, all eight item predicates and joint failed seals, valve-conditioned changes to the four tanks, and processing legality respectively. Workshop publication and planning are outside this diagnostic. The script checks selected queries, source certificates, reverse-order consistency and serialized checkpoint restoration. No model, hidden policy, answer key or test question is used. The depth limit of six is an illustrative shared configuration, not a tuned performance claim.
