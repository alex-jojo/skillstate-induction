"""Demonstrate a rule revision using three synthetic trajectories."""
import argparse
from pathlib import Path

from .induce_stream import save
from .skill_state import Atom, Point, SkillState


SCHEMA = {"include_sample": (("member", "first_order"), (False, True))}
EXAMPLES = ((True, True, True), (True, False, False), (False, True, False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Write the synthetic vLLM input files")
    args = parser.parse_args()
    state = SkillState(SCHEMA, max_depth=2)
    query = Point("include_sample", (False, True))
    if args.stage:
        folder = args.stage / "inputs" / "demo" / "packing"
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / "schema.json", {
            "schema": SCHEMA,
            "max_depth": state.max_depth,
            "contract": "Decide whether to include a sample. Each trajectory records a packing inspection that reveals whether the sample is required on that order.",
        })
        save(args.stage / "instances.json", [
            {"family": "demo", "instance": "packing", "rounds": len(EXAMPLES)},
        ])
    for index, (member, first_order, required) in enumerate(EXAMPLES, 1):
        trajectory = f"T{index:02}"
        source = f"{trajectory}/1"
        facts = member, first_order
        state.observe(source, Atom(Point("include_sample", facts), frozenset({required})))
        print(f"{trajectory}: {state.guidance(query)}")
        if args.stage:
            bits = "".join("1" if flag else "0" for flag in facts)
            save(folder / f"{index:02}.json", {
                "trajectory": {"id": trajectory, "member": member, "first_order": first_order, "sample_required": required},
                "constraints": {source: [["include_sample", bits, [required]]]},
            })
    print(f"Sources excluding inclusion on a nonmember's first order: {', '.join(state.explain(query, True))}")


if __name__ == "__main__":
    main()
