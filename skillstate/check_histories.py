"""Four public observation readers for a single rule inducer. No reference policies or test tasks."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .archive_io import EMAIL_PROFILES, GIFT_FIELDS, STOCK, json_file, json_lines, mail_observation
from .skill_state import Atom, Point, SkillState


DEPTH = 6
BIT = (False, True)


def atom(slot, facts, *values):
    return Atom(Point(slot, tuple(facts)), frozenset(values))


def mail(z):
    rows = json_lines(z, "公共训练轨迹/布尔环境/MX01/训练轨迹.jsonl")
    state = mail_evidence(rows)
    x = EMAIL_PROFILES[mail_observation(rows[1])[0].bit_length() - 1]
    return state, Point("label", x), "P0", len(rows), []


def mail_evidence(rows):
    domain = ("P0", "P1", "P2", "P3")
    fields = ("failure", "blocked", "no_workaround", "agreed", "sender_is_coo", "urgent")
    state = SkillState({"label": (fields, domain)}, DEPTH)
    for row in rows:
        bit, label, correct = mail_observation(row)
        facts = EMAIL_PROFILES[bit.bit_length() - 1]
        allowed = [v for j, v in enumerate(domain) if (j == label) == correct]
        state.observe(row["id"] + "/1", atom("label", facts, *allowed))
    return state


def gift(z):
    rows = json_lines(z, "Public training trajectories/Gift box/GB01/trajectories.jsonl")
    state = gift_evidence(rows)
    x = tuple(rows[5]["initial"]["order"][k] for k in GIFT_FIELDS)
    unseen = tuple(False for _ in GIFT_FIELDS)
    assert not any(tuple(r["initial"]["order"][k] for k in GIFT_FIELDS) == unseen for r in rows)
    return state, Point("d", x), True, len(rows), [Point("d", unseen)]


def gift_evidence(rows):
    items = tuple(rows[0]["initial"]["shelf"])
    state = SkillState({i: (GIFT_FIELDS, BIT) for i in items}, DEPTH)
    for row in rows:
        x = [row["initial"]["order"][k] for k in GIFT_FIELDS]
        seen = set()
        for j, step in enumerate(row["steps"], 1):
            action, obs = step["action"], step["observation"]
            source = f"{row['id']}/{j}"
            if action["tool"] == "pack" and obs["ok"]:
                item = action["arguments"]["item"]
                if item not in seen:
                    state.observe(source, atom(item, x, obs["reward"] == 1))
                    seen.add(item)
            if action["tool"] == "seal" and obs["ok"]:
                if row["outcome"]["task_success"]:
                    for item in items:
                        state.observe(f"{source}/{item}", atom(item, x, item in obs["box"]))
                elif all(n == 1 for n in Counter(obs["box"]).values()):
                    state.observe(source, *(atom(item, x, item not in obs["box"]) for item in items))
    return state


def tanks(z):
    root = "状态转移环境/水箱/实例TK01/共享训练轨迹"
    rows = [json_file(z, f"{root}/H{i:02}.json") for i in range(1, 21)]
    return tank_evidence(rows), Point("V2/delta_3", tank_profile(rows[2]["steps"][0]["before"])), 0, len(rows), []


def tank_profile(levels):
    return tuple(b for a, c in zip(levels, levels[1:]) for b in (a < c, a == c))


def tank_evidence(rows):
    ops = ("V1", "V2", "V3")
    width = len(rows[0]["steps"][0]["before"])
    fields = tuple(f"tank_{j+1} {op} tank_{j+2}" for j in range(width-1) for op in ("<", "="))
    domain = (-1, 0, 1)
    schema = {f"{v}/delta_{j+1}": (fields, domain) for v in ops for j in range(width)}
    state = SkillState(schema, DEPTH)

    for row in rows:
        for j, s in enumerate(row["steps"], 1):
            before = s["before"]
            for k, after in enumerate(s["after"]):
                allowed = [d for d in domain if max(0, before[k] + d) == after]
                slot = f"{s['valve']}/delta_{k+1}"
                state.observe(f"{row['id']}/{j}/tank_{k+1}", atom(slot, tank_profile(before), *allowed))
    return state


def workshop(z):
    root = "车间加工/W01/共用训练轨迹"
    rows = [json_file(z, f"{root}/R{i:02}.json") for i in range(1, 21)]
    state = workshop_evidence(rows)
    fields = state.schema["calibrate_bench"][0]
    return state, Point("calibrate_bench", (False,) * len(fields)), False, len(rows), []


def workshop_evidence(rows):
    outputs = {op: info["produces"] for op, info in rows[0]["initial"]["tools"].items() if "produces" in info}
    fields = tuple(sorted(outputs.values()))
    state = SkillState({op: (fields, BIT) for op in outputs}, DEPTH)
    for row in rows:
        start = row["initial"]["starting_stock"]
        stock = {outputs[op] for phrase, op in STOCK.items() if f"The {phrase} output is already present" in start}
        assert len(stock) == start.count("output is already present")
        for j, s in enumerate(row["steps"], 1):
            op, obs = s["action"]["name"], s["observation"]
            status = obs["operation"]["status"]
            if op in outputs and outputs[op] not in stock and status in ("processing_completed", "candidate_void"):
                state.observe(f"{row['id']}/{j}", atom(op, [v in stock for v in fields], status == "processing_completed"))
            stock = set(obs.get("observation", {}).get("available_outputs", stock))
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    readers = [("MX01", "bool环境.zip", mail), ("GB01", "多选环境.zip", gift),
               ("TK01", "状态转移环境.zip", tanks), ("W01", "依赖环境.zip", workshop)]
    for name, archive, reader in readers:
        with ZipFile(args.directory / archive) as z:
            state, point, excluded, count, other = reader(z)
        compatible = list(state.alternatives(point))
        assert compatible and excluded not in compatible
        # Certificate extraction is performed on the addressed slot and connected clauses only.
        connected = {point.slot}
        while True:
            added = {a.point.slot for clause in state.evidence.values()
                     if any(a.point.slot in connected for a in clause) for a in clause}
            if added <= connected:
                break
            connected.update(added)
        relevant = {s: c for s,c in state.evidence.items() if any(a.point.slot in connected for a in c)}
        local = SkillState({k:state.schema[k] for k in connected}, DEPTH, relevant)
        certificate = local.explain(point, excluded)
        assert SkillState(local.schema, DEPTH, {s: relevant[s] for s in certificate}).witness(
            [atom(point.slot, point.facts, excluded)]) is None
        reverse = SkillState(state.schema, DEPTH, dict(reversed(state.evidence.items())))
        assert list(reverse.alternatives(point)) == compatible
        restored = SkillState.restore(json.loads(json.dumps(state.checkpoint())))
        assert restored.read(point) == state.read(point)
        extra_results = []
        for p in other:
            reading = restored.read(p)
            first_depth = min(reading["depth_by_answer"].values())
            shallow = SkillState(restored.schema, first_depth, restored.evidence)
            explanations = {v: shallow.explain(p, v) for v, depth in reading["depth_by_answer"].items()
                            if depth > first_depth}
            extra_results.append({"reading": reading, "excluded_at_shallowest_depth": explanations})
        print(json.dumps({"instance": name, "histories": count, "observation_clauses": len(state.evidence),
                          "query": point.slot, "compatible": compatible, "excluded": excluded,
                          "example_refutation": certificate,
                          "read": restored.guidance(point),
                          "extra_queries": extra_results}))


if __name__ == "__main__":
    main()
