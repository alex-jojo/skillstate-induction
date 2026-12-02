"""Induce an instance skill with one new public trajectory per GPT-6 Sol turn."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

from .check_histories import (
    gift_evidence, json_file, json_lines, mail_evidence, tank_evidence, workshop_evidence,
)
from .skill_state import Branch, SkillState, predict


MODEL = "gpt-6-sol"
INSTANCES = {
    "MX01": ("bool环境.zip", "公共训练轨迹/布尔环境/MX01/训练轨迹.jsonl", "H", mail_evidence,
             "Classify emails. Three ordered positive conditions and a default map to distinct labels. Each of the six facts occurs once. Incorrect submissions exclude only that label."),
    "GB01": ("多选环境.zip", "Public training trajectories/Gift box/GB01/trajectories.jsonl", "R", gift_evidence,
             "Pack exactly one of each required item and seal. Each inclusion condition depends on at most two of five flags. First successful placements provide step labels; a successful seal labels every item. A failed seal alone only rules out the whole box."),
    "TK01": ("状态转移环境.zip", "状态转移环境/水箱/实例TK01/共享训练轨迹", "H", tank_evidence,
             "For V1 compare tanks 1,2; for V2 compare 2,3; for V3 compare 3,4. Each valve and comparison (<, =, >) has one fixed four-tank change vector. Changes are simultaneous with a floor of zero. A failed goal still supplies transitions."),
    "W01": ("依赖环境.zip", "车间加工/W01/共用训练轨迹", "R", workshop_evidence,
            "Each processor requires a fixed set of available outputs. Judge processing legality on stocks where its own output is absent and resources remain. Distinguish a sufficient stock from necessary prerequisites. Repeating a completed operation scraps the workpiece. Reuse existing outputs and submit using the order's designated tool."),
}
INSTRUCTION = """Learn an English operational skill for the current instance. You receive exactly one new trajectory at this round. Prior constraints and the previous working hypothesis are persistent state. Previous model guesses can be wrong. Interpret the new sample, compare it against the evidence, and propose concrete predictive rules. The evidence table has source ID -> disjunction of [slot, feature bits in schema order, allowed outputs]. Clauses on separate lines all hold. A proposal is one candidate, even when it fits. Keep plausible alternatives and record where they differ in notes. History can be insufficient. Do not access files, tools, test examples, or reference policies.

Return just one JSON object with three keys: rules, notes, skill. rules is a patch mapping slot names to candidate decision trees; leave unchanged slots out, use null to retract a proposal. A leaf is a literal output of the slot's exact type. A split is [feature name, tree if true, tree if false]. Use only schema features and at most six splits along a path. Example for an unrelated boolean slot: {"rules":{"flag":["ready",true,false]},"notes":"...","skill":""}. Cover all slots when the evidence permits. notes is your concise updated induction memory in English. On rounds 1 to 19 set skill to an empty string. On round 20 write a standalone English Markdown skill in skill, using concrete conditions, exact outputs, action names, and explicit uncertainty. Use relevant source IDs. For a dynamics task include the action-by-case table. For a classification task give priority and default if supported. For a dependency task distinguish witnessed sufficient conditions from established necessities. No surrounding code fences."""


def compact(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=True, indent=2), encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_bytes())


def prepare(directory, run):
    for instance, (filename, member, prefix, _, _) in INSTANCES.items():
        dest = run / "public" / instance
        dest.mkdir(parents=True, exist_ok=True)
        with ZipFile(directory / filename) as archive:
            rows = (json_lines(archive, member) if member.endswith(".jsonl") else
                    [json_file(archive, f"{member}/{prefix}{i:02}.json") for i in range(1, 21)])
        assert [row["id"] for row in rows] == [f"{prefix}{i:02}" for i in range(1, 21)]
        for row in rows:
            target = dest / (row["id"] + ".json")
            if target.exists() and load(target) != row:
                raise ValueError(f"Different inputs already staged at {target}")
            save(target, row)


def decode_tree(value, features, domain, depth):
    if any(type(value) is type(v) and value == v for v in domain):
        return value
    if depth and isinstance(value, list) and len(value) == 3 and value[0] in features:
        return Branch(features.index(value[0]), decode_tree(value[1], features, domain, depth-1),
                      decode_tree(value[2], features, domain, depth-1))
    raise ValueError("Invalid tree feature, depth, or output type")


def check_proposals(state, rules):
    trees, issues = {}, []
    for slot, rule in rules.items():
        try:
            trees[slot] = decode_tree(rule, *state.schema[slot], state.max_depth)
        except (KeyError, ValueError) as exc:
            issues.append({"slot": slot, "problem": str(exc)})
    for source, clause in state.evidence.items():
        if all(a.point.slot in trees for a in clause) and not any(
                predict(trees[a.point.slot], a.point.facts) in a.allowed for a in clause):
            issues.append({"source": source, "slots": sorted({a.point.slot for a in clause})})
    return issues


def evidence_view(state):
    return {source: [[a.point.slot, "".join("1" if b else "0" for b in a.point.facts), sorted(a.allowed)]
                     for a in clause] for source, clause in state.evidence.items()}


def render_skill(text, state, rules):
    """Include the frozen classifier when its skill refers to a tree stored in state."""
    text = text.strip()
    if "label" not in rules:
        return text + "\n"
    fields, domain = state.schema["label"]
    tree = decode_tree(rules["label"], fields, domain, state.max_depth)
    lines = [text, "", "## Current candidate decision tree", "",
             "Find the row whose conditions all hold. An omitted fact can have either value.",
             "", "| Conditions | Predicted label |", "|---|---|"]

    def add_paths(node, conditions):
        if isinstance(node, Branch):
            fact = fields[node.feature]
            add_paths(node.yes, [*conditions, f"`{fact}=true`"])
            add_paths(node.no, [*conditions, f"`{fact}=false`"])
        else:
            lines.append(f"| {', '.join(conditions) or 'Any input'} | `{node}` |")

    add_paths(tree, [])
    return "\n".join(lines) + "\n"


def infer(prompt):
    executable = os.environ.get("CODEX_APP_RUNTIME_CLI_PATH") or shutil.which("codex.exe") or shutil.which("codex")
    if not executable:
        raise RuntimeError("Codex CLI unavailable")
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "CODEX_THREAD_ID", "CODEX_SESSION_ID"):
        env.pop(key, None)
    cmd = [executable, "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
           "--skip-git-repo-check", "--model", MODEL, "-s", "read-only",
           "-c", 'model_reasoning_effort="low"', "-c", "project_doc_max_bytes=0",
           "-c", 'approval_policy="never"', "-c", "features.shell_tool=false",
           "-c", "features.multi_agent=false", "-c", "features.apps=false",
           "-c", "features.plugins=false", "-c", 'web_search="disabled"', "--json", "-"]
    with tempfile.TemporaryDirectory(prefix="skill-induction-") as empty_dir:
        result = subprocess.run(cmd, input=prompt.encode("utf-8"), cwd=empty_dir, env=env,
                                capture_output=True, timeout=360)
    events = [json.loads(line) for line in result.stdout.decode("utf-8-sig").splitlines() if line.strip()]
    errors = [e for e in events if e.get("type") in ("turn.failed", "error")]
    ends = [e for e in events if e.get("type") == "turn.completed"]
    starts = [e for e in events if e.get("type") == "thread.started"]
    items = [e["item"] for e in events if e.get("type") == "item.completed"]
    finals = [item["text"] for item in items if item["type"] == "agent_message"]
    if result.returncode or errors or len(ends) != 1 or len(starts) != 1 or not finals:
        raise RuntimeError(compact(errors)[-1200:] if errors else result.stderr.decode("utf-8", "replace")[-1000:])
    if any(item["type"] not in ("reasoning", "agent_message") for item in items):
        raise ValueError("Unexpected tool activity in model turn")
    return {"model_requested": MODEL, "provider": "codex_exec", "reasoning_effort": "low",
            "thread_id": starts[0]["thread_id"], "usage": ends[0]["usage"], "text": finals[-1]}


def run_instance(run, instance, until):
    _, _, prefix, decode, contract = INSTANCES[instance]
    dest = run / instance
    dest.mkdir(parents=True, exist_ok=True)
    state, rules, notes = None, {}, ""
    for number in range(1, until + 1):
        source = f"{prefix}{number:02}"
        row = load(run / "public" / instance / (source + ".json"))
        batch = decode([row])
        if state is None:
            state = SkillState(batch.schema, batch.max_depth)
        if state.schema != batch.schema or row["id"] != source:
            raise ValueError("Unexpected schema or trajectory order")
        case = dest / source
        case.mkdir(exist_ok=True)
        prior = evidence_view(state)
        for key, clause in batch.evidence.items():
            assert key.startswith(source + "/")
            state.observe(key, *clause)
        if state.witness() is None:
            raise ValueError(f"Inconsistent evidence at {source}")
        payload = {"instance": instance, "round": number, "contract": contract, "schema": state.schema,
                   "previous_constraints": prior, "previous_proposals": rules, "previous_notes": notes,
                   "new_trajectory": row, "new_constraints": evidence_view(batch),
                   "counterexamples_to_previous_proposals": check_proposals(state, rules)}
        prompt = INSTRUCTION + "\n\n" + compact(payload)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        final = case / "turn.json"
        if final.exists():
            turn = load(final)
            if turn["prompt_sha256"] != digest:
                raise ValueError("Stored turn belongs to a different input")
        else:
            save(case / "request.json", {"instructions": INSTRUCTION, "input": payload})
            turn = infer(prompt)
            turn["prompt_sha256"] = digest
            save(final, turn)
        body = turn["text"].strip()
        if body.startswith("```") and body.endswith("```"):
            body = body.split("\n", 1)[1].rsplit("```", 1)[0]
        response = json.loads(body)
        for key, rule in response["rules"].items():
            if rule is None:
                rules.pop(key, None)
            else:
                rules[key] = rule
        notes = response["notes"]
        issues = check_proposals(state, rules)
        save(case / "checkpoint.json", {"state": state.checkpoint(), "proposals": rules,
                                        "notes": notes, "issues": issues})
        if number == 20:
            skill = response["skill"]
            if not isinstance(skill, str) or not skill.strip():
                raise ValueError("Missing final skill")
            doc = dest / "SKILL.md"
            tmp = doc.with_suffix(".tmp")
            tmp.write_text(render_skill(skill, state, rules), encoding="utf-8")
            tmp.replace(doc)
        print(f"{instance} {source}: {len(state.evidence)} clauses, {len(rules)} proposed slots, {len(issues)} issues", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    staging = modes.add_parser("prepare")
    staging.add_argument("archives", type=Path)
    staging.add_argument("run", type=Path)
    induction = modes.add_parser("run")
    induction.add_argument("run", type=Path)
    induction.add_argument("instance", choices=[*INSTANCES, "all"])
    induction.add_argument("--until", type=int, choices=range(1, 21), default=20)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.archives, args.run)
    elif args.instance == "all":
        failures = []
        with ThreadPoolExecutor(max_workers=len(INSTANCES)) as pool:
            work = {pool.submit(run_instance, args.run, instance, args.until): instance for instance in INSTANCES}
            for future in as_completed(work):
                try:
                    future.result()
                except Exception as exc:
                    failures.append(work[future])
                    print(f"{work[future]} failed: {exc}", flush=True)
        if failures:
            raise SystemExit("Incomplete instances: " + ", ".join(failures))
    else:
        run_instance(args.run, args.instance, args.until)
