"""Run independent sequential SkillState inductions against a vLLM endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from .induce_stream import (INSTRUCTION, SkillState, check_proposals, compact, decode_tree,
                           evidence_view, load, render_skill, save)
from .skill_state import Atom, Point


def group_evidence(state):
    groups = {}
    for source, clause in evidence_view(state).items():
        key = compact(clause)
        if key not in groups:
            groups[key] = {"clause":clause, "first":source, "last":source, "count":0}
        group = groups[key]
        group.update(last=source, count=group["count"]+1)
    return list(groups.values())


def schema_view(schema):
    layouts = []
    slots = {}
    for slot, layout in schema.items():
        if layout not in layouts:
            layouts.append(layout)
        slots[slot] = layouts.index(layout)
    return {"feature_list_and_output_domain_by_index":layouts,"layout_index_by_slot":slots}


def output_format(schema, final, max_depth):
    definitions, slots = {}, {}
    for i,(features, domain) in enumerate(schema["feature_list_and_output_domain_by_index"]):
        leaf = {"enum":domain}
        definitions[f"l{i}d0"] = leaf
        for depth in range(1, max_depth + 1):
            if not features:
                definitions[f"l{i}d{depth}"] = leaf
                continue
            child = {"$ref":f"#/$defs/l{i}d{depth-1}"}
            branch = {"type":"array","prefixItems":[{"enum":features},child,child],
                      "items":False,"minItems":3,"maxItems":3}
            definitions[f"l{i}d{depth}"] = {"anyOf":[leaf,branch]}
    for slot,i in schema["layout_index_by_slot"].items():
        slots[slot] = {"anyOf":[{"type":"null"},{"$ref":f"#/$defs/l{i}d{max_depth}"}]}
    obj = {"type":"object","properties":{
            "notes":{"type":"string"},
            "rules":{"type":"object","properties":slots,"additionalProperties":False},
            "skill":{"type":"string"} if final else {"type":"string","enum":[""]}},
           "required":["notes","rules","skill"],"additionalProperties":False,"$defs":definitions}
    return {"type":"json_schema","json_schema":{"name":"instance_skill_update","schema":obj}}


def complete(endpoint, model, messages, cap, response_format, attempt):
    body = {"model":model,"messages":messages,"temperature":0 if attempt==1 else 0.25,"max_tokens":cap,
            "chat_template_kwargs":{"enable_thinking":False},"response_format":response_format}
    req = Request(endpoint+"/chat/completions",data=compact(body).encode(),headers={"Content-Type":"application/json"})
    try:
        with urlopen(req,timeout=600) as conn:
            return json.load(conn)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read(1200).decode(errors='replace')}") from exc


def turn(config, case, payload, rounds, max_depth):
    final = payload["round"] == rounds
    instruction = INSTRUCTION
    if rounds != 20:
        instruction = instruction.replace(
            "On rounds 1 to 19 set skill to an empty string. On round 20",
            f"Before the final round, set skill to an empty string. On round {rounds}",
        )
    if max_depth != 6:
        instruction = instruction.replace("at most six splits", f"at most {max_depth} splits")
    messages = [{"role":"system","content":instruction+" The public interface in the input describes the environment. Follow this message for the response format. One schema layout is shared by the slots assigned its index. Identical prior constraints are grouped with first and last source and multiplicity; the state retains all source IDs. Start with a one- or two-sentence evidence note. Emit only necessary changed slots in rules; an empty patch is valid. Prefer shallow trees. On the final round write actionable English instructions in skill."},
                {"role":"user","content":compact(payload)}]
    fingerprint = hashlib.sha256(compact(messages).encode()).hexdigest()
    target = case/"turn.json"
    if target.exists():
        old = load(target)
        if old["prompt_sha256"]!=fingerprint or old["model"]!=config.model:
            raise ValueError("Checkpointed model response belongs to a different prompt or model")
        return old["response"]
    fmt=output_format(payload["schema"],final,max_depth)
    save(case/"request.json", {"model":config.model,"messages":messages,"enable_thinking":False,"response_format":fmt})
    failure = ""
    for attempt in range(1,5):
        try:
            msgs = messages if not failure else [*messages,{"role":"user","content":"Return valid JSON with an object rules, a string notes and a string skill. Keep it concise. Previous response issue: "+failure[:240]}]
            cap = min(8192, (4096 if final else 2048) + (attempt-1)*1536)
            raw=complete(config.endpoint, config.model, msgs, cap, fmt, attempt)
            save(case/f"response-{attempt}.json",raw)
            choice=raw["choices"][0]
            if raw["model"]!=config.model or choice["finish_reason"]!="stop":
                raise ValueError(f"Incomplete response for {config.model}: {choice['finish_reason']}")
            response=json.loads(choice["message"]["content"])
            if not isinstance(response["rules"],dict) or not isinstance(response["notes"],str):
                raise ValueError("rules must be an object and notes a string")
            if final and not (isinstance(response.get("skill"),str) and response["skill"].strip()):
                raise ValueError("skill must contain the standalone final Markdown")
            save(target,{"model":raw["model"],"id":raw["id"],"usage":raw["usage"],"attempt":attempt,
                         "prompt_sha256":fingerprint,"response":response})
            return response
        except (ValueError,KeyError,TypeError,RuntimeError,OSError) as err:
            failure=str(err)
            print(f"{case.relative_to(config.run_dir)} attempt {attempt}: {failure}",flush=True)
            if attempt<4:time.sleep(2*attempt)
    raise RuntimeError(failure)


def process(config, spec):
    key=Path(spec["family"])/spec["instance"]
    inputs=config.run_dir/"inputs"/key
    dest=config.run_dir/"skills"/key
    dest.mkdir(parents=True,exist_ok=True)
    schema=load(inputs/"schema.json")
    state=SkillState(schema["schema"],schema["max_depth"])
    rules,notes={}, ""
    status=dest/"status.json"
    for index in range(1,spec["rounds"]+1):
        case=dest/f"{index:02}";case.mkdir(exist_ok=True)
        save(status,{"status":"running","round":index,"completed":index-1})
        batch=load(inputs/f"{index:02}.json")
        previous=group_evidence(state)
        for source,clause in batch["constraints"].items():
            state.observe(source,*(Atom(Point(k,tuple(b=="1" for b in bits)),frozenset(values)) for k,bits,values in clause))
        if state.witness() is None:
            raise ValueError(f"Inconsistent evidence at {key} round {index}")
        feedback=check_proposals(state,rules)
        data={"instance":key.as_posix(),"round":index,"contract":schema["contract"],
              "schema":schema_view(state.schema),"previous_constraints":previous,
              "previous_proposals":rules,"previous_notes":notes,"new_trajectory":batch["trajectory"],
              "new_constraints":batch["constraints"],"counterexample_count":len(feedback),
              "counterexamples_to_previous_proposals":feedback[:24]}
        response=turn(config,case,data,spec["rounds"],state.max_depth)
        for k,v in response["rules"].items():
            if v is None:rules.pop(k,None)
            else:rules[k]=v
        notes=response["notes"]
        issues=check_proposals(state,rules)
        save(case/"checkpoint.json",{"state":state.checkpoint(),"proposals":rules,"notes":notes,"issues":issues})
        if index==spec["rounds"]:
            text=response["skill"]
            label=rules.get("label")
            if label is not None and "label" in state.schema:
                try: decode_tree(label,*state.schema["label"],state.max_depth)
                except (ValueError,TypeError): pass
                else: text=render_skill(text,state,rules)
            tmp=dest/"SKILL.tmp";tmp.write_text(text.strip()+"\n",encoding="utf-8");tmp.replace(dest/"SKILL.md")
        save(status,{"status":"complete" if index==spec["rounds"] else "running","completed":index,
                     "round":index,"constraints":len(state.evidence),"proposal_issues":len(issues)})
        print(f"{key} {index:02}/{spec['rounds']}: {len(state.evidence)} constraints; {len(issues)} proposal issues",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen3-8B")
    parser.add_argument("--concurrency", type=int, default=16)
    config = parser.parse_args()
    config.endpoint = config.endpoint.rstrip("/")
    if config.concurrency < 1:
        parser.error("--concurrency must be positive")
    plan=load(config.run_dir/"instances.json")
    targets = set()
    for spec in plan:
        key = (spec["family"], spec["instance"])
        if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", part) for part in key):
            parser.error("Family and instance names must be simple directory names")
        if key in targets or type(spec["rounds"]) is not int or spec["rounds"] < 1:
            parser.error("Each instance needs a unique target and positive round count")
        targets.add(key)
    with urlopen(config.endpoint+"/models",timeout=15) as conn: models=json.load(conn)["data"]
    if not any(m["id"]==config.model for m in models):
        parser.error(f"Model {config.model!r} is missing from the endpoint's model list")
    receipt={"model":config.model,"instances":len(plan),
             "rounds":sum(t["rounds"] for t in plan),"concurrency":config.concurrency,"enable_thinking":False,
             "started_utc":datetime.now(timezone.utc).isoformat(),"phase":"induction","status":"running"}
    save(config.run_dir/"run.json",receipt)
    errors={}
    with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
        jobs={pool.submit(process,config,s):s for s in plan}
        for job in as_completed(jobs):
            s=jobs[job];k=f"{s['family']}/{s['instance']}"
            try:job.result()
            except Exception as e:
                errors[k]=repr(e)
                status=config.run_dir/"skills"/k/"status.json";old=load(status) if status.exists() else {}
                save(status,{**old,"status":"failed","error":repr(e)})
                print(f"{k} failed: {e!r}",flush=True)
    save(config.run_dir/"run.json",{**receipt,"status":"failed" if errors else "complete","errors":errors})
    return bool(errors)


if __name__=="__main__":
    sys.exit(main())
