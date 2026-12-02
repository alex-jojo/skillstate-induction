"""Stage the first instance of each environment from public single-episode records."""
import argparse
import json
import re
from itertools import combinations
from pathlib import Path

from .check_histories import BIT, DEPTH, atom
from .induce_stream import INSTANCES, SkillState, evidence_view, load, save


def boolean(instance, row, contract):
    context = row["input"]
    if instance == "CO01":
        parts = context["path"].split("/")
        fields = ("payments_module", "tests", "generated", "v2", "models", "python")
        facts = (parts[0:3] in (["sdk","src","payments"], ["sdk","tests","payments"]),
                 parts[:2] == ["sdk","tests"], "generated" in parts[:-1], "v2" in parts[:-1],
                 "models" in parts[:-1], parts[-1].endswith(".py"))
    elif instance == "OD01":
        order = context["order"]
        fields = ("first_order", "member", "app", "subtotal_at_least_200", "store_brand", "weekend")
        facts = (order["prior_completed_orders"] == 0, order["membership_status"] == "Member",
                 order["order_channel"] == "App", order["merchandise_subtotal_cny_before_discounts_excluding_shipping"] >= 200,
                 order["product_brands"] == "Includes a store-brand item", order["order_day"] in ("Saturday","Sunday"))
    else:
        trip = context["trip"].lower()
        arrival, meeting = re.findall(r"\b\d{2}:\d{2}\b", trip)
        nights = re.search(r"\b(one|two|three|four|five|\d+) (?:consecutive )?nights?\b", trip)[1]
        fields = ("meeting_before_0900", "arrives_by_train", "three_or_more_nights", "late_hotel_arrival", "first_visit", "multiple_travelers")
        facts = (meeting < "09:00", "train" in trip, nights not in ("one","two","1","2"),
                 arrival >= "22:00" or "arrival is expected at " + arrival + " on the day after" in trip,
                 "first visit" in trip or "first time" in trip,
                 not ("alone" in trip or "only the lead guest" in trip))
    domain = json.loads(re.search(r"Allowed labels: (\[[^\n]+\])", contract)[1])
    state = SkillState({"label": (fields, domain)}, DEPTH)
    allowed = [v for v in domain if (v == row["submitted"]) == row["feedback"]["correct"]]
    state.observe(row["id"] + "/1", atom("label", facts, *allowed))
    return state


def multi(instance, row):
    if instance == "MR01":
        profile = row["booking"]
    elif instance == "OL01":
        profile = row["work_order"]["flags"]
    else:
        p = row["initial"]["application"]["profile"]
        profile = {"overseas": p["settlement_region"] == "overseas", "direct": p["settlement_channel"] == "direct",
                   "anonymous_data": p["data_access"] == "anonymous", "personal_data": p["data_access"] == "personal",
                   "onsite": p["onsite_service"], "premium": p["supplier_tier"] == "premium"}
    fields = tuple(sorted(profile))
    facts = tuple(profile[k] for k in fields)
    items = tuple("ABCDEF" if instance == "PR01" else "abcdefxy")
    state = SkillState({item:(fields,BIT) for item in items}, DEPTH)
    seen = set()
    for j, step in enumerate(row["steps"],1):
        source = f"{row['id']}/{j}"
        action, obs = step["action"], step["observation"]
        args, tool = action["arguments"], action["tool"]
        exact = None
        if instance == "MR01" and obs["ok"]:
            if tool == "set_device" and obs["reward"] == 1:
                state.observe(source, atom(args["device"], facts, args["on"]))
            if tool == "ready":
                if row["task_success"]:
                    exact = obs["on"]
                else:
                    state.observe(source, *(atom(k,facts,k not in obs["on"]) for k in items))
        if instance == "OL01" and obs["ok"]:
            if tool == "write_section":
                item = args["section"]
                correct_fields = all(row["work_order"]["reference"].get(k) == v for k,v in args["fields"].items())
                if item not in seen and correct_fields:
                    state.observe(source,atom(item,facts,obs["reward"] == 1))
                seen.add(item)
            if tool == "submit" and row["task_success"]:
                exact = [s["section"] for s in row["final_draft"]]
        if instance == "PR01":
            receipt = obs["observation"]
            if tool == "inspect" and receipt.get("ok") and args["application_id"] == row["initial"]["application"]["application_id"]:
                k = args["check_id"]
                if k not in seen:
                    state.observe(source,atom(k,facts,obs["reward"] == 1))
                seen.add(k)
            if tool == "submit_report" and row["outcome"]["task_success"]:
                exact = [i["check_id"] for i in args["report"]["checks"]]
        if exact is not None:
            for k in items:
                state.observe(f"{source}/{k}",atom(k,facts,k in exact))
    return state


def dependency(row, interface):
    outputs = {k:v["produces"] for k,v in interface["tools"].items() if "produces" in v}
    fields = tuple(sorted(set(outputs.values())))
    state = SkillState({op:(fields,BIT) for op in outputs}, DEPTH)
    initial = row["initial"]["starting_stock"]
    stock = set(initial) if isinstance(initial,list) else set(re.findall(r"\b\w+\b", initial)) & set(fields)
    for j, step in enumerate(row["steps"],1):
        op, obs = step["action"]["name"], step["observation"]
        status = obs["operation"]["status"]
        if op in outputs and outputs[op] not in stock and status in ("processing_completed","candidate_void"):
            state.observe(f"{row['id']}/{j}",atom(op,[f in stock for f in fields],status=="processing_completed"))
        stock = set(obs.get("observation",{}).get("available_outputs",stock))
    return state


def dynamics(instance, row, contract):
    if instance == "Q01":
        colors = json.loads(re.search(r"inspection_colors: (\{[^\n]+\})",contract)[1])
        fields = [f"inspected_color_at_{i}" for i in range(1,7)]
        schema = {f"{k}/position_{i}_from":(fields, list(range(1,7))) for k in colors for i in range(1,7)}
    elif instance == "R01":
        pairs = json.loads(re.search(r"inspection_pairs: (\{[^\n]+\})",contract)[1])
        edges = ["".join(pair) for pair in combinations("ABCDE",2)]
        schema = {f"{k}/{edge}_present_after":(("direct","indirect","this_edge_present_before"),BIT) for k in pairs for edge in edges}
    else:
        board = json.loads(next(l for l in contract.splitlines() if l.startswith('{"instance_id"')))
        glyphs = {t["button"]:t["glyph"] for t in board["tiles"]}
        schema = {f"{glyph}/flip({dr},{dc})":(("clicked_bit","target_bit"),BIT)
                  for glyph in sorted(set(glyphs.values())) for dr in range(-2,3) for dc in range(-2,3)}
    state = SkillState(schema,DEPTH)
    for j, step in enumerate(row["steps"],1):
        before, after = step["before"], step["after"]
        source = f"{row['id']}/{j}"
        if instance == "Q01":
            key = step["key"]
            bits = [card[0]==colors[key] for card in before]
            for i,card in enumerate(after,1):
                state.observe(f"{source}/{i}",atom(f"{key}/position_{i}_from",bits,before.index(card)+1))
        elif instance == "R01":
            key = step["key"]
            a,b = pairs[key]
            connected = {a}
            for _ in range(4):
                for u,v in before:
                    if u in connected or v in connected:
                        connected.update((u,v))
            direct = "".join(sorted((a,b))) in before
            for edge in edges:
                state.observe(f"{source}/{edge}",atom(f"{key}/{edge}_present_after",(direct,not direct and b in connected,edge in before),edge in after))
        else:
            button = step["action"]["button"]; i = "ABCDEFGHI".index(button)
            start, end = before["colors"], after["colors"]
            for k in range(9):
                slot = f"{glyphs[button]}/flip({k//3-i//3},{k%3-i%3})"
                state.observe(f"{source}/{k+1}",atom(slot,(start[i]=="1",start[k]=="1"),start[k]!=end[k]))
    return state


def stage(inputs, original, out):
    manifest = []
    for folder in sorted(inputs.glob("*/*")):
        if not folder.is_dir():
            continue
        family,instance = folder.parent.name,folder.name
        dest = out/"inputs"/family/instance
        dest.mkdir(parents=True,exist_ok=True)
        cases = sorted(p for p in folder.glob("*.json") if p.name!="all20.json")
        assert len(cases)==20
        state = None
        for number,path in enumerate(cases,1):
            system,user = [x["content"] for x in load(path)]
            if instance in INSTANCES:
                _,_,prefix,decode,contract=INSTANCES[instance]
                row=load(original/instance/f"{prefix}{number:02}.json"); evidence=decode([row])
            else:
                wrapper=json.loads(user)
                row=wrapper.get("trajectories",[wrapper])[0]
                contract=system.split("Extract a provisional skill")[0].strip() if family in ("boolean","state_prediction") else system.split("### Public task context")[-1].split("### Skill output")[0].strip()
                if family=="boolean": evidence=boolean(instance,row,contract)
                elif family=="multi_select": evidence=multi(instance,row)
                elif family=="dependency": evidence=dependency(row,wrapper.get("shared") or wrapper["interface"])
                else: evidence=dynamics(instance,row,contract)
            if state is None:
                state=SkillState(evidence.schema,DEPTH)
                save(dest/"schema.json",{"schema":state.schema,"contract":contract,"max_depth":DEPTH})
            assert state.schema==evidence.schema
            for source,clause in evidence.evidence.items():
                assert source.startswith(row["id"]+"/")
                state.observe(source,*clause)
            assert state.witness() is not None,(family,instance,number)
            save(dest/f"{number:02}.json",{"trajectory":row,"constraints":evidence_view(evidence)})
        manifest.append({"family":family,"instance":instance,"rounds":20,"constraints":len(state.evidence),
                         "source":"previous sequential public archive" if instance in INSTANCES else "867b34d single-trajectory public input"})
    assert len(manifest)==16 and all(x["constraints"] for x in manifest)
    save(out/"instances.json",manifest)
    print([(m["family"],m["instance"],m["constraints"]) for m in manifest])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("inputs","original","out"): p.add_argument(opt,type=Path)
    a=p.parse_args(); stage(a.inputs,a.original,a.out)
