"""Bounded rule synthesis from public observations. No benchmark imports or task dispatch."""
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class Point:
    slot: str
    facts: tuple[bool, ...]


@dataclass(frozen=True)
class Atom:
    point: Point
    allowed: frozenset


@dataclass(frozen=True)
class Branch:
    feature: int
    yes: object
    no: object


def predict(tree, facts):
    while isinstance(tree, Branch):
        tree = tree.yes if facts[tree.feature] else tree.no
    return tree


def synthesize(domain, atoms, depth):
    """Return a consistent decision tree, or None. Leaves are public output values."""
    masks = {}
    for atom in atoms:
        x = atom.point.facts
        masks[x] = masks.get(x, frozenset(domain)) & atom.allowed
        if not masks[x]:
            return None
    rows = tuple(sorted(masks))

    @lru_cache(maxsize=None)
    def visit(group, remaining):
        common = set(domain)
        for x in group:
            common.intersection_update(masks[x])
        for value in domain:
            if value in common:
                return value
        if remaining:
            for k in range(len(group[0])):
                yes = tuple(x for x in group if x[k])
                no = tuple(x for x in group if not x[k])
                if not yes or not no:
                    continue
                left = visit(yes, remaining - 1)
                if left is not None:
                    right = visit(no, remaining - 1)
                    if right is not None:
                        return Branch(k, left, right)
        return None

    return visit(rows, depth)


@dataclass
class SkillState:
    # Each slot has an ordered public feature vocabulary and a finite outcome alphabet.
    schema: dict
    max_depth: int
    evidence: dict = field(default_factory=dict)

    def observe(self, source, *alternatives):
        """One sourced constraint. At least one alternative must hold."""
        for atom in alternatives:
            features, domain = self.schema[atom.point.slot]
            if len(atom.point.facts) != len(features) or not atom.allowed <= set(domain):
                raise ValueError(f"Observation outside the public schema at {source}")
        clause = tuple(alternatives)
        if source in self.evidence and self.evidence[source] != clause:
            raise ValueError(f"Different evidence under an existing source ID: {source}")
        self.evidence[source] = clause

    def witness(self, extra=()):
        """Find one joint rule assignment satisfying every clause and optional query atoms."""
        units = list(extra)
        disjunctions = []
        for clause in self.evidence.values():
            if len(clause) == 1:
                units.append(clause[0])
            else:
                disjunctions.append(clause)

        def search(required):
            model = {}
            for slot, (_, domain) in self.schema.items():
                atoms = [a for a in required if a.point.slot == slot]
                tree = synthesize(domain, atoms, self.max_depth)
                if tree is None:
                    return None
                model[slot] = tree
            for clause in disjunctions:
                if any(predict(model[a.point.slot], a.point.facts) in a.allowed for a in clause):
                    continue
                for alternative in clause:
                    result = search(required + [alternative])
                    if result is not None:
                        return result
                return None
            return model

        return search(units)

    def alternatives(self, point):
        """Return a witness per possible answer. Empty means inconsistent evidence or grammar."""
        results = {}
        for value in self.schema[point.slot][1]:
            model = self.witness([Atom(point, frozenset([value]))])
            if model is not None:
                results[value] = model
        return results

    def read(self, point):
        """Keep all compatible answers and rank each by its shallowest joint explanation."""
        depths = {}
        for depth in range(self.max_depth + 1):
            trial = SkillState(self.schema, depth, self.evidence)
            for value in trial.alternatives(point):
                depths.setdefault(value, depth)
        best = min(depths.values(), default=None)
        preferred = [v for v, d in depths.items() if d == best]
        if not depths:
            status = "inconsistent"
        elif len(depths) == 1:
            status = "determined_within_class"
        elif len(preferred) == 1:
            status = "tentative"
        else:
            status = "unresolved"
        return {"status": status, "depth_by_answer": depths, "preferred": preferred}

    def guidance(self, point):
        result = self.read(point)
        status = result["status"]
        if status == "inconsistent":
            return f"The evidence and rule class are inconsistent for this query about {point.slot}."
        answers = ", ".join(str(v) for v in result["depth_by_answer"])
        if status == "determined_within_class":
            return f"For this context, every compatible rule predicts {point.slot} = {answers}."
        if status == "tentative":
            first = result["preferred"][0]
            return (f"For this context, the shallowest compatible rules predict {point.slot} = {first}. "
                    f"The histories still allow these answers: {answers}.")
        best = ", ".join(str(v) for v in result["preferred"])
        return (f"For this context, equally shallow explanations for {point.slot} allow {best}. "
                f"Across the full class the histories allow {answers}.")

    def checkpoint(self):
        return {"schema": self.schema, "max_depth": self.max_depth,
                "evidence": {s: [{"slot": a.point.slot, "facts": list(a.point.facts),
                                  "allowed": sorted(a.allowed)} for a in clause]
                             for s, clause in self.evidence.items()}}

    @classmethod
    def restore(cls, checkpoint):
        state = cls(checkpoint["schema"], checkpoint["max_depth"])
        for source, clause in checkpoint["evidence"].items():
            atoms = [Atom(Point(a["slot"], tuple(a["facts"])), frozenset(a["allowed"])) for a in clause]
            state.observe(source, *atoms)
        return state

    def explain(self, point, excluded):
        """Find a subset-minimal historical explanation of one impossible answer."""
        query = [Atom(point, frozenset([excluded]))]
        if self.witness(query) is not None:
            raise ValueError("The proposed answer is still possible")
        trial = SkillState(self.schema, self.max_depth, self.evidence.copy())
        for source in self.evidence:
            clause = trial.evidence.pop(source)
            if trial.witness(query) is not None:
                trial.evidence[source] = clause
        return sorted(trial.evidence)
