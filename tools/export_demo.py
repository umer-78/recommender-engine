"""Copy the catalogue and the viewing log into the web demo, and record what Python makes of them.

    python tools/export_demo.py

Writes docs/data/films.json (the titles, and who watched what in order, from data/) and
tests/web/expected.json, which the browser's pages, scores and factors are compared with.
Takes about a minute, because BPR is trained in plain Python.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from recs import default_models, evaluate, load, temporal_split

ROOT = Path(__file__).resolve().parents[1]


def dump(path: Path, value: object, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, **kwargs) + "\n", encoding="utf-8")


def main() -> None:
    data = load(ROOT / "data")
    with (ROOT / "data" / "items.csv").open(newline="", encoding="utf-8") as handle:
        films = [[r["title"], r["genre"], int(r["year"])] for r in csv.DictReader(handle)]
    log = data.interactions
    dump(ROOT / "docs" / "data" / "films.json", {
        "films": films, "users": [i.user for i in log], "items": [i.item for i in log],
        "ratings": [round(i.rating * 10) for i in log],
    }, separators=(",", ":"))

    split = temporal_split(data, holdout=3)
    expected: dict[str, dict] = {}
    for model in default_models():
        score = evaluate(model, split, data, 10)
        entry = {"scores": {"precision": score.precision, "recall": score.recall, "map": score.map,
                            "ndcg": score.ndcg, "hit": score.hit_rate, "coverage": score.coverage},
                 "pages": {str(u): model.recommend(u, 10) for u in (1, 42, 137, 256, 500)}}
        if hasattr(model, "losses"):
            entry["losses"] = model.losses
        if hasattr(model, "_similar"):
            entry["near"] = {str(i): model._similar[i][:12] for i in (1, 77, 240)}
        expected[model.name] = entry
    rng = random.Random(13)
    expected["random numbers"] = {"gauss": [rng.gauss(0, 0.1) for _ in range(5)],
                                  "below": [rng.randrange(300) for _ in range(8)],
                                  "shuffle": _shuffled(rng)}
    dump(ROOT / "tests" / "web" / "expected.json", expected, indent=1)
    print("wrote docs/data/films.json and tests/web/expected.json")


def _shuffled(rng: random.Random) -> list[int]:
    order = list(range(12))
    rng.shuffle(order)
    return order


if __name__ == "__main__":
    main()
