"""Score agent output against the labelled sample tickets.

Exact match for status / request_type / product_area, and token-level F1
between our response and the reference response as a rough grounding signal.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from schema import TriageResult

_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class RowScore:
    row: int
    status_ok: bool
    type_ok: bool
    area_ok: bool
    response_f1: float
    expected: dict[str, str]
    got: dict[str, str]


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _WORD.findall(prediction.lower()), _WORD.findall(reference.lower())
    if not pred or not ref:
        return float(pred == ref)
    common = sum(min(pred.count(t), ref.count(t)) for t in set(pred))
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def load_expected(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            "status": r.get("Status", "").strip().lower(),
            "request_type": r.get("Request Type", "").strip().lower(),
            "product_area": r.get("Product Area", "").strip().lower(),
            "response": r.get("Response", ""),
        }
        for r in rows
    ]


def score(results: list[TriageResult], expected: list[dict[str, str]]) -> list[RowScore]:
    scores = []
    for result, exp in zip(results, expected, strict=True):
        d = result.decision
        got = {"status": d.status.value, "request_type": d.request_type.value, "product_area": d.product_area}
        scores.append(
            RowScore(
                row=result.ticket.row,
                status_ok=got["status"] == exp["status"],
                type_ok=got["request_type"] == exp["request_type"],
                area_ok=got["product_area"] == exp["product_area"],
                response_f1=token_f1(d.response, exp["response"]),
                expected={k: exp[k] for k in got},
                got=got,
            )
        )
    return scores


def report(scores: list[RowScore]) -> str:
    n = len(scores) or 1
    lines = [
        f"status accuracy       {sum(s.status_ok for s in scores) / n:6.1%}",
        f"request_type accuracy {sum(s.type_ok for s in scores) / n:6.1%}",
        f"product_area accuracy {sum(s.area_ok for s in scores) / n:6.1%}",
        f"response token F1     {sum(s.response_f1 for s in scores) / n:6.3f}",
        "",
        "Mismatches:",
    ]
    for s in scores:
        if not (s.status_ok and s.type_ok and s.area_ok):
            lines.append(f"  row {s.row}: expected {s.expected} got {s.got}")
    return "\n".join(lines)
