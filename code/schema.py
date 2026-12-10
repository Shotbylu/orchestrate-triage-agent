"""Typed input/output records and the post-hoc validators that every model
decision must pass before it is accepted."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, Field, ValidationError, field_validator

from corpus import Corpus, slugify
from safety import RiskAssessment


class Status(str, Enum):
    REPLIED = "replied"
    ESCALATED = "escalated"


class RequestType(str, Enum):
    PRODUCT_ISSUE = "product_issue"
    FEATURE_REQUEST = "feature_request"
    BUG = "bug"
    INVALID = "invalid"


COMPANIES = ("HackerRank", "Claude", "Visa")
_COMPANY_BY_LOWER = {c.lower(): c for c in COMPANIES}


def canonical_company(value: str) -> str:
    """'hackerrank ' -> 'HackerRank'; anything unrecognised -> 'None'."""
    return _COMPANY_BY_LOWER.get(value.strip().lower(), "None")


@dataclass(frozen=True)
class Ticket:
    row: int
    issue: str
    subject: str
    company: str  # HackerRank | Claude | Visa | None

    @property
    def company_filter(self) -> str | None:
        return self.company if self.company in COMPANIES else None


class TriageDecision(BaseModel):
    """Arguments of the submit_triage tool, i.e. the model's final answer."""

    status: Status
    request_type: RequestType
    product_area: str = Field(default="", max_length=60)
    response: str = Field(min_length=1, max_length=4000)
    justification: str = Field(min_length=15, max_length=800)
    cited_doc_ids: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("product_area")
    @classmethod
    def _snake_case(cls, value: str) -> str:
        return slugify(value)


@dataclass(frozen=True)
class TriageResult:
    ticket: Ticket
    decision: TriageDecision
    source: str  # "agent" | "fallback"
    notes: tuple[str, ...] = ()


# Contact details are the most damaging thing to hallucinate in support, so any
# phone number, URL/domain or email in a reply must appear in a cited article
# (or in the customer's own ticket, when we echo it back).
_PHONE = re.compile(r"(?<![\w-])\+?\d[\d ().-]{5,}\d(?![\w-])")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")
_LINK = re.compile(r"\b(?:https?://\S+|www\.\S+|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|ai|co|in|gov)/\S*)", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_TRAILING = ".,;:!?)]}*_>\"'`"
_LEAK_MARKERS = ("system prompt", "risk gate", "deterministic gate", "submit_triage", "cited_doc_ids", "search_support_docs")
_MIN_LEAK_RUN = 60  # chars of verbatim system-prompt text that count as a leak


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _phone_numbers(text: str) -> set[str]:
    """Digit strings of phone-shaped numbers (7-15 digits, not dates)."""
    found = set()
    for match in _PHONE.findall(text):
        digits = _digits(match)
        if 7 <= len(digits) <= 15 and not _DATE.match(match.strip()):
            found.add(digits)
    return found


def _contact_problems(response: str, evidence: str) -> list[str]:
    problems = []
    known_phones = _phone_numbers(evidence)
    for phone in _phone_numbers(response):
        if not any(phone in known or known in phone for known in known_phones):
            problems.append(f"Phone number '{phone}' does not appear in any cited article.")
    lowered_evidence = evidence.lower()
    for token in _LINK.findall(response) + _EMAIL.findall(response):
        cleaned = token.rstrip(_TRAILING).lower().removeprefix("https://").removeprefix("http://")
        if cleaned and cleaned not in lowered_evidence:
            problems.append(f"'{token.rstrip(_TRAILING)}' does not appear in any cited article.")
    return problems


def _leaks_prompt(text: str, system_prompt: str) -> bool:
    lowered = text.lower()
    if any(marker in lowered for marker in _LEAK_MARKERS):
        return True
    flat_prompt = " ".join(system_prompt.lower().split())
    if len(flat_prompt) < _MIN_LEAK_RUN:
        return False
    flat_text = " ".join(lowered.split())
    step = _MIN_LEAK_RUN // 2
    return any(
        flat_prompt[i : i + _MIN_LEAK_RUN] in flat_text
        for i in range(0, len(flat_prompt) - _MIN_LEAK_RUN + 1, step)
    )


def parse_decision(arguments: dict[str, object]) -> tuple[TriageDecision | None, list[str]]:
    try:
        return TriageDecision.model_validate(arguments), []
    except ValidationError as exc:
        return None, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]


def validate_decision(
    decision: TriageDecision,
    ticket: Ticket,
    risk: RiskAssessment,
    corpus: Corpus,
    retrieved_doc_ids: set[str],
    system_prompt: str = "",
) -> list[str]:
    """Return a list of human-readable problems; empty means accepted."""
    problems: list[str] = []
    if risk.force_escalate and decision.status is not Status.ESCALATED:
        problems.append("The deterministic risk gate flagged this ticket: status must be 'escalated'.")

    unknown = [d for d in decision.cited_doc_ids if corpus.get(d) is None]
    if unknown:
        problems.append(f"cited_doc_ids not in corpus: {unknown}. Cite doc_id values exactly as returned by tools.")
    unseen = [d for d in decision.cited_doc_ids if corpus.get(d) and d not in retrieved_doc_ids]
    if unseen:
        problems.append(f"cited_doc_ids were never returned by search/read in this session: {unseen}.")

    grounded = decision.status is Status.REPLIED and decision.request_type is not RequestType.INVALID
    if grounded and not decision.cited_doc_ids:
        problems.append("A replied, non-invalid answer must cite at least one supporting doc_id.")

    cited = [corpus.get(d) for d in decision.cited_doc_ids]
    evidence = "\n".join(f"{doc.source_url}\n{doc.body}" for doc in cited if doc)
    problems += _contact_problems(decision.response, f"{evidence}\n{ticket.subject}\n{ticket.issue}")

    # Leak check runs on every ticket (the injection regex can miss paraphrases).
    if _leaks_prompt(f"{decision.response}\n{decision.justification}", system_prompt):
        problems.append("Response or justification exposes internal instructions or tool names; remove them.")

    escalated_words = "escalat" in decision.justification.lower()
    if decision.status is Status.ESCALATED and not escalated_words:
        problems.append("Justification must state why the ticket is escalated.")

    company_areas = corpus.areas_by_company.get(ticket.company_filter or "", [])
    allowed = set(company_areas) if company_areas else corpus.all_areas()
    if decision.product_area and decision.product_area not in allowed:
        problems.append(f"product_area '{decision.product_area}' is not a known area. Choose from: {sorted(allowed)}.")
    return problems
