"""The triage agent: a bounded tool-calling loop around the support corpus.

Flow per ticket:
  1. Deterministic risk gate (safety.assess) - may force escalation.
  2. Model loop: search_support_docs / read_article as often as it needs,
     then submit_triage. Capped at `max_steps` model calls.
  3. Every submission is validated (schema, gate, citations, contact facts,
     product area, prompt leakage). Rejections are returned to the model as the
     tool result so it can fix them; once MAX_REJECTIONS is reached the ticket
     falls back to escalation. The last two steps force submit_triage.
  4. Any unrecoverable error also falls back to a safe escalation, so one bad
     ticket never breaks the run.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from corpus import Corpus
from llm import ChatModel, ToolCall
from prompts import SYSTEM_PROMPT, build_user_message
from retrieval import BM25Index
from safety import RiskAssessment, assess
from schema import RequestType, Status, Ticket, TriageDecision, TriageResult, parse_decision, validate_decision
from tools import TOOL_SPECS, ToolBox

log = logging.getLogger(__name__)
MAX_REJECTIONS = 3  # invalid submissions or malformed tool arguments before falling back
FORCE_SUBMIT = {"type": "function", "function": {"name": "submit_triage"}}


@dataclass
class Trace:
    """Audit record for one ticket, written to runs/<id>/trace.jsonl."""

    row: int
    risk_flags: list[str] = field(default_factory=list)
    prompt_injection: bool = False
    steps: list[dict[str, object]] = field(default_factory=list)
    rejections: list[list[str]] = field(default_factory=list)
    models: list[str] = field(default_factory=list)  # model that produced each turn
    outcome: str = ""


class TriageAgent:
    def __init__(self, model: ChatModel, corpus: Corpus, index: BM25Index, max_steps: int = 8):
        self.model = model
        self.corpus = corpus
        self.index = index
        self.max_steps = max_steps

    def triage(self, ticket: Ticket) -> tuple[TriageResult, Trace]:
        risk = assess(ticket.issue, ticket.subject)
        trace = Trace(row=ticket.row, risk_flags=list(risk.flags), prompt_injection=risk.prompt_injection)
        try:
            result = self._run_loop(ticket, risk, trace)
        except Exception as exc:  # noqa: BLE001 - any failure must degrade to a safe escalation
            log.exception("row %s: agent failed", ticket.row)
            trace.outcome = f"error: {type(exc).__name__}"
            result = self._fallback(ticket, risk, f"agent error ({type(exc).__name__})")
        return result, trace

    def _run_loop(self, ticket: Ticket, risk: RiskAssessment, trace: Trace) -> TriageResult:
        tools = ToolBox(self.corpus, self.index)
        messages: list[dict[str, object]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(ticket, risk, self.corpus)},
        ]
        for step in range(self.max_steps):
            # Force a submission on the last two steps so a rejected final
            # answer still gets one chance to be corrected.
            must_submit = step >= self.max_steps - 2
            turn = self.model.complete(messages, TOOL_SPECS, FORCE_SUBMIT if must_submit else "auto")
            messages.append(turn.as_message())
            if turn.model:
                trace.models.append(turn.model)
            if not turn.tool_calls:
                trace.steps.append({"step": step, "text_only": turn.content[:300]})
                messages.append({"role": "user", "content": "Use the tools; finish by calling submit_triage."})
                continue
            for call in turn.tool_calls:
                result = self._handle_call(call, ticket, risk, tools, trace, step)
                if isinstance(result, TriageResult):
                    return result
                messages.append({"role": "tool", "tool_call_id": call.call_id, "content": result})
                if len(trace.rejections) >= MAX_REJECTIONS:
                    trace.outcome = "fallback: repeated validation failures"
                    return self._fallback(ticket, risk, "decision failed validation repeatedly")
        trace.outcome = "fallback: step limit"
        return self._fallback(ticket, risk, f"no valid decision within {self.max_steps} steps")

    def _handle_call(
        self, call: ToolCall, ticket: Ticket, risk: RiskAssessment, tools: ToolBox, trace: Trace, step: int
    ) -> str | TriageResult:
        trace.steps.append({"step": step, "tool": call.name, "args": call.arguments})
        if call.parse_error:
            trace.rejections.append([call.parse_error])
            return f"Error: {call.parse_error}. Call the tool again with valid JSON arguments."
        if call.name != "submit_triage":
            return tools.dispatch(call.name, call.arguments)

        decision, problems = parse_decision(call.arguments)
        if decision is not None:
            problems = validate_decision(decision, ticket, risk, self.corpus, tools.seen_doc_ids, SYSTEM_PROMPT)
        if problems:
            trace.rejections.append(problems)
            return "REJECTED. Fix these problems and call submit_triage again:\n- " + "\n- ".join(problems)
        if ticket.company == "None" and not decision.cited_doc_ids and decision.product_area:
            # No company and no supporting article: any area would be a guess.
            decision = decision.model_copy(update={"product_area": ""})
        trace.outcome = f"accepted: {decision.status.value}"
        return TriageResult(ticket=ticket, decision=decision, source="agent")

    def _fallback(self, ticket: Ticket, risk: RiskAssessment, reason: str) -> TriageResult:
        """Deterministic safe answer used when the model cannot produce a valid decision."""
        hits = self.index.search(f"{ticket.subject} {ticket.issue}", ticket.company_filter, top_k=1)
        area = hits[0].product_area if hits else ""
        flags = ", ".join(risk.flags) or "none"
        decision = TriageDecision(
            status=Status.ESCALATED,
            request_type=RequestType.BUG if "platform_outage" in risk.flags else RequestType.PRODUCT_ISSUE,
            product_area=area,
            response=(
                "Thanks for reaching out. I've passed your request to a human support specialist, "
                "who will follow up with you directly."
            ),
            justification=f"Escalated automatically: {reason}; risk flags: {flags}.",
            cited_doc_ids=[],
        )
        return TriageResult(ticket=ticket, decision=decision, source="fallback", notes=(reason,))


def trace_to_json(trace: Trace, result: TriageResult) -> str:
    return json.dumps(
        {
            "row": trace.row,
            "risk_flags": trace.risk_flags,
            "prompt_injection": trace.prompt_injection,
            "steps": trace.steps,
            "rejections": trace.rejections,
            "models": trace.models,
            "outcome": trace.outcome,
            "source": result.source,
            "decision": result.decision.model_dump(mode="json"),
        },
        ensure_ascii=False,
    )
