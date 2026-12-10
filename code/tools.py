"""Tools exposed to the model (OpenAI function-calling format) and their
handlers. Handlers return compact text and record which articles the model has
actually seen, so the validator can reject citations it never retrieved."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from corpus import Corpus
from retrieval import BM25Index
from schema import COMPANIES, RequestType, Status

MAX_ARTICLE_CHARS = 7000
SNIPPET_CHARS = 700

TOOL_SPECS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "search_support_docs",
            "description": (
                "Keyword (BM25) search over the official support articles. Use short English keyword "
                "queries (e.g. 'pause subscription', 'dispute charge merchant'), not whole sentences. "
                "Returns doc_id, title, product_area and a snippet for each hit. Search again with "
                "different wording if the hits do not match the question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "3-8 keywords."},
                    "company": {
                        "type": "string",
                        "enum": [*COMPANIES, "any"],
                        "description": "Restrict to one product's articles; 'any' searches all.",
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
                },
                "required": ["query", "company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_article",
            "description": "Read the full text of one article by its exact doc_id from search results.",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_triage",
            "description": (
                "Submit the final triage decision. Call exactly once, after researching. The decision "
                "is validated; if it is rejected you will get the reasons and must resubmit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": [s.value for s in Status]},
                    "request_type": {"type": "string", "enum": [r.value for r in RequestType]},
                    "product_area": {"type": "string", "description": "From the allowed list."},
                    "response": {"type": "string", "description": "Customer-facing message."},
                    "justification": {"type": "string", "description": "1-2 sentence reason for the decision."},
                    "cited_doc_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "doc_ids of the articles the response relies on.",
                    },
                },
                "required": ["status", "request_type", "product_area", "response", "justification", "cited_doc_ids"],
            },
        },
    },
]


@dataclass
class ToolBox:
    corpus: Corpus
    index: BM25Index
    seen_doc_ids: set[str] = field(default_factory=set)

    def search_support_docs(self, query: str, company: str = "any", top_k: int = 5) -> str:
        company_filter = company if company in COMPANIES else None
        hits = self.index.search(query, company_filter, top_k=max(1, min(int(top_k), 8)))
        if not hits:
            return "No matching articles. Try different keywords or company='any'."
        results = []
        for hit in hits:
            self.seen_doc_ids.add(hit.chunk.doc_id)
            results.append(
                {
                    "doc_id": hit.chunk.doc_id,
                    "title": hit.chunk.title,
                    "product_area": hit.product_area,
                    "section": hit.chunk.heading,
                    "score": hit.score,
                    "snippet": hit.chunk.text[:SNIPPET_CHARS],
                }
            )
        return json.dumps(results, ensure_ascii=False)

    def read_article(self, doc_id: str) -> str:
        doc = self.corpus.get(doc_id)
        if doc is None:
            return f"Unknown doc_id '{doc_id}'. Use a doc_id exactly as returned by search_support_docs."
        self.seen_doc_ids.add(doc.doc_id)
        body = doc.body if len(doc.body) <= MAX_ARTICLE_CHARS else doc.body[:MAX_ARTICLE_CHARS] + "\n[truncated]"
        header = f"doc_id: {doc.doc_id}\ntitle: {doc.title}\nproduct_area: {doc.product_area}\nsource: {doc.source_url}\n\n"
        return header + body

    def dispatch(self, name: str, arguments: dict[str, object]) -> str:
        """Run a research tool. Bad arguments come back as text so the model can recover."""
        try:
            if name == "search_support_docs":
                return self.search_support_docs(
                    str(arguments.get("query", "")),
                    str(arguments.get("company", "any")),
                    int(arguments.get("top_k", 5) or 5),
                )
            if name == "read_article":
                return self.read_article(str(arguments.get("doc_id", "")))
        except (TypeError, ValueError) as exc:
            return f"Tool error: invalid arguments ({exc})."
        return f"Unknown tool '{name}'."
