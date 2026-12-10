"""Load the local support corpus: parse frontmatter, derive a product area per
article from its folder, and split article bodies into heading-sized chunks."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COMPANY_BY_DIR = {"hackerrank": "HackerRank", "claude": "Claude", "visa": "Visa"}
# Folder slugs whose support-team label differs from the folder name
# (taken from the labels used in sample_support_tickets.csv).
AREA_ALIASES = {
    "hackerrank_community": "community",
    "privacy_and_legal": "privacy",
    "consumer": "general_support",
    "support": "general_support",
    # The labelled sample files lost/stolen traveller's cheques under travel
    # support, matching where Visa's own site places them.
    "travelers_cheques": "travel_support",
}
MAX_CHUNK_CHARS = 1600
MIN_CHUNK_CHARS = 200
_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_UPDATED_LINE = re.compile(r"^_Last (updated|modified):.*_$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    doc_id: str
    company: str
    title: str
    product_area: str
    breadcrumbs: tuple[str, ...]
    source_url: str
    body: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    title: str
    heading: str
    text: str


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def parse_frontmatter(raw: str) -> tuple[dict[str, object], str]:
    """Parse the simple YAML subset used by the corpus (scalars and one list)."""
    if not raw.startswith("---"):
        return {}, raw
    end = raw.find("\n---", 3)
    if end == -1:
        return {}, raw
    meta: dict[str, object] = {}
    current_list: list[str] | None = None
    for line in raw[3:end].splitlines():
        if line.startswith("  - ") and current_list is not None:
            current_list.append(line[4:].strip().strip('"'))
        elif ":" in line and not line.startswith(" "):
            key, _, value = line.partition(":")
            value = value.strip()
            if value:
                meta[key.strip()] = value.strip('"')
                current_list = None
            else:
                current_list = []
                meta[key.strip()] = current_list
    return meta, raw[end + 4 :].lstrip("\n")


def derive_product_area(rel_parts: tuple[str, ...]) -> str:
    """Map a corpus path to the support team's product-area label.

    HackerRank: first folder (screen, interviews, community, ...).
    Claude: second folder inside the generic `claude/` app section
    (conversation_management, account_management, ...), else the first folder.
    Visa: the article file stem (travel_support, dispute_resolution, ...).
    """
    company_dir, folders, stem = rel_parts[0], rel_parts[1:-1], Path(rel_parts[-1]).stem
    if company_dir == "visa":
        candidate = folders[-1] if len(folders) >= 3 else stem
    elif company_dir == "claude" and folders[:1] == ("claude",) and len(folders) >= 2:
        candidate = folders[1]
    else:
        candidate = folders[0] if folders else stem
    slug = slugify(candidate)
    return AREA_ALIASES.get(slug, slug)


def _read_text(path: Path) -> str:
    """Read UTF-8 text, using the extended-length prefix on Windows so deep
    corpus paths do not hit the 260-character MAX_PATH limit."""
    target = os.fspath(path.resolve())
    if os.name == "nt" and not target.startswith("\\\\?\\"):
        target = "\\\\?\\" + target
    with open(target, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _markdown_files(data_dir: Path) -> list[tuple[Path, Path]]:
    """Return (absolute path, path relative to data_dir) for every .md file.

    Path.rglob silently skips entries past MAX_PATH on Windows, which dropped
    31 deep articles from a local checkout, so walk with the extended-length
    prefix there and strip it again for the relative path.
    """
    root = os.fspath(data_dir.resolve())
    walk_root = "\\\\?\\" + root if os.name == "nt" and not root.startswith("\\\\?\\") else root
    found: list[tuple[Path, Path]] = []
    for dirpath, _dirs, files in os.walk(walk_root):
        for name in files:
            if name.endswith(".md"):
                full = os.path.join(dirpath, name)
                rel = Path(os.path.relpath(full, walk_root))
                found.append((Path(full), rel))
    return sorted(found, key=lambda pair: pair[1].as_posix())


def load_documents(data_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path, rel in _markdown_files(data_dir):
        if path.name == "index.md" or rel.parts[0] not in COMPANY_BY_DIR:
            continue
        meta, body = parse_frontmatter(_read_text(path))
        body = _UPDATED_LINE.sub("", body).strip()
        crumbs = meta.get("breadcrumbs") or []
        docs.append(
            Document(
                doc_id=rel.with_suffix("").as_posix(),
                company=COMPANY_BY_DIR[rel.parts[0]],
                title=str(meta.get("title") or path.stem)[:160],
                product_area=derive_product_area(rel.parts),
                breadcrumbs=tuple(crumbs) if isinstance(crumbs, list) else (),
                source_url=str(meta.get("source_url", "")),
                body=body,
            )
        )
    return docs


def chunk_document(doc: Document) -> list[Chunk]:
    """Split on markdown headings, merging tiny sections and capping size so a
    chunk is about one answerable section."""
    sections: list[tuple[str, str]] = []
    positions = [(m.start(), m.group(2)) for m in _HEADING.finditer(doc.body)]
    if not positions or positions[0][0] > 0:
        positions.insert(0, (0, doc.title))
    for i, (start, heading) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(doc.body)
        text = doc.body[start:end].strip()
        if text:
            sections.append((heading, text))

    merged: list[tuple[str, str]] = []
    for heading, text in sections:
        if merged and len(merged[-1][1]) < MIN_CHUNK_CHARS:
            prev_heading, prev_text = merged.pop()
            merged.append((prev_heading, f"{prev_text}\n\n{text}"))
        else:
            merged.append((heading, text))

    chunks: list[Chunk] = []
    for heading, text in merged:
        for piece_start in range(0, len(text), MAX_CHUNK_CHARS):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(chunks)}",
                    doc_id=doc.doc_id,
                    company=doc.company,
                    title=doc.title,
                    heading=heading[:160],
                    text=text[piece_start : piece_start + MAX_CHUNK_CHARS],
                )
            )
    return chunks


class Corpus:
    """In-memory view of the corpus with lookup helpers used by the tools."""

    def __init__(self, documents: list[Document]):
        self.documents = {d.doc_id: d for d in documents}
        self.chunks = [c for d in documents for c in chunk_document(d)]
        areas: dict[str, set[str]] = defaultdict(set)
        for d in documents:
            areas[d.company].add(d.product_area)
        self.areas_by_company = {k: sorted(v) for k, v in areas.items()}

    @classmethod
    def from_dir(cls, data_dir: Path) -> Corpus:
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {data_dir}")
        return cls(load_documents(data_dir))

    def get(self, doc_id: str) -> Document | None:
        return self.documents.get(doc_id.strip().removesuffix(".md"))

    def all_areas(self) -> set[str]:
        return {a for areas in self.areas_by_company.values() for a in areas}
