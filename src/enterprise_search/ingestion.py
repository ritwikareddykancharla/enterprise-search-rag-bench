"""Multi-source ingestion and 3 chunking strategies for EnterpriseRAG-Bench.

Compares:
  1. `fixed-512`: Naive 512-character sliding window (64-char overlap), raw body only.
     Strips source-type headers and cuts mid-sentence / mid-thread.
  2. `recursive-1024`: Recursive paragraph/sentence splitter (~1024 chars, 128-char overlap)
     with basic document title prefix.
  3. `source-aware-metadata`: Source-native structural splitter that preserves Slack
     channels/participants, Email headers (From/To/Subject/Date), Jira ticket keys/status,
     Confluence heading hierarchy, and Google Drive document/section context on every chunk.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from enterprise_search.models import ChunkingStrategy, DocumentChunk, EnterpriseDocument


def load_corpus(path: str | Path) -> list[EnterpriseDocument]:
    """Load normalized EnterpriseRAG-Bench documents from JSONL."""
    docs: list[EnterpriseDocument] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            docs.append(EnterpriseDocument.model_validate_json(line))
    return docs


def load_questions(path: str | Path) -> list[dict]:
    """Load labeled EnterpriseRAG-Bench questions from JSONL."""
    out: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _fixed_window_split(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(clean), step):
        piece = clean[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(clean):
            break
    return chunks


def _recursive_split(text: str, max_chars: int = 1024, overlap: int = 128) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]

    def split_units(block: str, sep_idx: int) -> list[str]:
        if len(block) <= max_chars or sep_idx >= len(separators):
            return _fixed_window_split(block, chunk_size=max_chars, overlap=overlap)
        sep = separators[sep_idx]
        parts = block.split(sep)
        if len(parts) == 1:
            return split_units(block, sep_idx + 1)

        merged: list[str] = []
        buf = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            candidate = f"{buf}{sep}{part}" if buf else part
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    merged.append(buf)
                if len(part) > max_chars:
                    merged.extend(split_units(part, sep_idx + 1))
                    buf = ""
                else:
                    # carry overlap tail from previous chunk if small enough
                    tail = buf[-overlap:].strip() if buf and overlap > 0 else ""
                    buf = f"{tail}{sep}{part}" if tail and len(tail) + len(part) + len(sep) <= max_chars else part
        if buf:
            merged.append(buf)
        return merged

    return split_units(text, 0)


def _format_source_header(doc: EnterpriseDocument, section_hint: str = "") -> str:
    m = doc.metadata
    src = doc.source
    if src == "slack":
        ch = m.get("channel") or f"#{doc.title.lstrip('#')}"
        parts = ["SOURCE: SLACK", f"CHANNEL: {ch}"]
        if m.get("participants"):
            parts.append(f"PARTICIPANTS: {m['participants']}")
        if section_hint:
            parts.append(f"THREAD: {section_hint}")
        return "[" + " | ".join(parts) + "]"

    if src == "email":
        parts = ["SOURCE: EMAIL", f"SUBJECT: {m.get('subject') or doc.title}"]
        if m.get("from"):
            parts.append(f"FROM: {m['from']}")
        if m.get("to"):
            parts.append(f"TO: {m['to']}")
        if m.get("date"):
            parts.append(f"DATE: {m['date']}")
        if section_hint:
            parts.append(f"MSG: {section_hint}")
        return "[" + " | ".join(parts) + "]"

    if src == "jira":
        parts = [
            "SOURCE: JIRA",
            f"TICKET: {m.get('ticket_key', 'RED-000')}",
            f"TITLE: {doc.title}",
        ]
        if m.get("status"):
            parts.append(f"STATUS: {m['status']}")
        if m.get("priority") or m.get("severity"):
            parts.append(f"PRIORITY: {m.get('priority') or m.get('severity')}")
        if section_hint:
            parts.append(f"SECTION: {section_hint}")
        return "[" + " | ".join(parts) + "]"

    if src == "confluence":
        parts = [
            "SOURCE: CONFLUENCE",
            f"PAGE: {doc.title}",
        ]
        if section_hint:
            parts.append(f"SECTION: {section_hint}")
        elif m.get("sections"):
            parts.append(f"OUTLINE: {m['sections']}")
        return "[" + " | ".join(parts) + "]"

    # drive
    parts = ["SOURCE: GOOGLE DRIVE", f"DOCUMENT: {doc.title}"]
    if m.get("owner"):
        parts.append(f"OWNER: {m['owner']}")
    if section_hint:
        parts.append(f"SECTION: {section_hint}")
    return "[" + " | ".join(parts) + "]"


def _split_source_aware_segments(doc: EnterpriseDocument, max_chars: int = 1050) -> list[tuple[str, str]]:
    """Return list of (section_hint, body_segment) tailored to each enterprise source."""
    content = doc.content.strip()
    if not content:
        return []

    if doc.source == "email":
        messages = [m.strip() for m in re.split(r"\n\s*---\s*\n", content) if m.strip()]
        out: list[tuple[str, str]] = []
        for idx, msg in enumerate(messages, start=1):
            subj_m = re.search(r"(?m)^Subject:\s*(.+)$", msg)
            hint = f"#{idx} {subj_m.group(1).strip()[:60]}" if subj_m else f"Message #{idx}"
            for sub in _recursive_split(msg, max_chars=max_chars, overlap=140):
                out.append((hint, sub))
        return out

    if doc.source == "slack":
        # Group consecutive Slack speaker turns without breaking inside a message
        turns = re.split(r"(?m)(?=^[a-zA-Z][a-zA-Z0-9._-]{1,24}:\s)", content)
        turns = [t.strip() for t in turns if t.strip()]
        if len(turns) <= 1:
            return [("Thread", s) for s in _recursive_split(content, max_chars=max_chars, overlap=120)]
        grouped: list[tuple[str, str]] = []
        buf: list[str] = []
        buf_len = 0
        seg_idx = 1
        for turn in turns:
            if len(turn) > max_chars:
                if buf:
                    grouped.append((f"Part {seg_idx}", "\n\n".join(buf)))
                    seg_idx += 1
                    buf, buf_len = [], 0
                for sub in _recursive_split(turn, max_chars=max_chars, overlap=120):
                    grouped.append((f"Part {seg_idx}", sub))
                    seg_idx += 1
                continue
            if buf and buf_len + len(turn) + 2 > max_chars:
                grouped.append((f"Part {seg_idx}", "\n\n".join(buf)))
                seg_idx += 1
                # keep last turn as conversational overlap context
                last_turn = buf[-1]
                if len(last_turn) < 260 and len(last_turn) + len(turn) + 2 <= max_chars:
                    buf = [last_turn, turn]
                    buf_len = len(last_turn) + len(turn) + 2
                else:
                    buf = [turn]
                    buf_len = len(turn)
            else:
                buf.append(turn)
                buf_len += len(turn) + 2
        if buf:
            grouped.append((f"Part {seg_idx}", "\n\n".join(buf)))
        return grouped

    # Confluence, Jira, Drive: split along structural headings / labeled blocks
    heading_re = re.compile(
        r"(?m)^(?:#{1,3}\s+(.+)|([A-Z][A-Za-z0-9 /&(),.-]{2,64}):\s*$)"
    )
    matches = list(heading_re.finditer(content))
    if not matches:
        return [("Overview", s) for s in _recursive_split(content, max_chars=max_chars, overlap=140)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 40:
        preamble = content[: matches[0].start()].strip()
        if preamble:
            sections.append(("Overview", preamble))

    for i, m in enumerate(matches):
        heading = (m.group(1) or m.group(2) or "Section").strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[start:end].strip()
        if body:
            sections.append((heading[:70], body))

    # Pack small adjacent sections together; split oversized ones cleanly
    out = []
    buf_heading = ""
    buf_body = ""
    for heading, body in sections:
        if len(body) > max_chars:
            if buf_body:
                out.append((buf_heading, buf_body))
                buf_heading, buf_body = "", ""
            for sub in _recursive_split(body, max_chars=max_chars, overlap=140):
                out.append((heading, sub))
        elif buf_body and len(buf_body) + len(body) + 2 <= max_chars:
            buf_body = f"{buf_body}\n\n{body}"
            if heading not in buf_heading and len(buf_heading) < 55:
                buf_heading = f"{buf_heading} / {heading}"
        else:
            if buf_body:
                out.append((buf_heading, buf_body))
            buf_heading = heading
            buf_body = body
    if buf_body:
        out.append((buf_heading, buf_body))
    return out


def chunk_document(
    doc: EnterpriseDocument,
    strategy: ChunkingStrategy = "source-aware-metadata",
    max_chunks_per_doc: int = 18,
) -> list[DocumentChunk]:
    """Chunk a single enterprise document using the selected strategy."""
    raw_chunks: list[tuple[str, str]] = []  # (indexed_text, display_text)

    if strategy == "fixed-512":
        # Deliberately naive baseline: fixed 512-char body slices without title/source headers
        for piece in _fixed_window_split(doc.content, chunk_size=512, overlap=64)[:max_chunks_per_doc]:
            raw_chunks.append((piece, piece))

    elif strategy == "recursive-1024":
        for piece in _recursive_split(doc.content, max_chars=1024, overlap=128)[:max_chunks_per_doc]:
            indexed = f"{doc.title}\n\n{piece}"
            raw_chunks.append((indexed, piece))

    elif strategy == "source-aware-metadata":
        segments = _split_source_aware_segments(doc, max_chars=1050)[:max_chunks_per_doc]
        for hint, body in segments:
            header = _format_source_header(doc, section_hint=hint)
            indexed = f"{header}\n{body}"
            raw_chunks.append((indexed, body))
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    total = len(raw_chunks)
    out: list[DocumentChunk] = []
    for idx, (indexed_text, display_text) in enumerate(raw_chunks):
        out.append(
            DocumentChunk(
                chunk_id=f"{doc.doc_id}::c{idx:02d}",
                doc_id=doc.doc_id,
                source=doc.source,
                title=doc.title,
                chunk_index=idx,
                total_chunks=total,
                strategy=strategy,
                text=indexed_text,
                display_text=display_text,
                metadata=dict(doc.metadata),
            )
        )
    return out


def chunk_corpus(
    docs: list[EnterpriseDocument],
    strategy: ChunkingStrategy = "source-aware-metadata",
    max_chunks_per_doc: int = 18,
) -> list[DocumentChunk]:
    """Chunk an entire corpus with the specified strategy."""
    chunks: list[DocumentChunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, strategy=strategy, max_chunks_per_doc=max_chunks_per_doc))
    return chunks
