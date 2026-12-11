"""Fetch real EnterpriseRAG-Bench documents & 60 labeled questions from onyx-dot-app/EnterpriseRAG-Bench.

Pulls:
  - 60 labeled questions from `onyx-dot-app/EnterpriseRAG-Bench` (`questions.jsonl`):
      10 Slack, 10 Email (Gmail), 10 Jira, 10 Confluence, 10 Drive (Google Drive),
      plus 10 cross-source questions spanning those 5 sources.
  - All ground-truth documents (`expected_doc_ids`) from Hugging Face
    `onyx-dot-app/EnterpriseRAG-Bench` (config=documents, split=test).
  - Hard topical distractor documents retrieved from the same 5 enterprise sources
    via Hugging Face Datasets Server search + per-source stratified sampling,
    bringing the reproducible local benchmark corpus to ~260 real documents.
"""

from __future__ import annotations

import ast
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "bench" / "data"
QUESTIONS_URL = "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/questions.jsonl"
HF_BASE = "https://datasets-server.huggingface.co"
HF_DATASET = "onyx-dot-app/EnterpriseRAG-Bench"

RAW_TO_NORM_SOURCE = {
    "slack": "slack",
    "gmail": "email",
    "jira": "jira",
    "confluence": "confluence",
    "google_drive": "drive",
}
TARGET_RAW_SOURCES = set(RAW_TO_NORM_SOURCE.keys())


def _http_get_json(url: str, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "enterprise-search-rag-bench/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
            print(f"  retrying ({attempt + 1}/{retries}) after {exc}")
    return {}


def _clean_content(raw_content: str, raw_source: str) -> str:
    text = raw_content.strip()
    if raw_source == "gmail" and text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return "\n\n---\n\n".join(str(item).strip() for item in parsed if str(item).strip())
        except Exception:
            pass
    return text


def _extract_metadata(doc_id: str, raw_source: str, title: str, content: str) -> dict:
    norm_source = RAW_TO_NORM_SOURCE[raw_source]
    meta: dict[str, str] = {
        "doc_id": doc_id,
        "source": norm_source,
        "raw_source": raw_source,
        "title": title.strip(),
    }

    if norm_source == "slack":
        channel = title.strip().lstrip("#")
        meta["channel"] = f"#{channel}" if channel else "#general"
        speakers = []
        for match in re.finditer(r"(?m)^([a-zA-Z][a-zA-Z0-9._-]{1,24}):\s", content):
            name = match.group(1)
            if name.lower() not in {"http", "https", "note", "update", "status", "tl", "summary", "action"}:
                if name not in speakers:
                    speakers.append(name)
            if len(speakers) >= 6:
                break
        if speakers:
            meta["participants"] = ", ".join(speakers)

    elif norm_source == "email":
        for field in ("From", "To", "Cc", "Date", "Subject"):
            m = re.search(rf"(?m)^{field}:\s*(.+)$", content)
            if m:
                meta[field.lower()] = m.group(1).strip()[:160]
        if "subject" not in meta:
            meta["subject"] = title.strip()

    elif norm_source == "jira":
        key_m = re.search(r"\b([A-Z]{2,8}-\d{2,6})\b", f"{title}\n{content[:1200]}")
        meta["ticket_key"] = key_m.group(1) if key_m else f"RED-{doc_id[5:9].upper()}"
        for field, key in [
            ("Status", "status"),
            ("Priority", "priority"),
            ("Severity", "severity"),
            ("Assignee", "assignee"),
            ("Reporter", "reporter"),
            ("Component", "component"),
        ]:
            m = re.search(rf"(?mi)^{field}:\s*(.+)$", content[:2000])
            if m:
                meta[key] = m.group(1).strip()[:100]
        if "status" not in meta:
            meta["status"] = "Resolved" if "resolution" in content.lower() else "Open"

    elif norm_source == "confluence":
        meta["space"] = "Redwood Engineering Wiki"
        headings = re.findall(r"(?m)^(?:#{1,3}\s+(.+)|([A-Z][A-Za-z0-9 /&()-]{3,55}):?)$", content[:3000])
        clean_h = [h[0] or h[1] for h in headings if (h[0] or h[1])][:6]
        if clean_h:
            meta["sections"] = " > ".join(clean_h[:4])

    elif norm_source == "drive":
        meta["doc_type"] = "Google Doc / Spec"
        owner_m = re.search(r"(?mi)^(?:Owner|Author|DRI):\s*(.+)$", content[:1200])
        if owner_m:
            meta["owner"] = owner_m.group(1).strip()[:100]

    return meta


def hf_filter_docs(where: str, length: int = 100, offset: int = 0) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": HF_DATASET,
            "config": "documents",
            "split": "test",
            "where": where,
            "offset": offset,
            "length": length,
        }
    )
    data = _http_get_json(f"{HF_BASE}/filter?{params}")
    return [r["row"] for r in data.get("rows", [])]


def hf_search_docs(query: str, length: int = 20) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "dataset": HF_DATASET,
            "config": "documents",
            "split": "test",
            "query": query,
            "offset": 0,
            "length": length,
        }
    )
    data = _http_get_json(f"{HF_BASE}/search?{params}")
    return [r["row"] for r in data.get("rows", [])]


def select_60_questions(all_questions: list[dict]) -> list[dict]:
    single_by_src: dict[str, list[dict]] = defaultdict(list)
    multi: list[dict] = []

    for q in all_questions:
        sts = q.get("source_types") or []
        doc_ids = q.get("expected_doc_ids") or []
        if not doc_ids or not set(sts).issubset(TARGET_RAW_SOURCES):
            continue
        if len(doc_ids) > 5:
            continue
        if len(sts) == 1:
            single_by_src[sts[0]].append(q)
        else:
            multi.append(q)

    selected: list[dict] = []
    # For each single source, pick 10 diverse questions across question types
    preferred_types = [
        "basic",
        "semantic",
        "constrained",
        "intra_document_reasoning",
        "completeness",
        "conflicting_info",
        "project_related",
        "miscellaneous",
    ]

    for raw_src in ["slack", "gmail", "jira", "confluence", "google_drive"]:
        pool = single_by_src[raw_src]
        by_type = defaultdict(list)
        for q in pool:
            by_type[q["question_type"]].append(q)

        picked: list[dict] = []
        # Round-robin across question types for balanced difficulty
        while len(picked) < 10:
            added = False
            for qt in preferred_types:
                if by_type[qt] and len(picked) < 10:
                    picked.append(by_type[qt].pop(0))
                    added = True
            if not added:
                break
        selected.extend(picked)

    # Pick 10 diverse multi-source questions
    multi_by_type = defaultdict(list)
    for q in multi:
        multi_by_type[q["question_type"]].append(q)
    picked_multi: list[dict] = []
    while len(picked_multi) < 10:
        added = False
        for qt in ["project_related", "conflicting_info", "constrained", "completeness"]:
            if multi_by_type[qt] and len(picked_multi) < 10:
                picked_multi.append(multi_by_type[qt].pop(0))
                added = True
        if not added:
            break
    selected.extend(picked_multi)
    assert len(selected) == 60, f"Expected 60 questions, got {len(selected)}"
    return selected


def _extract_search_phrase(question: str) -> str:
    # Extract capitalized terms or salient keywords for hard topical distractor search
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,}", question)
    stop = {
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "did", "does", "have", "has", "had", "about", "into", "over", "after",
        "before", "between", "under", "during", "including", "their", "there",
        "they", "should", "would", "could", "specified", "recommended", "according",
    }
    salient = [t for t in tokens if t.lower() not in stop]
    return " ".join(salient[:4])


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_q = Path("/tmp/erag_questions.jsonl")
    if tmp_q.exists():
        raw_lines = tmp_q.read_text(encoding="utf-8").splitlines()
    else:
        with urllib.request.urlopen(QUESTIONS_URL, timeout=30) as resp:
            raw_lines = resp.read().decode("utf-8").splitlines()

    all_questions = [json.loads(line) for line in raw_lines if line.strip()]
    selected_qs = select_60_questions(all_questions)

    expected_ids: list[str] = []
    seen_expected: set[str] = set()
    for q in selected_qs:
        for did in q["expected_doc_ids"]:
            if did not in seen_expected:
                seen_expected.add(did)
                expected_ids.append(did)

    print(f"Selected {len(selected_qs)} questions referencing {len(expected_ids)} unique ground-truth docs.")

    docs_by_id: dict[str, dict] = {}

    # 1. Fetch all ground-truth docs in batches of 10
    batch_size = 10
    for i in range(0, len(expected_ids), batch_size):
        batch = expected_ids[i : i + batch_size]
        where = " OR ".join(f"\"doc_id\"='{did}'" for did in batch)
        rows = hf_filter_docs(where, length=batch_size + 5)
        for row in rows:
            if row["source_type"] in TARGET_RAW_SOURCES:
                docs_by_id[row["doc_id"]] = row
        print(f"  fetched GT batch {i // batch_size + 1}/{(len(expected_ids) + batch_size - 1) // batch_size} -> {len(docs_by_id)} docs")

    missing = [did for did in expected_ids if did not in docs_by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} expected docs: {missing[:5]}")
    print(f"All {len(expected_ids)} ground-truth docs fetched cleanly!")

    # 2. Fetch topical distractors with a small, rate-limit-safe set of themed searches
    themes = [
        "failover latency",
        "streaming SSE",
        "retention policy",
        "dedicated pool",
        "cutover 502",
        "onboarding playbook",
        "quantization canary",
        "billing entitlement",
    ]
    hard_added = 0
    for theme in themes:
        time.sleep(0.8)
        try:
            rows = hf_search_docs(theme, length=25)
        except Exception as exc:
            print(f"  search skipped for '{theme}': {exc}")
            continue
        for row in rows:
            if row["source_type"] not in TARGET_RAW_SOURCES:
                continue
            did = row["doc_id"]
            if did not in docs_by_id:
                docs_by_id[did] = row
                hard_added += 1
        print(f"  themed distractors '{theme}' -> +{hard_added} total distractors ({len(docs_by_id)} docs)")

    # 3. Top up each of the 5 sources to at least 52 real docs each (~260+ total)
    per_source_min = 52
    for raw_src in ["slack", "gmail", "jira", "confluence", "google_drive"]:
        current = sum(1 for d in docs_by_id.values() if d["source_type"] == raw_src)
        need = max(0, per_source_min - current)
        if need > 0:
            time.sleep(0.8)
            rows = hf_filter_docs(f"\"source_type\"='{raw_src}'", length=min(100, need + 25), offset=15)
            for row in rows:
                if row["doc_id"] not in docs_by_id:
                    docs_by_id[row["doc_id"]] = row
                    current += 1
                    if current >= per_source_min:
                        break
        print(f"  source {raw_src:12s} -> {current} real documents")

    # Normalize & save corpus
    normalized_docs: list[dict] = []
    for did in sorted(docs_by_id.keys()):
        row = docs_by_id[did]
        raw_src = row["source_type"]
        norm_src = RAW_TO_NORM_SOURCE[raw_src]
        content = _clean_content(row["content"], raw_src)
        title = (row.get("title") or "").strip() or did
        metadata = _extract_metadata(did, raw_src, title, content)
        normalized_docs.append(
            {
                "doc_id": did,
                "source": norm_src,
                "raw_source": raw_src,
                "title": title,
                "content": content,
                "metadata": metadata,
                "is_ground_truth": did in seen_expected,
            }
        )

    corpus_path = DATA_DIR / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for doc in normalized_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # Normalize & save 60 questions
    normalized_qs: list[dict] = []
    for q in selected_qs:
        norm_sources = [RAW_TO_NORM_SOURCE[s] for s in q["source_types"]]
        primary_source = norm_sources[0] if len(set(norm_sources)) == 1 else "multi_source"
        normalized_qs.append(
            {
                "question_id": q["question_id"],
                "question_type": q["question_type"],
                "sources": sorted(set(norm_sources)),
                "primary_source": primary_source,
                "question": q["question"],
                "expected_doc_ids": q["expected_doc_ids"],
                "gold_answer": q["gold_answer"],
                "answer_facts": q.get("answer_facts", []),
            }
        )

    questions_path = DATA_DIR / "questions_60.jsonl"
    with questions_path.open("w", encoding="utf-8") as f:
        for q in normalized_qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    manifest = {
        "dataset": "onyx-dot-app/EnterpriseRAG-Bench",
        "dataset_url": "https://github.com/onyx-dot-app/EnterpriseRAG-Bench",
        "huggingface_url": "https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench",
        "company_simulated": "Redwood Inference",
        "total_documents": len(normalized_docs),
        "ground_truth_documents": sum(1 for d in normalized_docs if d["is_ground_truth"]),
        "distractor_documents": sum(1 for d in normalized_docs if not d["is_ground_truth"]),
        "documents_by_source": dict(Counter(d["source"] for d in normalized_docs)),
        "total_questions": len(normalized_qs),
        "questions_by_primary_source": dict(Counter(q["primary_source"] for q in normalized_qs)),
        "questions_by_type": dict(Counter(q["question_type"] for q in normalized_qs)),
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\nSaved EnterpriseRAG-Bench subset cleanly:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
