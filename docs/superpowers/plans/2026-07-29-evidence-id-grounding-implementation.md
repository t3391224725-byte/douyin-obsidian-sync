# Evidence-ID Grounding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make local Ollama summaries reliably publishable by having the model select evidence identifiers that the program maps back to exact transcript/OCR text.

**Architecture:** `OllamaSummarizer` builds a per-request evidence catalog, serializes its integer identifiers with the untrusted video data, validates a private draft response, and converts it into the existing publisher-facing `KnowledgeCard`. Exact evidence text comes only from the catalog; invalid identifiers fail closed and use the existing single repair attempt.

**Tech Stack:** Python 3.12, Pydantic 2, httpx, Ollama structured outputs, pytest.

## Global Constraints

- Use only the local loopback Ollama endpoint and the installed `qwen3:4b-instruct` model; no cloud AI API.
- Exact evidence text must come from the supplied transcript/OCR, never from model output.
- Key points must begin with `视频作者认为` and the prefix must be added at most once.
- Invalid, missing, boolean, negative, or out-of-range evidence identifiers fail closed.
- Preserve the existing two-request maximum and timeouts: connect 2 seconds, read 300 seconds, write 30 seconds, pool 2 seconds.
- Preserve `trust_env=False`, redirect blocking, loopback URL validation, untrusted-data boundaries, and the unverified-source warning.
- Keep the public `KnowledgeCard` and publisher interface backward compatible.
- Do not access live Douyin, live user media, the runtime SQLite database, or Windows Task Scheduler during implementation and review.

---

### Task 1: Evidence catalog, draft schema, and exact local mapping

**Files:**
- Modify: `src/douyin_obsidian/summarizer.py`
- Test: `tests/test_summarizer.py`

**Interfaces:**
- Consumes: `OllamaSummarizer.summarize(title: str, transcript: list[TranscriptSegment], ocr: list[OcrLine]) -> KnowledgeCard`.
- Produces: the same public `KnowledgeCard`; private `EvidenceEntry`, `DraftGroundedPoint`, and `DraftKnowledgeCard` types may be introduced inside `summarizer.py`.
- The model-facing point shape is `{"text": str, "evidence_id": int}`. The publisher-facing point remains `GroundedPoint(text: str, evidence: str)`.

- [ ] **Step 1: Write failing catalog-serialization tests**

Add focused tests showing that blank source lines are omitted, sequential identifiers are stable, and source metadata/text are preserved in the untrusted JSON input:

```python
def test_summarizer_serializes_deterministic_evidence_ids() -> None:
    transcript = [
        TranscriptSegment(start=0.0, end=1.0, text="第一句", uncertain=False),
        TranscriptSegment(start=1.0, end=2.0, text="   ", uncertain=True),
    ]
    ocr = [OcrLine(timestamp=3.0, text="画面原文", confidence=0.92, uncertain=False)]

    catalog = OllamaSummarizer._build_evidence_catalog(transcript, ocr)
    payload = OllamaSummarizer._serialize_input("标题", catalog)

    assert '"evidence_id":0' in payload
    assert '"evidence_id":1' in payload
    assert '"text":"第一句"' in payload
    assert '"text":"画面原文"' in payload
    assert '"text":"   "' not in payload
```

- [ ] **Step 2: Run the catalog test and verify RED**

Run:

```powershell
uv run --locked pytest tests/test_summarizer.py::test_summarizer_serializes_deterministic_evidence_ids -v
```

Expected: FAIL because current serialized transcript/OCR entries have no `evidence_id` and retain blank lines.

- [ ] **Step 3: Implement the evidence catalog and serialization**

Introduce a private immutable entry and one builder shared by serialization and mapping:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class EvidenceEntry:
    evidence_id: int
    source: Literal["transcript", "ocr"]
    text: str
    start: float | None = None
    end: float | None = None
    timestamp: float | None = None
    uncertain: bool = False
    confidence: float | None = None

def _build_evidence_catalog(
    transcript: list[TranscriptSegment], ocr: list[OcrLine]
) -> list[EvidenceEntry]:
    entries: list[EvidenceEntry] = []
    # Append non-blank transcript entries first, then non-blank OCR entries.
    # Assign evidence_id=len(entries) and preserve the original stripped text.
    return entries
```

Change `_serialize_input` to accept the already-built catalog. Build the catalog exactly once in `summarize`, then pass that same catalog to both input serialization and draft-to-card mapping. Include `evidence_id` on every serialized source record and do not duplicate blank source records.

- [ ] **Step 4: Run the catalog test and existing injection-boundary tests**

Run:

```powershell
uv run --locked pytest tests/test_summarizer.py -k "serialize or injection or untrusted" -v
```

Expected: new catalog test PASS; existing BEGIN/END untrusted-data and prompt-injection tests PASS.

- [ ] **Step 5: Write failing draft-to-card grounding tests**

Use `httpx.MockTransport` to return a draft response with integer IDs. Cover transcript evidence, OCR evidence, prefix insertion, and no double prefix:

```python
def test_summarizer_maps_ids_to_exact_source_text_and_attributes_points() -> None:
    response = {
        "overview": "概述",
        "key_points": [{"text": "应先理解原理", "evidence_id": 0}],
        "facts": [{"text": "画面列出一个公式", "evidence_id": 1}],
        "actions": ["复习原理"],
        "concepts": ["原理"],
        "source_warning": SOURCE_WARNING,
    }
    # Mock /api/chat with response as message.content JSON.
    card = summarizer.summarize(
        "标题",
        [TranscriptSegment(0.0, 1.0, "必须先理解原理", False)],
        [OcrLine(2.0, "公式：A=B", 0.9, False)],
    )
    assert card.key_points[0].text == "视频作者认为：应先理解原理"
    assert card.key_points[0].evidence == "必须先理解原理"
    assert card.facts[0].text == "画面列出一个公式"
    assert card.facts[0].evidence == "公式：A=B"
```

Add a second key point already beginning with `视频作者认为：` and assert the prefix occurs once.

- [ ] **Step 6: Write failing invalid-ID and empty-catalog tests**

Parameterize draft identifiers `True`, `-1`, and `len(catalog)`; return the invalid response twice and assert the summarizer fails closed after exactly two requests. Add a missing `evidence_id` case and a call with only blank transcript/OCR text.

```python
@pytest.mark.parametrize("bad_id", [True, -1, 2])
def test_summarizer_rejects_invalid_evidence_ids_after_one_repair(bad_id: object) -> None:
    # Both mock responses contain bad_id.
    with pytest.raises((ValidationError, UngroundedOutput, MalformedOutput)):
        summarizer.summarize("标题", transcript, ocr)
    assert request_count == 2

def test_summarizer_rejects_an_empty_evidence_catalog_without_requesting_ollama() -> None:
    with pytest.raises(UngroundedOutput):
        summarizer.summarize("标题", [], [])
    assert request_count == 0
```

- [ ] **Step 7: Run the new mapping tests and verify RED**

Run:

```powershell
uv run --locked pytest tests/test_summarizer.py -k "maps_ids or invalid_evidence_ids or empty_evidence_catalog" -v
```

Expected: FAIL because current response schema requires copied `evidence` strings and has no ID mapping.

- [ ] **Step 8: Implement private draft models and exact mapping**

Add private Pydantic models that are visible to Ollama's JSON Schema:

```python
class DraftGroundedPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    evidence_id: int = Field(ge=0, strict=True)

class DraftKnowledgeCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overview: str
    key_points: list[DraftGroundedPoint] = Field(min_length=1, max_length=7)
    facts: list[DraftGroundedPoint] = Field(min_length=0, max_length=20)
    actions: list[str] = Field(min_length=1, max_length=10)
    concepts: list[str] = Field(min_length=0, max_length=10)
    source_warning: Literal[SOURCE_WARNING]
```

Make `_request_card` validate `DraftKnowledgeCard` with `DraftKnowledgeCard.model_json_schema()`. Convert only after validating IDs:

```python
def _ground_draft(draft: DraftKnowledgeCard, catalog: list[EvidenceEntry]) -> KnowledgeCard:
    def evidence_for(evidence_id: int) -> str:
        if isinstance(evidence_id, bool) or not 0 <= evidence_id < len(catalog):
            raise UngroundedOutput("draft evidence_id is outside the supplied catalog")
        return catalog[evidence_id].text

    def attributed(text: str) -> str:
        stripped = text.strip()
        return stripped if stripped.startswith("视频作者认为") else f"视频作者认为：{stripped}"

    return KnowledgeCard(
        overview=draft.overview,
        key_points=[GroundedPoint(text=attributed(p.text), evidence=evidence_for(p.evidence_id)) for p in draft.key_points],
        facts=[GroundedPoint(text=p.text, evidence=evidence_for(p.evidence_id)) for p in draft.facts],
        actions=draft.actions,
        concepts=draft.concepts,
        source_warning=draft.source_warning,
    )
```

Build the catalog once in `summarize`. If empty, raise `UngroundedOutput` before any HTTP request. On each request, validate the draft, map it locally, and return the public card. Keep the existing two-attempt loop and repair message.

- [ ] **Step 9: Make identifier bounds visible in the request schema**

Before posting, deep-copy the draft schema and set the `evidence_id` maximum in the referenced draft-point definition to `len(catalog) - 1`. Pass that schema as Ollama's `format`. Runtime `evidence_for` remains authoritative. Add a MockTransport assertion that the request schema has integer type, minimum `0`, and maximum equal to the last valid ID.

- [ ] **Step 10: Verify focused summarizer behavior**

Run:

```powershell
uv run --locked pytest tests/test_summarizer.py -v
```

Expected: all summarizer tests PASS, including two-attempt, timeout, local-only, injection, malformed-response, and new ID-grounding cases.

- [ ] **Step 11: Run the full offline verification**

Run:

```powershell
uv run --locked pytest -v
git diff --check
git status --short
```

Expected: full suite PASS with only the documented Windows symlink skip; diff check clean; only the summarizer, tests, plan/spec, and ignored SDD report differ from the previous reviewed commit.

- [ ] **Step 12: Commit the implementation**

```powershell
git add src/douyin_obsidian/summarizer.py tests/test_summarizer.py
git commit -m "fix: ground summaries by evidence id"
```

Write `.superpowers/sdd/task-11-report.md` with RED evidence, focused/full results, and confirmation that no live Douyin, runtime DB, or scheduled-task operation occurred.

---

### Task 2: Review and resume the existing live quality gate

**Files:**
- No production files unless live acceptance identifies another reproducible mismatch.
- Runtime outputs after review: up to three notes under `D:\广西民族大学考研\抖音收藏\视频笔记\YYYY-MM` and the existing index.

**Interfaces:**
- Consumes: the reviewed `OllamaSummarizer.summarize(...) -> KnowledgeCard` from Task 1 and the existing pending SQLite queue.
- Produces: three manually reviewed, evidence-grounded notes or a precise new failure diagnosis; it does not install the scheduler unless all three notes pass.

- [ ] **Step 1: Independently review Task 1**

Review the exact Task 1 commit against `docs/superpowers/specs/2026-07-29-evidence-id-grounding-design.md`. Reject any path that accepts model-provided evidence text, allows invalid IDs, weakens loopback protection, or exceeds two requests.

- [ ] **Step 2: Run fresh offline verification**

```powershell
uv run --locked pytest -v
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\validate.ps1
git status --short
```

Expected: tests and validation PASS; worktree clean.

- [ ] **Step 3: Run at most three pending videos**

```powershell
uv run --locked python -m douyin_obsidian run --limit 3
```

Expected: up to three items complete or fail closed; no run processes more than three items.

- [ ] **Step 4: Verify runtime and note invariants**

Query SQLite counts, verify the runtime temp directory has zero subdirectories, verify index rows equal completed rows, and inspect every newly completed note. Each key point's evidence must exactly match a raw transcript/OCR line in the note; metadata remains title plus original link only; unverified warnings and uncertainty markers remain present.

- [ ] **Step 5: Continue the original Task 11 gate**

If fewer than three notes complete because items are skipped, rerun `--limit 3` until three normal-video notes complete or no eligible pending item remains. If a reproducible failure occurs, return to systematic debugging and TDD. Do not install or start the scheduled task until three notes pass manual evidence review.
