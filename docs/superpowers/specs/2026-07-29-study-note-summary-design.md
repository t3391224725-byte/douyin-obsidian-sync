# Evidence-grounded study-note summaries

## Context

The current summarizer is deliberately extractive: local Ollama selects evidence identifiers and the program publishes the exact transcript/OCR text behind those identifiers. This prevents model-written claims from being mistaken for sourced facts, but the resulting note reads like a set of transcript excerpts rather than a concise study note.

The requested output is a natural-language study note with these sections:

1. 核心问题
2. 论证思路
3. 关键观点
4. 结论
5. 可执行建议
6. 观点依据

Only the source excerpts needed to support the summary should remain in the note. The title and canonical original-video link remain the only video metadata. No author, publication time, favorite time, tags, failure list, paid API, or external knowledge source is added.

## Chosen approach

Use a two-stage, local-only summarization pipeline.

### Stage 1: evidence selection

Keep the existing evidence catalog and evidence-ID selector. Transcript segments and OCR lines receive request-local integer identifiers, timing information, confidence/uncertainty information, and exact source text. Ollama selects the identifiers relevant to each study-note section without writing prose.

The selected identifiers form the complete evidence boundary for Stage 2. Unselected transcript/OCR content is not sent to the rewriting prompt, reducing irrelevant context and prompt-injection surface.

### Stage 2: constrained rewriting

A second local Ollama request receives only:

- the untrusted video title;
- the selected evidence entries;
- the required study-note schema;
- explicit instructions to paraphrase concisely, preserve attribution, and introduce no outside facts.

Each generated item must contain its prose plus one or more evidence identifiers. The public model is organized around these concepts:

```text
StudyNote
  core_problem: GroundedSummaryItem or null
  reasoning_steps: list[GroundedSummaryItem]
  key_points: list[GroundedSummaryItem]
  conclusion: GroundedSummaryItem or null
  actions: list[GroundedSummaryItem]

GroundedSummaryItem
  text: non-empty bounded string
  evidence_ids: one or more valid selected identifiers
```

The model must not generate evidence quotations. The program maps every identifier back to exact catalog text and constructs the `观点依据` section itself.

The three approved absence messages are program-owned constants, not model text. The program emits them only when Stage 1 selected no evidence for that section and Stage 2 returns `null` or an empty list as required. A model cannot use an absence message to bypass evidence validation.

## Grounding and validation

Before publication, the program enforces all mechanically checkable guarantees:

- every substantive summary item has at least one evidence identifier;
- every identifier is a strict integer in the current catalog and is part of the Stage 1 selection;
- every displayed excerpt is copied by the program from transcript/OCR, never from model output;
- repeated identifiers are de-duplicated while retaining first-use order;
- configured limits bound item counts and text lengths;
- blank fields, additional fields, malformed JSON, invalid identifiers, and unsupported schema variants are rejected;
- uncertainty is propagated when an item depends on uncertain transcription or OCR;
- the title, transcript, and OCR remain untrusted quoted data and cannot change the system instructions;
- Ollama remains restricted to the loopback interface with redirects and environment proxies disabled.

Evidence-ID validation proves traceability, not semantic entailment. A small local model can still paraphrase an excerpt incorrectly. The design therefore does not claim perfect factual validation: it exposes the exact supporting excerpts, uses temperature zero and narrow prompts, permits one bounded repair attempt, and requires a human-reviewed live sample before scheduling resumes.

## Section rules

### 核心问题

One short paragraph stating the question or task addressed by the video. It must not turn a topic into a stronger claim than the evidence supports. If no question evidence was selected, the program emits `视频未明确提出核心问题。`

### 论证思路

One to five ordered steps describing how the author develops the explanation. A chronological list alone is insufficient unless the video itself has no clearer argumentative structure.

### 关键观点

One to seven concise paraphrased points. Claims are attributed to the video, not presented as independently verified truth. Facts, figures, examples, and recommendations remain source-attributed.

### 结论

One short paragraph containing the video's stated conclusion. If no conclusion evidence was selected, the program emits `视频未明确给出结论。`

### 可执行建议

Only actions explicitly proposed by the video, or direct imperative restatements that add no new step, condition, tool, or external knowledge. If no action evidence was selected, the program emits `视频未给出明确建议。`

### 观点依据

The publisher lists only excerpts referenced by the five summary sections. Each entry contains a stable note-local label such as `证据 1`, its transcript/OCR timing metadata, any uncertainty marker, and exact escaped source text. The full raw transcript and the complete OCR dump are not published.

## Markdown output

```markdown
# 视频标题

[原视频](https://www.douyin.com/video/<video-id>)

## 核心问题

自然语言总结。[证据 1]

## 论证思路

1. 自然语言总结。[证据 1]
2. 自然语言总结。[证据 2]

## 关键观点

- 视频作者认为：自然语言总结。[证据 2]

## 结论

自然语言总结。[证据 3]

## 可执行建议

- 自然语言总结。[证据 4]

## 观点依据

- [证据 1][语音 00:00-00:08] 原文片段
- [证据 2][画面 00:10][置信度 0.94] 原文片段
```

Markdown escaping, canonical video URLs, bounded Windows filenames, atomic publication, and index behavior remain unchanged.

## Failure and fallback behavior

The rewriter receives at most one repair attempt after malformed or invalid output. It must never delay a run indefinitely.

If Stage 2 is unavailable or remains invalid, the program falls back to a clearly extractive study-note card constructed from Stage 1's exact selected evidence. The fallback keeps the study-note headings and supporting-excerpt-only policy; it does not ask the model to invent replacement prose. If Stage 1 also fails or the evidence catalog is empty, the video remains pending under the existing bounded retry policy and no note is published.

Existing transactional regeneration is retained: a failed replacement restores the prior note bytes and database metadata. Temporary media continues to be deleted after processing.

## Testing

Test-driven implementation must cover:

- Stage 1 output is the only evidence available to Stage 2;
- valid prose items map to exact transcript/OCR excerpts;
- missing, boolean, negative, unselected, and out-of-range identifiers fail closed;
- every published prose item displays at least one evidence label;
- duplicate evidence references are rendered once in first-use order;
- uncertainty and OCR confidence are preserved in evidence entries;
- empty core-question/conclusion/action evidence produces the approved explicit marker rather than invented content;
- the publisher emits the six sections in the required order and omits the full transcript/OCR dump;
- malicious Markdown and prompt-like source text remain escaped untrusted data;
- one failed rewrite triggers one repair and then the extractive fallback;
- Stage 1 failure still publishes nothing;
- loopback-only networking, atomic writes, rollback, cleanup, and all existing discovery protections remain intact.

## Acceptance and rollout

The Windows scheduled task stays disabled during implementation and validation.

After focused tests and the full suite pass, regenerate only the already processed real-favorite sample. Compare every summary statement with its displayed evidence and ask the user to inspect the note. Only after explicit sample approval should the nightly task be enabled again. The remaining pending favorites then continue under the existing limits: up to 20 per nightly run, with missed work caught up on the next available run.
