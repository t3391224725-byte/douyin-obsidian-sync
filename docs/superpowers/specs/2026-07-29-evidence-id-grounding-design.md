# Evidence-ID grounding for local video summaries

## Context

The live three-video quality gate proved that local media extraction, Whisper transcription, RapidOCR, and cleanup work, but no note could be safely published. The local `qwen3:4b-instruct` model returned either key-point text without the required attribution prefix or an evidence quotation that was not an exact substring of the supplied transcript/OCR. Extending the bounded Ollama read timeout fixed premature transport failures but cannot make copied evidence reliable.

The system must continue to use only local models, must not weaken grounding checks, and must never publish a point whose source cannot be traced to the raw transcript or OCR retained in the note.

## Chosen design

Before calling Ollama, the summarizer builds an ordered evidence catalog from every non-blank transcript segment and OCR line. Each entry has a sequential integer `evidence_id`, its source kind, timing metadata, uncertainty metadata, and the original text.

The untrusted input sent to Ollama includes these identifiers. The structured response no longer asks the model to copy evidence text. Each draft key point and fact contains:

- `text`: the model's proposed statement;
- `evidence_id`: the integer identifier of one supplied catalog entry.

The local program converts the draft response into the existing public `KnowledgeCard` only after validation:

1. every referenced identifier exists in the current catalog;
2. the evidence text is taken directly from that catalog, never from model output;
3. every key point is deterministically formatted as `视频作者认为：<model text>` unless the prefix is already present;
4. facts keep their model text but receive exact catalog evidence;
5. the existing unverified-source warning, actions, concepts, and overview rules remain in force.

An invalid identifier, malformed draft, missing key point, or other schema violation triggers the existing single repair request. A second invalid response fails closed and creates no note.

## Data flow

```text
Transcript/OCR
  -> evidence catalog with local integer IDs
  -> untrusted JSON input to local Ollama
  -> draft card containing evidence IDs
  -> identifier/range validation
  -> exact source-text mapping and attribution prefix
  -> existing KnowledgeCard
  -> existing publisher and raw-evidence section
```

No catalog, prompt, transcript, OCR text, or model response leaves the local machine. Catalog identifiers are per request and are not stable external identifiers.

## Boundaries and error handling

- Empty or whitespace-only transcript/OCR lines are not catalog entries.
- If the catalog is empty, summarization fails closed; it does not invent a source.
- Identifier values must be integers within the current catalog bounds; booleans and negative/out-of-range values are invalid.
- The response schema should expose the identifier requirement to Ollama. Runtime range validation remains authoritative even if constrained decoding is bypassed.
- The existing two-attempt limit and HTTP timeouts remain unchanged: connect 2 seconds, read 300 seconds, write 30 seconds, pool 2 seconds.
- `think:false` is not added: a local A/B request showed no thinking content and no speed advantage.
- Existing loopback-only URL validation, `trust_env=False`, redirect blocking, prompt-injection boundary, and evidence warning remain unchanged.

## Testing

Tests must prove:

- transcript and OCR entries receive deterministic IDs and preserve exact text;
- a valid draft maps IDs back to exact transcript/OCR evidence;
- key-point attribution is added exactly once;
- facts are grounded without the key-point prefix;
- negative, boolean, missing, and out-of-range IDs fail closed;
- an empty catalog fails closed;
- the repair attempt still occurs at most once;
- malicious instructions inside title/transcript/OCR remain untrusted data;
- local-only HTTP protections and bounded timeouts remain unchanged;
- publisher-facing `KnowledgeCard` behavior remains compatible with existing tests.

After unit and full-suite verification, live acceptance restarts with at most three pending videos. Generated notes must then be manually checked against their mapped evidence before any scheduled task is installed.
