# Pioneer TF Evidence Agent

An auditable literature pipeline that searches for a transcription factor, downloads legally available open-access full text, extracts candidate passages, and uses an LLM to classify evidence for pioneer activity.

## Why the output is not simply yes/no

Pioneer activity can depend on cell type, developmental stage, cofactors, and assay. The final vocabulary is therefore:

- `established_pioneer_tf`: replicated direct mechanistic evidence across appropriate contexts.
- `context_dependent_pioneer_activity`: convincing evidence only in specified contexts.
- `candidate_pioneer_tf`: suggestive but incomplete direct evidence.
- `not_supported`: the collected literature does not support the claim.
- `contradicted`: direct evidence argues against the claim.
- `insufficient_evidence`: too little accessible or relevant evidence.

The evidence hierarchy gives greatest weight to experiments showing binding to closed or nucleosomal chromatin followed by TF-dependent accessibility. A paper calling a TF “pioneer” without such evidence is recorded, but is weaker.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
export OPENAI_API_KEY='...'
```

## Usage

```bash
pioneer-tf collect FOXA1 --alias HNF3A --limit 100 --email YOUR_EMAIL@example.org
```

To collect papers and candidate passages without an OpenAI API call:

```bash
pioneer-tf collect FOXA1 --alias HNF3A --skip-llm
```

Each run creates `results/<TF>/` containing paper metadata, full-text XML/text where open access permits it, abstract-only records otherwise, extracted passages, per-paper assessments, a flat evidence table, retrieval coverage, and a final assessment.

## Evidence and audit safeguards

- Every extracted quote must be an exact substring of a stored passage; otherwise the run fails.
- Full-text and abstract-only papers are explicitly distinguished.
- Preprints are marked and should not be counted as independent evidence when they duplicate a journal article.
- The model only sees locally stored candidate passages, so every judgment can be checked.
- `retrieval_coverage.json` makes missing full text visible rather than silently treating it as negative evidence.

## Important limitations

- TF aliases must be supplied for good recall; ambiguous aliases can reduce precision.
- Automated XML section parsing is imperfect, and publisher supplements may be absent.
- “No evidence found” is not evidence that a TF is not a pioneer factor.
- A domain expert should manually review all high-impact labels before manuscript use.
- Respect publisher licenses. The downloader intentionally does not bypass paywalls.

