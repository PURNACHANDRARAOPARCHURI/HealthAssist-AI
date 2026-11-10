# Evaluation datasets

Put the datasets here. They are not committed, because most contain PHI or have licence
restrictions. Use held-out data the models never saw, ideally drawn from your own institution:
public benchmarks overstate real-world accuracy.

| Suite | File | Format | Suggested source |
|---|---|---|---|
| ocr | `ocr.jsonl` | `{"file": "scans/001.png", "text": "ground truth"}` | 200+ of your scanned reports, hand-transcribed |
| retrieval | `retrieval.jsonl` | `{"query": "...", "relevant_contains": ["exact phrase from the gold chunk"]}` | 300+ clinician-written questions over indexed documents |
| extraction | `extraction.jsonl` | `{"text": "...", "expected": {"medications": [...], "conditions": [...]}}` | n2c2 2018 Track 2 (medications), i2b2 2010 (concepts) |
| llm_qa | `llm_qa.jsonl` | `{"question": "...", "options": {"A": "..."}, "answer": "C"}` | MedQA-USMLE 4-option test split |
| groundedness | `groundedness.jsonl` | `{"sources": "...", "answer": "...", "label": 1}` | 200+ answers labelled grounded (1) or not (0) by clinicians |
| imaging | `imaging.csv` | `file,Atelectasis,Cardiomegaly,...` with 0/1/blank | CheXpert valid/test, MIMIC-CXR test, or local PACS export |

Run `docker compose run --rm api python /eval/run_eval.py --suite all`.
