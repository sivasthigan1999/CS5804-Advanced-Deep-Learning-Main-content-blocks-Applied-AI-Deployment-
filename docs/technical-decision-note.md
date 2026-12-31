# Technical decision note: oncology check-in triage

**Purpose.** The system ranks chemotherapy patients' symptom check-ins for nurse review and drafts a handover note. The most harmful error is an urgent check-in shown as routine, and that shaped the decisions below.

## Architecture
- **The two models are kept apart.** The ML model and fixed red-flag rules set the priority; the foundation model (FM) only writes the note. A bad note therefore cannot change who is called first.
- **AWS serverless hosting.** The SageMaker serverless endpoint, Lambda and API Gateway cost little when idle. The trade-off is slow first calls, which time out safely to manual review.
- **Access.** Clients sign requests with IAM (SigV4). GitHub uses short-lived OIDC credentials, so no keys are stored.

## Registration and release
- **Gate.** On held-out data a candidate needs recall ≥ 0.85, precision ≥ 0.50, ROC AUC ≥ 0.85, recall ≥ 0.75 in every age band, recall at least 0.05 above the rules alone, and at least 100 urgent test cases. Recall comes first; precision protects nurses from alert fatigue.
- **Why several criteria.** In the local failure test, a model trained on shuffled labels still reached recall 0.89 by flagging almost everyone. Precision (0.10) and AUC (0.50) rejected it.
- **Separate steps.** The pipeline can only register a version as *pending*. A person approves it, and CI has no permission to do so. A separate workflow deploys approved versions only.

## Foundation model safety
- **Before the call.** Name, record number and exact age are never sent as fields. The free-text message is redacted with patterns, the patient's known details and a masking Bedrock guardrail. If redaction fails, the FM is not called.
- **During the call.** A second Bedrock guardrail blocks prompt attacks, harmful content, medication advice, diagnoses and any remaining PII. The note is requested as text, because guardrails do not inspect tool-call arguments.
- **After the call.** Code checks the format, unchanged priority, complete symptom list, numbers found in the input, PII, links and unsafe advice. Any failure discards the whole note.
- **Model choice.** Amazon Nova 2 Lite. Claude Opus 5.5 was the first choice, but account access was not in place. In a trial with the real prompt and controls, 47 of 49 completed Nova notes were valid; the validator rejected two that added a number not in the input.

## Failure handling
| Failure | Result |
|---|---|
| ML endpoint down or slow | Red-flag rules still apply; otherwise *manual review*, never *routine* |
| FM error, timeout or guardrail block | Priority unchanged; template note with a reason code |
| Invalid FM output | One retry if time allows, then the template note |
| PII detection down | FM not called; template note |

Timeouts add up to 27 seconds, inside the 30-second API limit. Logs hold outcome codes, never patient text.

## Rollback
1. Run the deployment workflow with the earlier approved version number. Each model artifact contains its own serving code, so both are restored together.
2. Verify that the endpoint resolves to that registry version, that predictions carry its version label, and that known cases give the expected results.
3. If verification fails, the workflow restores the previous endpoint configuration. Mark the faulty version *Rejected* so that it cannot be deployed again.
