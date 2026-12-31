# Oncology symptom check-in triage: deployment report

CS5804 Applied AI Deployment

> **Draft status.** Every result below was observed. Only the clean-up row in section 6 is open, because the AWS resources stay live until the demonstration is recorded. Fill it in and remove this box before submission.

## 1. Use case
Patients having chemotherapy send symptom check-ins from home, and day-unit nurses decide whom to call first. A custom ML model predicts whether a check-in needs same-day review. A managed foundation model drafts the handover note for the call. Fixed red-flag rules can raise the priority but never lower it, and a nurse confirms every result. All data is synthetic.

## 2. Architecture
![Architecture](architecture.png)

The design separates model release from request handling. SageMaker Pipelines trains and evaluates candidates, the Model Registry holds versions for approval, and a separate GitHub Actions workflow deploys approved versions to a serverless endpoint. At request time, API Gateway checks the caller's IAM signature. A Lambda function then sets the priority, removes identifiers, calls Amazon Nova 2 Lite on Amazon Bedrock through a guardrail, and validates the output.

## 3. Release gate
The dataset has 12,000 synthetic check-ins, split 60/20/20 into training, validation and test data. The decision threshold is chosen on validation data and the gate is applied to test data. Two candidates were run locally through the same preprocessing, training and evaluation code that the pipeline uses.

| Metric | Minimum | Project dataset | Shuffled labels |
|---|---|---|---|
| Recall | 0.85 | 0.904 | 0.891 |
| Precision | 0.50 | 0.726 | **0.099** |
| ROC AUC | 0.85 | 0.988 | **0.495** |
| Recall, worst age band | 0.75 | 0.895 | 0.884 |
| Recall gain over rules | 0.05 | 0.240 | 0.786 |
| Urgent test cases | 100 | 229 | 229 |
| **Decision** | | **Eligible to register** | **Rejected** |

The rejected model reached high recall only by flagging almost everyone, so recall alone would have released it. The label noise in the synthetic data was reduced during development, after early gate results were weak or borderline. The metrics therefore show that the release process works, not how a model would perform on real patients.

## 4. Foundation model safety
| Stage | Control |
|---|---|
| Before the call | Identity fields and exact age are not sent. Free text is redacted with patterns, known patient details and a masking Bedrock guardrail. If redaction fails, the model is not called. |
| During the call | A second Bedrock guardrail is configured to block prompt attacks, harmful content, medication advice, diagnoses and remaining PII. |
| After the call | Code checks format, priority, symptoms, numbers, PII, links and unsafe advice. Any failure discards the note. |

## 5. Local test results
All 107 automated tests pass. They cover the gate, pipeline wiring, approval rules, rollback, redaction, output validation and dependency failures. AWS services are mocked in these tests, and the Bedrock replies in the local demonstration are simulated.

| Local scenario | Result |
|---|---|
| Message with five identifiers | All five replaced before the simulated model call |
| Note containing medication advice | Discarded; template note returned |
| Prompt injection, with a simulated guardrail block | Priority unchanged; template note returned |
| Foundation model timeout | Priority kept; template note returned |
| Both models unavailable | `manual_review`, never `routine` |

In the prompt-injection case the patient's temperature was 38.4 C. The ML model alone did not flag it (probability 0.228, threshold 0.237), but the red-flag rule raised it to same-day review.

## 6. AWS deployment results
| Item | Observed result | Evidence |
|---|---|---|
| Region and deployment date | `ap-south-1` (Mumbai), 31 December 2026 | |
| Pipeline execution status and duration | Succeeded in 6 min 51 s; the release gate evaluated to true | [Workflow run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/52996438103), `evidence/cloud/pipeline_executions.json` |
| Cloud gate metrics (recall, precision, ROC AUC) | 0.904, 0.726, 0.988; all six criteria passed | `evidence/cloud/cloud_evaluation.json` |
| Deployment attempted before approval | Refused: "version 1 is PendingManualApproval, not Approved" | `evidence/cloud/unapproved_version_refused.txt` |
| Registered version, approval status and reason | Version 1, Approved: "All six release criteria passed; reviewed by the project author for prototype use on synthetic data." | `evidence/cloud/model_versions.json` |
| Deployment workflow run | Succeeded in 2 min on the second attempt; the first failed (see below) | [Successful run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/53009915033), [failed run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/53008536425) |
| Live version confirmed by verification | Version 1: the endpoint resolves to that registry entry, and both known cases were answered correctly by `model-v1` | `evidence/cloud/verify_live.txt`, `live_endpoint.json` |
| Unsigned request, signed request | 403 Forbidden, 200 | `evidence/cloud/signed_and_unsigned.txt` |
| Bedrock call: note source, identifiers removed | `foundation_model`, five; 2.9 s in the function | `evidence/cloud/signed_and_unsigned.txt`, `lambda_log.txt` |
| Prompt injection: guardrail result | Blocked (`PROMPT_ATTACK`); template note; priority stayed `same_day_review`. The ML model had scored it as routine and the temperature rule raised it. | `evidence/cloud/prompt_injection.txt` |
| Simulated Bedrock outage | `fm_ValidationException`; priority unchanged; template note. Nova notes returned once the setting was restored. | `evidence/cloud/fm_outage.txt`, `after_outage.txt` |
| ML endpoint unavailable | `manual_review`, never `routine`; Nova still wrote the note | `evidence/cloud/ml_endpoint_down.txt` |
| Clean-up completed | [TO FILL] | Output of `cleanup.sh` |

### Foundation model trial
Amazon Nova 2 Lite was tried with the real prompt, guardrails and validator before the switch was deployed (`evidence/cloud/fm_trial.txt`). Of 49 completed notes, 47 were valid. The validator rejected two for a number that was not in the input; in a repeat of that case, the model had added a 38 C threshold of its own. All 15 prompt-injection attempts were blocked. In a burst of calls, 11 were throttled because the account allows 20 a minute.

### Problems met during deployment and how they were solved
| Problem | Solution |
|---|---|
| The first pipeline run failed in training: SageMaker passed the hyperparameter `C` as `-c`, which the script did not accept. | Renamed it to `inverse-regularization` and added a test. |
| The second run passed the gate but could not register: the role lacked `CreateModelPackageGroup`. | Added that permission for the `oncology-triage` group only. |
| The account's only training quota was for `ml.g5.xlarge`, a GPU instance the model does not need. | Made the instance type a setting and used the available quota. |
| An organisation policy denies Amazon Comprehend, planned for finding names. | Used a masking Bedrock guardrail instead. |
| That guardrail missed a name in the first live test, because it masks only when the text is checked as output. | Corrected the direction and made the test double behave the same way. |
| The main guardrail blocked the placeholder `[MRN]` as if it were a person's name. | Renamed it to `[RECORD_NUMBER]`. |
| The first model deployment failed: serverless containers do not run as root, and the serving code was installed where Python could not find it. | Pointed Python at the packaged code in the deployment script and added a test. The approved version 1 was not changed. |
| Access to Claude Opus 5.5 was not in place for the account. | Switched to Amazon Nova 2 Lite after the trial above. |
| The repository is public, so workflow logs would have shown the AWS account ID. | Moved the values that contain it to GitHub secrets and turned on masking. |

## 7. Rollback
Rollback uses the same workflow with an earlier approved version number. Each model artifact contains its own serving code, so both are restored together. Verification checks that the endpoint resolves to that registry version, that predictions carry its version label, and that known cases give the expected results. If verification fails, the workflow restores the previous configuration. This was tested locally against a mocked SageMaker service; the brief does not require a live rollback.

## 8. Limits
- Name detection covers English only. Mostly non-English messages are never sent to the foundation model.
- Output checks can miss a wrong statement made in words, so a nurse must confirm each note.
- The red-flag rules and thresholds are illustrative and have not been clinically validated.
