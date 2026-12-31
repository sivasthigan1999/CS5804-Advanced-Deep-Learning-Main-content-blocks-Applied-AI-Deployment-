# Demo script (maximum five minutes)

**Before recording:** complete README steps 1 to 5, wake the endpoint with
`python scripts/verify_deployment.py --version 1`, and open the browser tabs listed below. Hide
the AWS account ID and check that no credentials are visible in the terminal.

| Time | Show | Say |
|---|---|---|
| 0:00-0:30 | `docs/architecture.png` | The use case, the users, and why the two models are kept apart |
| 0:30-1:15 | SageMaker Pipeline graph; Model Registry showing the approved version | The gate, registration as pending, approval by a person |
| 1:15-1:45 | Workflow 3 run, "Verify the live version" step | Deployment is separate and proves which version is live |
| 1:45-3:00 | `python scripts/invoke.py --unsigned-too` | 403 without a signature, 200 with one. Point out `model_version`, `note_source: foundation_model` and `identifiers_removed` |
| 3:00-3:40 | `python scripts/invoke.py --case prompt_injection` | The message is blocked, the priority stays `same_day_review`, and a template note is returned |
| 3:40-4:30 | `python scripts/simulate_fm_outage.py on`, then `python scripts/invoke.py` | A real Bedrock error: the priority still arrives and the nurse gets a safe note |
| 4:30-5:00 | `evidence/README.md` | Gate failure test, rollback procedure, clean-up |

**After recording:** run `python scripts/simulate_fm_outage.py off`, capture the evidence, then run
`./scripts/cleanup.sh`.
