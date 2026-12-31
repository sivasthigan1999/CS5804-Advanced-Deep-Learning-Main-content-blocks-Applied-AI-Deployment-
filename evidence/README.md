# Evidence index

"Local" evidence comes from real runs of this code without AWS. "Cloud" evidence needs the
deployed system and is marked **to capture** until it has been added to `evidence/cloud/`.

| Criterion | Marks | Local evidence | Cloud evidence |
|---|---|---|---|
| Automated cloud ML pipeline | 10 | [`pipeline.py`](../pipelines/pipeline.py), `tests/test_pipeline.py` | **To capture:** pipeline graph screenshot, `pipeline_executions.json` |
| Registration gate and failure test | 10 | [`gate_demo.txt`](local/gate_demo.txt), [passing report](local/gate_pass_evaluation.json), [failing report](local/gate_fail_evaluation.json) | **To capture:** `ReleaseGate` step result |
| Registry, versioning and approval | 10 | `tests/test_release.py`, [`approve_model.py`](../scripts/approve_model.py) | **To capture:** `model_versions.json`, registry screenshot |
| Separate CI/CD deployment workflow | 10 | [`deploy-model.yml`](../.github/workflows/deploy-model.yml) | **To capture:** link to a successful run |
| Authenticated inference, deployed model verified | 7 | [`verify_deployment.py`](../scripts/verify_deployment.py), `tests/test_release.py` | **To capture:** `invoke.py --unsigned-too` output, `live_endpoint.json` |
| Rollback strategy and verification | 3 | [Decision note](../docs/technical-decision-note.pdf), rollback test in `tests/test_release.py` | Not required by the brief |
| Managed FM integration | 10 | [`notes.py`](../app/notes.py) | **To capture:** response with `note_source: foundation_model` |
| Output validation | 8 | [`validation.py`](../app/validation.py), [`test_output.txt`](local/test_output.txt) | Shown in the same response |
| Sensitive data and PII | 8 | [`privacy.py`](../app/privacy.py), [`local_demo.txt`](local/local_demo.txt) | **To capture:** `identifiers_removed` in the response, a log entry without patient text |
| Output safety and guardrails | 8 | [`app.yaml`](../infra/app.yaml), [`local_demo.txt`](local/local_demo.txt) | **To capture:** `prompt_injection` response |
| Dependency failure handling | 6 | [`local_demo.txt`](local/local_demo.txt) | **To capture:** response during `simulate_fm_outage.py on` |
| Documentation and demonstration | 10 | [README](../README.md), [diagram](../docs/architecture.png) | **To capture:** video link |

In `local_demo.txt` the ML model is real, but the Bedrock responses are simulated.
It shows how the application behaves, not that a foundation model was called.
