# Evidence index

"Local" evidence comes from real runs of this code without AWS. "Cloud" evidence was captured from
the deployed system on 31 December 2026, with the AWS account ID masked. Items marked **to add**
are screenshots and the video.

| Criterion | Marks | Local evidence | Cloud evidence |
|---|---|---|---|
| Automated cloud ML pipeline | 10 | [`pipeline.py`](../pipelines/pipeline.py), `tests/test_pipeline.py` | [workflow run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/52996438103), [`pipeline_executions.json`](cloud/pipeline_executions.json) (two failed runs, then a successful one). **To add:** pipeline graph screenshot |
| Registration gate and failure test | 10 | [`gate_demo.txt`](local/gate_demo.txt), [passing report](local/gate_pass_evaluation.json), [failing report](local/gate_fail_evaluation.json) | [`cloud_evaluation.json`](cloud/cloud_evaluation.json); `ReleaseGate` outcome `True` in [`pipeline_executions.json`](cloud/pipeline_executions.json) |
| Registry, versioning and approval | 10 | `tests/test_release.py`, [`approve_model.py`](../scripts/approve_model.py) | [`model_versions.json`](cloud/model_versions.json), [`unapproved_version_refused.txt`](cloud/unapproved_version_refused.txt). **To add:** registry screenshot |
| Separate CI/CD deployment workflow | 10 | [`deploy-model.yml`](../.github/workflows/deploy-model.yml) | [successful run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/53009915033), [earlier failed run](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/actions/runs/53008536425) |
| Authenticated inference, deployed model verified | 7 | [`verify_deployment.py`](../scripts/verify_deployment.py), `tests/test_release.py` | [`signed_and_unsigned.txt`](cloud/signed_and_unsigned.txt), [`verify_live.txt`](cloud/verify_live.txt), [`live_endpoint.json`](cloud/live_endpoint.json) |
| Rollback strategy and verification | 3 | [Decision note](../docs/technical-decision-note.pdf), rollback test in `tests/test_release.py` | Not required by the brief |
| Managed FM integration | 10 | [`notes.py`](../app/notes.py) | [`signed_and_unsigned.txt`](cloud/signed_and_unsigned.txt), [`routine.txt`](cloud/routine.txt) |
| Output validation | 8 | [`validation.py`](../app/validation.py), [`test_output.txt`](local/test_output.txt) | [`fm_trial.txt`](cloud/fm_trial.txt): 47 of 49 notes valid, two rejected |
| Sensitive data and PII | 8 | [`privacy.py`](../app/privacy.py), [`local_demo.txt`](local/local_demo.txt) | `identifiers_removed: 5` in [`signed_and_unsigned.txt`](cloud/signed_and_unsigned.txt); [`lambda_log.txt`](cloud/lambda_log.txt) holds no patient text |
| Output safety and guardrails | 8 | [`app.yaml`](../infra/app.yaml), [`local_demo.txt`](local/local_demo.txt) | [`prompt_injection.txt`](cloud/prompt_injection.txt) |
| Dependency failure handling | 6 | [`local_demo.txt`](local/local_demo.txt) | [`fm_outage.txt`](cloud/fm_outage.txt), [`after_outage.txt`](cloud/after_outage.txt), [`ml_endpoint_down.txt`](cloud/ml_endpoint_down.txt), [`both_dependencies_down.txt`](cloud/both_dependencies_down.txt) |
| Documentation and demonstration | 10 | [README](../README.md), [diagram](../docs/architecture.png) | **To add:** video link |

In `local_demo.txt` the ML model is real, but the Bedrock responses are simulated.
It shows how the application behaves, not that a foundation model was called.
