# Oncology symptom check-in triage

CS5804 Advanced Deep Learning, Applied AI Deployment assessment.

Patients having chemotherapy send symptom check-ins from home. This prototype helps the day-unit
nurse decide whom to call first:

- An **ML model** on a SageMaker endpoint predicts whether a check-in needs same-day review.
- A **foundation model** (Amazon Nova 2 Lite on Amazon Bedrock) drafts the handover note for the call.
- **Fixed red-flag rules** can raise the priority but never lower it. The foundation model has no
  influence on the priority, and a nurse confirms every result.

All data is synthetic. The rules, thresholds and model are illustrative, not clinically validated.

![Architecture](docs/architecture.png)

| Document | Content |
|---|---|
| [Proposal](docs/proposal.md) | One-paragraph proposal |
| [Technical decision note](docs/technical-decision-note.pdf) | One page: decisions, gate, safety, failures, rollback |
| [Evidence index](evidence/README.md) | Each marking criterion with its evidence |
| [Demo script](docs/demo-script.md) | Five-minute recording plan |

**Demo video:** [watch (2 min 17 s)](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/blob/main/evidence/demo.mp4) or
[download](https://github.com/sivasthigan1999/CS5804-Advanced-Deep-Learning-Main-content-blocks-Applied-AI-Deployment-/raw/main/evidence/demo.mp4). It shows the real output of commands run against the live
system on 31 December 2026, assembled with Claude Code and narrated by a computer-generated voice.

## Repository layout

| Path | Purpose |
|---|---|
| `ml/` | Data generator, preprocessing, training, evaluation, release gate, serving code |
| `ml/release_criteria.json` | The release criteria, used by both the pipeline and the local gate |
| `pipelines/` | SageMaker Pipeline definition and runner |
| `app/` | Lambda application: rules, redaction, Bedrock call, output validation, fallback |
| `infra/` | CloudFormation: `bootstrap.yaml` (roles, bucket, registry), `app.yaml` (guardrail, API) |
| `.github/workflows/` | 1 tests, 2 train and register, 3 deploy or roll back model, 4 deploy application |
| `scripts/` | Approve, deploy, verify, invoke, simulate an outage, capture evidence, clean up |

## Run locally (no AWS account needed)

Requires Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

pytest -q                        # 107 tests
python scripts/gate_demo.py      # one candidate passes the gate, one is rejected
python scripts/local_demo.py     # five request scenarios, Bedrock simulated
```

## Deploy to AWS

You need the AWS CLI, administrator access for step 1, and access to Amazon Nova 2 Lite in Amazon
Bedrock. The project was deployed in `ap-south-1`. Set a budget alert first.

**1. Create the roles, bucket and model registry (once)**

```bash
export AWS_REGION=ap-south-1 AWS_DEFAULT_REGION=ap-south-1

# Repositories created after 15 July 2026 have numeric IDs in their OIDC subject
SUBJECT=$(gh api repos/OWNER/REPO --jq '"repo:\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"')

aws cloudformation deploy --stack-name cs5804-triage-bootstrap \
  --template-file infra/bootstrap.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides GitHubSubjectPrefix="$SUBJECT"
aws cloudformation describe-stacks --stack-name cs5804-triage-bootstrap \
  --query "Stacks[0].Outputs" --output table
```

If the account already has the GitHub OIDC provider, add `CreateGitHubOidcProvider=false`.

**2. Configure GitHub.** Add these under *Settings > Secrets and variables > Actions*. None of them
is a credential, and no AWS key is stored in GitHub. The ones that contain the AWS account ID are
kept as secrets so that GitHub masks them in public workflow logs.

| Name | Kind | Value |
|---|---|---|
| `AWS_REGION` | variable | `ap-south-1` |
| `TRAINING_INSTANCE` | variable, optional | an instance type with training quota (default `ml.m5.large`) |
| `AWS_GITHUB_ROLE_ARN` | secret | output `GitHubRoleArn` |
| `SAGEMAKER_ROLE_ARN` | secret | output `SageMakerRoleArn` |
| `LAMBDA_ROLE_ARN` | secret | output `LambdaRoleArn` |
| `ARTIFACT_BUCKET` | secret | output `ArtifactBucket` |

Under *Settings > Environments*, create `production` and limit its deployment branches to `main`.
This matters: the AWS role trusts that environment, so other branches must not be able to use it.

**3. Train and register.** Run workflow **2 - Train and register model**. It ends with a model
version in the state `PendingManualApproval`. If a job fails with `ResourceLimitExceeded`, request
quota for that instance type or set `TRAINING_INSTANCE` to another one.

**4. Approve.** Only a person can do this; the CI role has no permission to approve.

```bash
python scripts/approve_model.py --version 1 --decision Approved --reason "Gate passed, report reviewed"
```

**5. Deploy the model, then the application.** Run workflow **3 - Deploy or roll back model** with
an empty version, then workflow **4 - Deploy application**.

**6. Call the API**

```bash
python scripts/invoke.py --unsigned-too            # 403 without a signature, 200 with one
python scripts/invoke.py --case prompt_injection   # guardrail blocks the message
python scripts/simulate_fm_outage.py on            # real Bedrock error, template note returned
python scripts/invoke.py
python scripts/simulate_fm_outage.py off
```

The serverless endpoint sleeps when idle. The first call after a pause can exceed the 8-second
limit and return `manual_review`; that is the intended safe result. Run
`python scripts/verify_deployment.py --version 1` first to wake it.

**7. Capture evidence, then clean up**

```bash
python scripts/capture_evidence.py
./scripts/cleanup.sh
```

## Roll back a model

Run workflow **3** with the older approved version number. It deploys that version and verifies it
by following the endpoint to its registry entry, checking the version label returned with each
prediction, and testing known cases. If verification fails, the workflow restores the
configuration that was live before.

## Known limits

- Nova is called through the global inference profile, the only one offered in `ap-south-1`, so
  requests can be processed in any AWS region. Real patient data would need a data residency review.
- Name detection covers English only. Mostly non-English messages are never sent to Bedrock; the
  nurse gets the template note.
- Output checks are patterns and exact comparisons. They catch a wrong number or priority, but not
  every wrong statement in words, which is why a nurse must confirm.
- The data comes from a formula written for this project, with a chosen noise level. The metrics
  show that the release process works, not how a model would perform on real patients.

## Reused code and contributions

- No code was copied from the workshop repository. The pipeline follows the standard AWS pattern of
  evaluate, condition and register, using the public SageMaker SDK.
- The code, documents and demo video were produced with Claude Code, an AI coding assistant.
- **Author's own contributions:** I approved model version 1 for release after reviewing its
  evaluation results, chose to switch the foundation model to Amazon Nova 2 Lite, and authorised the
  AWS deployment. Claude Code produced the code and documents.
