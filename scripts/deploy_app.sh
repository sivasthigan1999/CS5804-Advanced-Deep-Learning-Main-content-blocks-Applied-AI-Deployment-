#!/usr/bin/env bash
# Package and deploy the Lambda function, guardrail and API.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ARTIFACT_BUCKET:?set ARTIFACT_BUCKET}" "${LAMBDA_ROLE_ARN:?set LAMBDA_ROLE_ARN}"

rm -rf build && mkdir -p build/lambda
cp app/*.py ml/features.py build/lambda/

aws cloudformation package --template-file infra/app.yaml \
  --s3-bucket "$ARTIFACT_BUCKET" --s3-prefix lambda --output-template-file build/app.yaml
aws cloudformation deploy --template-file build/app.yaml --stack-name cs5804-triage-app \
  --parameter-overrides LambdaRoleArn="$LAMBDA_ROLE_ARN" \
    FoundationModelProfile="${FM_MODEL_ID:-global.amazon.nova-2-lite-v1:0}" \
  --no-fail-on-empty-changeset
aws cloudformation describe-stacks --stack-name cs5804-triage-app \
  --query "Stacks[0].Outputs" --output table
