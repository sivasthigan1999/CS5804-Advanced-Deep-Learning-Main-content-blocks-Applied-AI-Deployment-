#!/usr/bin/env bash
# Delete everything this project created in AWS. Capture evidence and record the demo first.
set -euo pipefail
NAME=oncology-triage
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGION=${AWS_REGION:-$(aws configure get region)}
export AWS_REGION="$REGION"
BUCKET="cs5804-triage-$ACCOUNT-$REGION"

echo "This deletes the cs5804-triage stacks, the $NAME endpoint, models, registry versions,"
echo "pipeline and bucket $BUCKET in account $ACCOUNT ($REGION)."
read -r -p "Type delete to continue: " answer
[[ "$answer" == "delete" ]] || { echo "cancelled"; exit 1; }

aws cloudformation delete-stack --stack-name cs5804-triage-app
aws cloudformation wait stack-delete-complete --stack-name cs5804-triage-app

aws sagemaker delete-endpoint --endpoint-name "$NAME" || true
for config in $(aws sagemaker list-endpoint-configs --name-contains "$NAME-v" --query "EndpointConfigs[].EndpointConfigName" --output text); do
  aws sagemaker delete-endpoint-config --endpoint-config-name "$config"
done
for model in $(aws sagemaker list-models --name-contains "$NAME-v" --query "Models[].ModelName" --output text); do
  aws sagemaker delete-model --model-name "$model"
done
for package in $(aws sagemaker list-model-packages --model-package-group-name "$NAME" --query "ModelPackageSummaryList[].ModelPackageArn" --output text); do
  aws sagemaker delete-model-package --model-package-name "$package"
done
aws sagemaker delete-pipeline --pipeline-name "$NAME" || true

# The bucket is versioned, so old versions and delete markers must go as well.
python3 - "$BUCKET" <<'PY'
import sys
import boto3
boto3.resource("s3").Bucket(sys.argv[1]).object_versions.delete()
PY
aws cloudformation delete-stack --stack-name cs5804-triage-bootstrap
aws cloudformation wait stack-delete-complete --stack-name cs5804-triage-bootstrap
echo "Done. SageMaker job history and /aws/sagemaker log groups remain; they can be deleted in the console."
