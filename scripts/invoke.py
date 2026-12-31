"""Call the deployed API, first without and then with an IAM (SigV4) signature."""

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

SAMPLES = Path(__file__).with_name("sample_requests.json")


def post(url, body, headers):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


if __name__ == "__main__":
    samples = json.loads(SAMPLES.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", default="cs5804-triage-app")
    parser.add_argument("--case", choices=list(samples), default="normal")
    parser.add_argument("--unsigned-too", action="store_true")
    args = parser.parse_args()
    session = boto3.Session()
    stack = session.client("cloudformation").describe_stacks(StackName=args.stack)["Stacks"][0]
    url = next(o["OutputValue"] for o in stack["Outputs"] if o["OutputKey"] == "TriageUrl")
    if not url.startswith("https://"):
        raise SystemExit("refusing to send a request over plain HTTP")
    body = json.dumps(samples[args.case]).encode()
    headers = {"content-type": "application/json"}

    if args.unsigned_too:
        print("unsigned request ->", *post(url, body, headers))
    signed = AWSRequest(method="POST", url=url, data=body, headers=headers)
    credentials = session.get_credentials().get_frozen_credentials()
    SigV4Auth(credentials, "execute-api", session.region_name).add_auth(signed)
    status, result = post(url, body, dict(signed.headers))
    print("signed request ->", status)
    print(json.dumps(result, indent=2))
