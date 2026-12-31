"""Point the deployed function at a model it may not call ("on"), then restore it ("off").

This causes a real AccessDenied or validation error from Bedrock, with no test switch in the app.
"""

import argparse

import boto3

FUNCTION = "cs5804-triage"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", choices=["on", "off"])
    parser.add_argument("--model", default="global.anthropic.claude-opus-5-5", help="used by 'off'")
    args = parser.parse_args()
    client = boto3.client("lambda")
    config = client.get_function_configuration(FunctionName=FUNCTION)
    variables = config["Environment"]["Variables"]
    broken = "global.anthropic.simulated-outage"
    variables["FM_MODEL_ID"] = broken if args.state == "on" else args.model
    client.update_function_configuration(
        FunctionName=FUNCTION, Environment={"Variables": variables}
    )
    client.get_waiter("function_updated_v2").wait(FunctionName=FUNCTION)
    print("FM_MODEL_ID =", variables["FM_MODEL_ID"])
