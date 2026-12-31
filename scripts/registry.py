"""Model Registry lookups shared by the release scripts."""


def list_versions(client, group, status=None):
    query = {"ModelPackageGroupName": group, "SortBy": "CreationTime", "SortOrder": "Descending"}
    if status:
        query["ModelApprovalStatus"] = status
    pages = client.get_paginator("list_model_packages").paginate(**query)
    return [package for page in pages for package in page["ModelPackageSummaryList"]]


def package_by_version(client, group, version):
    for package in list_versions(client, group):
        if package["ModelPackageVersion"] == version:
            return client.describe_model_package(ModelPackageName=package["ModelPackageArn"])
    raise SystemExit(f"version {version} not found in {group}")


def resolve_approved(client, group, version=None):
    """The requested version, or the newest approved one. Never returns an unapproved model."""
    if version is None:
        approved = list_versions(client, group, "Approved")
        if not approved:
            raise SystemExit(f"no approved model version in {group}")
        version = max(package["ModelPackageVersion"] for package in approved)
    package = package_by_version(client, group, version)
    if package["ModelApprovalStatus"] != "Approved":
        raise SystemExit(f"version {version} is {package['ModelApprovalStatus']}, not Approved")
    return package


def live_version(client, endpoint):
    """Follow endpoint -> config -> model -> model package. Returns (version, config, arn)."""
    config_name = client.describe_endpoint(EndpointName=endpoint)["EndpointConfigName"]
    config = client.describe_endpoint_config(EndpointConfigName=config_name)
    model = client.describe_model(ModelName=config["ProductionVariants"][0]["ModelName"])
    container = model.get("PrimaryContainer") or model["Containers"][0]
    arn = container["ModelPackageName"]
    return int(arn.rsplit("/", 1)[1]), config_name, arn
