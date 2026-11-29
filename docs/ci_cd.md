# CI/CD Automation

## 1. Purpose

GitHub Actions automates testing and Docker image publishing for the Financial Fraud Detection MLOps project.

The project uses two workflows:

- **Continuous Integration (CI):** Tests the project whenever code is pushed or a pull request is created.
- **Continuous Delivery (CD):** Builds and publishes the Docker image to GitHub Container Registry (GHCR) after a successful CI run on the configured feature branch.

## 2. Workflow Configuration

Location: `.github/workflows/`

| Workflow | File | Responsibility |
|---|---|---|
| CI | `ci.yml` | Install dependencies and execute automated tests |
| CD | `cd.yml` | Build and publish the Docker image |

## 3. Continuous Integration (CI)

The CI workflow is triggered by:

- Push events to `main` and `feature/**` branches.
- Pull requests targeting `main` and `feature/**` branches.

### CI Steps

1. Check out the GitHub repository.
2. Set up Python 3.11.
3. Install project dependencies from `requirements.txt`.
4. Execute automated tests using pytest.

Test command:

`python -m pytest -v`

### Latest Local Test Results

- Total tests: 70
- Passed: 70
- Failed: 0
- Warnings: 3

GitHub Actions CI completed successfully.

## 4. Continuous Delivery (CD)

The CD workflow runs after the CI workflow completes successfully, subject to the configured conditions.

### CD Conditions

- The CI workflow must succeed.
- The triggering event must be a push.
- The branch must be `feature/data-ingestion`.
- The commit must belong to the same repository.

### CD Steps

1. Check out the exact commit that passed CI.
2. Configure Docker Buildx.
3. Prepare the lowercase GHCR image name.
4. Authenticate with GitHub Container Registry using `GITHUB_TOKEN`.
5. Build the Docker image.
6. Publish the image to GHCR.

### Published Docker Image

Registry: GitHub Container Registry (GHCR)

Image:

`ghcr.io/swathimk2002/financial-fraud-mlops`

Published tags:

- `latest`
- Commit SHA

Docker build caching is enabled through GitHub Actions.

## 5. Security and Configuration

- GHCR authentication uses the GitHub-provided `GITHUB_TOKEN`.
- The CD workflow requests `packages: write` permission to publish images.
- AWS bucket and region variables are configured in the CI workflow.
- AWS credentials are not configured by these workflow files.

## 6. Current Deployment Scope

The CD workflow builds and publishes Docker images to GHCR.

It does not automatically deploy the application to a live server.

The application can be run separately using the project's Docker configuration.

## 7. Benefits

- Detects code errors early.
- Automatically tests changes.
- Publishes Docker images after successful CI.
- Keeps image versions identifiable using commit SHA tags.
- Improves project reliability and reproducibility.

## 8. Verification

The project CI workflow completed successfully, and the CD workflow successfully published the Docker image to GHCR.

The local automated test suite also completed with 70 passed tests and 3 dependency deprecation warnings.
