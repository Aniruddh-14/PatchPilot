# Minimal hardened sandbox image for running untrusted repository tests.
# SECURITY NOTE: Do not weaken non-root user, permissions, or network isolation
# assumptions without explicit user approval.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

# Install only pytest and minimal git tooling for clean diff/test execution.
RUN pip install --no-cache-dir pytest==8.3.5

# Create unprivileged user (UID/GID 1000) so container processes never run as root.
RUN groupadd --gid 1000 sandbox \
    && useradd --uid 1000 --gid 1000 --create-home --home-dir /tmp --shell /bin/sh sandbox \
    && mkdir -p /workspace \
    && chown 1000:1000 /workspace

WORKDIR /workspace
USER 1000:1000

# Default entrypoint runs pytest; sandbox.py overrides command explicitly per call.
CMD ["pytest", "-q"]
