# Minimal, non-root runtime image for the OpenSpecializer control plane.
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY openspecializer ./openspecializer
RUN pip install --no-cache-dir build && python -m build --wheel --outdir /dist

FROM python:3.13-slim
RUN useradd --create-home --uid 10001 specializer
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl
USER specializer
WORKDIR /work
# The auditor key is mounted read-only at runtime; the engine refuses to start without it.
ENV OPENSPECIALIZER_AUDITOR_KEY_PATH=/run/secrets/auditor_key.pem
ENTRYPOINT ["openspecializer"]
CMD ["--help"]
