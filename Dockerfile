FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.13-slim
RUN useradd --uid 10001 --create-home enclave
COPY --from=build /install /usr/local
# The two small search models are part of the image, so a site needs no internet to run.
ENV ENCLAVE_MODEL_CACHE=/models
RUN python -c "from enclave.embed import CrossEncoder, FastEmbedder as F; F(cache='/models'); CrossEncoder(cache='/models')" && chmod -R a+rX /models
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
USER 10001
EXPOSE 8000 9000
ENTRYPOINT ["enclave"]
CMD ["serve", "--host", "0.0.0.0"]
