FROM pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime

ARG AI_TOOLKIT_COMMIT=012d09f68c139275d40f347c97ecabcd4770ce6d

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git curl libgl1 libglib2.0-0 build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone https://github.com/ostris/ai-toolkit.git /app/ai-toolkit \
    && cd /app/ai-toolkit \
    && git checkout "$AI_TOOLKIT_COMMIT"
WORKDIR /app/ai-toolkit
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# One or more switchable dataset profiles are baked into the image by
# scripts/dataset_tool.py prepare-build.  DATASET_PROFILE selects among them
# at container start; selected-profile.txt is the default.
COPY datasets/ /app/datasets/
COPY manifests/ /app/manifests/
COPY selected-profile.txt /app/selected-profile.txt
COPY config.template.yml /app/config.template.yml
COPY render_config.py /app/render_config.py
COPY server.py /app/server.py
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 3000
CMD ["/app/entrypoint.sh"]
