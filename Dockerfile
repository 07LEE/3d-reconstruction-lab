FROM condaforge/miniforge3@sha256:006e761a6dcdb6e19e885c54616cad054c960a1191ce92fdf6fbbb9b34e9a279

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc-12 g++-12 git libgl1 libegl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# No GPU is visible during the build
ENV FORCE_CUDA=1

# Environments first, so that a code change does not solve them again. The Anaconda "defaults" channel is left out.
COPY envs envs
RUN sed -i '/- defaults/d' envs/*.yml
RUN conda env create -f envs/3drc.yml && conda clean -afy
RUN conda env create -f envs/gs.yml && conda clean -afy
RUN conda env create -f envs/cuda132.yml && conda clean -afy

COPY requirements.txt ./
COPY configs configs
COPY scripts scripts
COPY patches patches
COPY third_party third_party
RUN ./scripts/00_setup_environment.sh && conda clean -afy && rm -rf /root/.cache

COPY . .
# SuGaR writes below its own repository; the container runs as the host user
RUN mkdir -p data outputs weights third_party/sugar/output && chmod 1777 third_party/sugar/output

ARG GIT_COMMIT=
ENV GIT_COMMIT=$GIT_COMMIT
ENTRYPOINT ["./scripts/run_3drc.sh"]
