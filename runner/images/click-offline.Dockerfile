# Task image for live trials: the CooperBench Click image, offline pip, and the patch tool.
# Agent containers have no network, so `pip install -e .` needs Click's build backend on disk.
# Build from the repository root, once per task:
#   docker build -f runner/images/click-offline.Dockerfile --build-arg TASK=task2956 -t align-click2956:offline .
#   docker build -f runner/images/click-offline.Dockerfile --build-arg TASK=task2800 -t align-click2800:offline .
ARG TASK=task2956
FROM akhatua/cooperbench-pallets-click:${TASK}
RUN pip download --no-deps --dest /opt/align-wheels flit_core==3.12.0
ENV PIP_NO_INDEX=1 PIP_FIND_LINKS=/opt/align-wheels
COPY runner/apply_patch.py /usr/local/bin/apply_patch
RUN chmod 755 /usr/local/bin/apply_patch
