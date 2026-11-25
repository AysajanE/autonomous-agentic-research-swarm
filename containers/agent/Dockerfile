FROM python:3.11-slim

ARG CODEX_VERSION
ARG CLAUDE_VERSION

RUN test -n "$CODEX_VERSION" && test -n "$CLAUDE_VERSION" \
    && apt-get update \
    && apt-get install -y --no-install-recommends git nodejs npm ca-certificates \
    && npm install -g "@openai/codex@${CODEX_VERSION}" "@anthropic-ai/claude-code@${CLAUDE_VERSION}" \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/* /root/.npm \
    && mkdir /opt/empty-home \
    && useradd --uid 10001 --create-home --skel /opt/empty-home --shell /bin/sh agent
COPY containers/egress/proxy.py /opt/egress/proxy.py
COPY containers/agent/canary.py /opt/agent-canary.py
RUN python3 -c 'import json,subprocess; tools={k:subprocess.check_output(v,text=True).strip() for k,v in {"python":["python3","--version"],"git":["git","--version"],"node":["node","--version"],"codex":["codex","--version"],"claude":["claude","--version"]}.items()}; open("/opt/agent-tools.json","w").write(json.dumps(tools))' \
    && test -z "$(ls -A /home/agent)"
ENV HOME=/home/agent
USER 10001:10001
WORKDIR /workspace
CMD ["python3", "--version"]
