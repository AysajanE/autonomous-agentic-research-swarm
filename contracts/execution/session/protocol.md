## Workstream session protocol

Read `.swarm/session/resume.json` first if it exists. Do not redo its `steps_done`.
Read `brief.md` and `inputs.json` in that directory. Each input names an artifact id,
sha256 and local path. Keep all session exchange in `.swarm/session/`.

Append one JSON object and a newline at a time to `progress.jsonl`. Use `seq` starting
at 1 on each attempt, increasing by exactly one; `kind` is `note`, `step_done`,
`checkpoint`, `blocked` or `done`. Include string `step` and `summary`. Optional
`artifacts` is a list of objects with `artifact_id` and workspace-relative `path`.
Write a `checkpoint` whenever an evidence file is complete. Keep completed evidence
unchanged. The supervisor computes hashes; an agent-supplied hash has no authority.
End successful work with `done`. If unable to proceed, write `blocked` with one precise
`question` and stop. Never claim a step is finished without its evidence.

The tool or its wrapper may atomically write cumulative attempt usage to `usage.json`:
`input_tokens`, `output_tokens`, `total_tokens`, `cost_usd`, `resolved_model` and
`resolved_effort`. Any field may be absent. Report only what the tool actually reports.
