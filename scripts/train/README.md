# Fine-tuning samples

`build_tool_sft.py` turns a folder of cases into training samples for a
tool-calling fine-tune. The cases use the eval's format, plus a `target`. Each
case runs through `evals.run` as `xlr model eval` runs it, and a recording
client stands in for the console, so a sample holds exactly what the harness
sends the model:

- the system prompt;
- the environment block;
- the tools that retrieval offered;
- the history and the request.

The case's target follows as the assistant turn. xllama's
`xllama-cli --render-train-samples` renders those samples through the model's
own chat template and tokenizer, for its host LoRA trainer (xllama #1173).

| Folder   | Holds                                                                                                                      |
| -------- | -------------------------------------------------------------------------------------------------------------------------- |
| `cases/` | The training cases: Italian tool requests after a greeting or without one, replies that need no tool, and English anchors. |

Their held-out half is the eval suite `it-tools`
(`src/xllama_remote/harness/evals/cases/it-tools/`):

- it shares no phrasing with `cases/`;
- one of its greetings never appears in training;
- `tests/test_train_scripts.py` checks that no training prompt is one an eval
  measures.

```bash
uv run python scripts/train/build_tool_sft.py --model lfm25-1.2b-instruct \
    --cases scripts/train/cases --out /tmp/it-tools-train.jsonl
```

It reads the model's profile from the console (`GET /v1/models`) and
generates nothing there.
