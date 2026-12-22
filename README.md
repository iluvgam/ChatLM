<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/chatlm-logo-white.png">
    <img alt="ChatLM" src="branding/chatlm-logo.png" width="420">
  </picture>
</p>

**ChatLM** ("chat language model") is a compact AI assistant in the spirit of ChatGPT: a 362M-parameter
open model ([SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)) fine-tuned
to have its own name and personality, follow instructions, answer in clean Markdown, admit what it does not
know, and refuse clearly harmful requests. It trains in one Kaggle session (budget: under 9 hours) and ships
with a ChatGPT-style web app and an installable Windows app.

```
SmolLM2-360M-Instruct ──SFT──> polite, capable ChatLM ──DPO──> ChatLM (final)
   (generic chatbot)      2 stages, one Kaggle session, sized automatically to the time budget
```

## Quick start

### 1. Train it on Kaggle (about 9 hours, mostly unattended)

1. Sign in to Kaggle and verify your phone (*Settings → Phone Verification*). That unlocks GPUs and internet.
2. **Create → Notebook → Import Notebook** and upload [`kaggle/ChatLM-Kaggle-Train.ipynb`](kaggle/ChatLM-Kaggle-Train.ipynb).
3. In *Session options*: choose **GPU T4 x2** and switch **Internet** on.
4. *(Optional)* **Add-ons → Secrets → Add secret** named `HF_TOKEN` with a Hugging Face *write* token, and set
   `HF_REPO_ID = "your-username/chatlm-360m"` in the notebook to publish the model to the Hub.
5. **Run → Save and Run All (Commit)**. The finished model appears under the notebook's *Output* tab.

### 2. Chat with it on your own machine

Download the output folder and put the model at `models/chatlm-360m/`, or simply drop the `Q8_0` GGUF file into
`models/` (the app runs it through llama.cpp, which is faster on a CPU and needs the `llama-cpp-python` package).
The trained model, `chatlm-360m-persona-Q8_0.gguf`, is also attached to the GitHub release. Then run:

| Windows | macOS / Linux |
|---|---|
| `app\run.bat` | `app/run.sh` |

The first run creates a local Python environment (a few minutes); afterwards it opens
[http://127.0.0.1:8000](http://127.0.0.1:8000). Without a trained model the app runs the base model as a
preview and labels it "base model preview".

### 3. Use it anywhere else

The output is a normal `transformers` model with the ChatLM chat template and sampling defaults baked in:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/chatlm-360m")
model = AutoModelForCausalLM.from_pretrained("models/chatlm-360m")
msgs = [{"role": "user", "content": "Give me three tips for better sleep."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**enc, max_new_tokens=256)
print(tok.decode(out[0, enc["input_ids"].shape[-1]:], skip_special_tokens=True))
```

A `Q8_0` GGUF is exported alongside it for llama.cpp, Ollama and LM Studio (roughly 3-5x faster than
`transformers` on a CPU).

## What's in the box

| Path | Contents |
|---|---|
| `chatlm/` | Brand constants, the ChatLM chat template and default system prompt (shared by training and the app) |
| `training/` | The pipeline: config, session clock, data, SFT, DPO, evaluation, release packaging, orchestrator |
| `kaggle/` | The self-contained notebook (generated from the code above by `kaggle/build_notebook.py`) and CLI push metadata |
| `app/` | The web app: FastAPI streaming server and a single-page ChatGPT-style UI |
| `logo/` | Logo sources, SVG and PNG assets, and the generator |
| `tests/` | `smoke_test.py`, an end-to-end run on a tiny model, and `two_process_test.py`, the SFT and DPO stages run with two processes |

## How the training works

`training/pipeline.py` runs six stages and plans each one against a **session clock**. Kaggle saves nothing if
a notebook hits its time limit, so the default budget is 5h30m (the whole run ends under 6 hours), every stage knows its deadline, and a kernel
restart inside the same session resumes after the stages that already finished.

1. **Calibrate.** In a process of its own, times a few throwaway steps in several micro-batch sizes and picks
   the fastest one that leaves ample room in GPU memory. Nothing about T4s is assumed: the same code adapts to
   any GPU count and precision.
2. **Prepare data.** The mix is sized to the measured throughput (tokens per second × time left), tokenised
   with the ChatLM template, and packed into 2048-token blocks.
3. **SFT.** Full fine-tuning; loss on assistant answers only. A short timed probe sets the step count so the
   cosine schedule always completes before the deadline.
4. **DPO.** Preference tuning on ArmoRM-ranked answers for a more polished, helpful style.
5. **Evaluate.** Base model vs ChatLM on the same prompts: 13 side-by-side sample answers (`samples.md`) and an
   IFEval-style instruction-following check with mechanically verified constraints.
6. **Package.** Release folder with model card, optional uploads to the Hugging Face Hub and a Kaggle dataset,
   and a GGUF export.

Stages 4 to 6 are optional: if one fails, the run logs it and still delivers a working model. If SFT or DPO runs
out of GPU memory, the pipeline runs it again with a smaller batch, and an SFT that gets interrupted continues
from its last checkpoint (one is written about every 30 minutes).

### What makes it "good"

- **Identity.** The chat template carries a ChatGPT-like system prompt ("be accurate, admit uncertainty, follow
  the requested format, be concise, refuse harm"), and thousands of generated conversations teach the model that it is
  ChatLM, who made it, what it can and cannot do, and that it is not ChatGPT.
- **Instruction following.** Smol-Magpie-Ultra, Tulu-3 instruction-following personas and Smol-Constraints.
- **Honesty.** coconot plus generated "I don't know" conversations about made-up people, places and events.
- **Safety.** NVIDIA's Nemotron safety set (refusals *and* anti-over-refusal examples) plus coconot.
- **Breadth.** Everyday chat, rewriting, summarizing, grade-school math (Orca-Math), code and small talk.
- **Polish.** DPO, plus greedy-checked defaults (temperature 0.6, top-p 0.9, repetition penalty 1.1).

| Source | Share | License |
|---|---|---|
| smol-magpie-ultra (SmolTalk) | 36% | Apache-2.0 |
| ultrachat_200k | 11% | MIT |
| orca-math-word-problems | 8% | MIT |
| smol-summarize | 6% | Apache-2.0 |
| self-oss-instruct | 6% | Apache-2.0 |
| smol-constraints | 5% | Apache-2.0 |
| smol-rewrite, systemchats-30k, openhermes-100k | 4% each | Apache-2.0 |
| tulu-3-sft-personas-instruction-following | 4% | ODC-BY |
| Nemotron-SFT-Safety-v2 | 3% | CC-BY-4.0 |
| explore-instruct-rewriting | 2% | Apache-2.0 |
| coconot | 1.5% | Ai2 ImpACT Low-Risk |
| generated identity + honesty conversations | 1.5% | this project |
| everyday-conversations | 1% | Apache-2.0 |

Re-weight with `mix_overrides={"math": 0.12, ...}` in the notebook's `USER_CONFIG`. Every other knob is a field
of `training/config.py`.

## The web app

`app/server.py` serves a single-page ChatGPT-style interface: a sidebar with your conversations (searchable,
renameable, deleted with two clicks), streaming answers, Markdown with syntax-highlighted code blocks, stop,
regenerate and editing a sent message, a response-style picker under the model name (Precise, Balanced, Creative), and
keyboard shortcuts (`Enter` send, `Shift+Enter` newline, `Ctrl+K` new chat, `Ctrl+,` settings, `Esc` stop). Settings
has five sections: General (theme, accent color, text size, chat width, send key, speed readout), Responses (style,
plus temperature, top-p, repetition penalty and length under Advanced), Instructions, Data (export, import, reset,
delete all) and About. Each chat in the sidebar has a "..." menu (a long press on a touch screen) to rename or delete
it. Conversations stay in the browser's local storage; nothing leaves the machine.

```
python app/server.py --model models/chatlm-360m --port 8000 --no-browser
```

API: `GET /api/meta` describes the model; `POST /api/chat` streams server-sent events.

**Images.** Attach up to 4 images per message (the image button, paste, or drag and drop). ChatLM itself only reads
text, so a small vision model (`HuggingFaceTB/SmolVLM-500M-Instruct`, `app/vision.py`) looks at each image and
ChatLM answers from what it saw; "What ChatLM saw" under the message shows that text. On a CPU a new image takes
about 20-30 s the first time (it is cached after that), and a question right after an image lets the vision model
look again (about 7 s). The vision model can misread small details. `--no-vision` turns it off, and
`--vision-model` picks another one.

The app loads either kind of model: a transformers folder or a `.gguf` file. Given both in `models/`, it takes the
folder on a machine with a GPU and the `.gguf` file otherwise (when `llama-cpp-python` is installed).

## The Windows app

`ChatLM-Setup.exe` (attached to the GitHub release, or built into `dist\` with the command below) installs ChatLM
as a normal Windows program: no Python, no server to start, no internet. It installs for the current user (no admin rights) into `%LOCALAPPDATA%\Programs\ChatLM`, with a Start menu entry,
an optional desktop shortcut and an uninstaller. "Chat only" skips image understanding and saves about 1 GB.
Chats are kept in `%LOCALAPPDATA%\ChatLM` and survive updates and uninstalling.

`ChatLM.exe` (`app/desktop.py`) runs the model inside the program and shows the chat in its own window
(Microsoft Edge WebView2, part of Windows 11 and recent Windows 10). The chat API listens only on
`127.0.0.1:47823`, and only while the window is open. To rebuild the app and the installer (needs Inno Setup 6):

```
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

`python app/desktop.py` opens the same window from the source tree.

## What to expect

ChatLM is a 360M-parameter model. It answers everyday questions, writes and edits short text, handles simple
code and grade-school math, and keeps its persona straight. It can be confidently wrong, loses the thread in
long or complex reasoning, and is strongest in English. Its instruction following after training is reported
in `eval_report.json`; treat that, not this README, as the source of truth for how good your run turned out.

SmolLM has no ~500M-parameter model: 360M is the closest, and the next size up is 1.7B. To start from a
different model set `BASE_MODEL` in the notebook (it needs ChatML-style `<|im_start|>` tokens, as in SmolLM2
and Qwen2.5), e.g. `Qwen/Qwen2.5-0.5B-Instruct`.

## Testing

`python tests/smoke_test.py` runs the whole pipeline on CPU in about five minutes with a 5M-parameter model,
using only data that needs no download (the two generated sources, one small cached dataset and a synthetic
preference set). It checks every stage end to end: data preparation, SFT, DPO, evaluation, packaging and GGUF
export. `python tests/two_process_test.py` then runs the SFT and DPO stages with two processes at once, as on a
two-GPU machine: a stop at the time limit, continuing after an interruption, and a GPU memory failure being
reported and retried.

Three things cannot be tested without Kaggle, so the first real run is the test for them: the full-size datasets
on a fast connection, fp16 training on two T4s, and the uploads. The pipeline is built so that none of those can
lose a run: a failing data source is skipped and logged, and DPO, evaluation, uploads and GGUF are optional
stages that report and move on.

## Troubleshooting

| Symptom | Fix |
|---|---|
| No GPU option in Session options | Phone verification is pending; also check the weekly GPU quota (30 h, resets Friday/Saturday midnight UTC) |
| `HF_TOKEN` warning, no upload | The secret is missing or attached without *Import* enabled; the model is still saved in the notebook output |
| Out of memory during training | The pipeline notices and runs the stage again with a smaller batch (it says so in the log). To rule it out from the start, set `sft_micro_batch=2` and `sft_checkpointing=True` in `USER_CONFIG` |
| A data source is `SKIPPED` | Its download failed; the run continues with the rest. Re-run to retry |
| Session died mid-run | Start a new one and run the notebook again; in the same VM it resumes after the stages that finished and SFT continues from its last checkpoint, otherwise it starts over |
| `run.bat` setup fails | Install Python 3.10+ from python.org with "Add to PATH" checked, then run it again |

## Licences

Code and logo: Apache-2.0 (see [`LICENSE`](LICENSE)). Base model: Apache-2.0. Datasets keep their own licences
(table above; note that the Tulu and coconot sets use ODC-BY and Ai2 ImpACT terms). The wordmark is set in Inter (SIL Open Font License).
