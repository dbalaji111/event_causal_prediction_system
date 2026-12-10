# Gold Event Risk Terminal: live server

A single web service that serves the dashboard and analyses any pasted gold headline live. The headline is embedded with
the same model as the article corpus (`all-MiniLM-L6-v2`). The service then retrieves matured historical precedents from
the full event history, runs the KDE posterior at 7, 15 and 30 days, and scores the result.

```
Dockerfile              (repo root)  image: install, download the model, build the data, run the server
.dockerignore           (repo root)  keeps the image to what the server needs
deploy/build.py         build step:  event memory, precomputed feed, KDE results, dashboard data, 3D map
deploy/server.py        FastAPI app: the page, /api/analyze, /api/health
deploy/test_server.py   tests (run after build.py; the model is replaced by stand-ins)
deploy/test_live.py     live terminal tests (Refinitiv replaced by a fake source)
deploy/data/            optional real price files (see below)
```

## Deploy on Railway

1. In Railway: **New Project → Deploy from GitHub repo** → choose `event_causal_prediction_system`.
2. In the service's **Settings → Source**, set the branch to the one containing this folder.
3. Railway finds the `Dockerfile` at the repo root and builds it. The first build takes several minutes, because it
   installs PyTorch, downloads the model and builds the data. Railway sets `PORT`; the server listens on it.
4. **Settings → Networking → Generate Domain** gives you the public address.
5. Optional: **Settings → Deploy → Healthcheck Path** = `/api/health`. The server answers it once the model and event
   history are loaded, so traffic only switches to a new deploy when it is ready.

Railway's settings pages change; if a name above differs, the setting is in the service's Settings tab.

## Use real prices

Without a price file, prices come from an illustrative approximation, and the page says so in a banner. To use real data,
add these files before deploying:

- `deploy/data/gold_prices.csv`: columns `Date`, `XAUUSD`, optional `GC_M1`, `GC_M2` (daily, at least one year).
- `deploy/data/gvz.csv` (optional): columns `Date` as MM/DD/YYYY and `Price`.

The repo is public. Committing licensed price data to it publishes that data, so either make the repo private (Railway
deploys private repos) or check that your data licence allows it.

## Settings (Railway → Variables)

| Variable | Default | Meaning |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | 20 | analyses allowed per visitor IP per minute |
| `MAX_CONCURRENT_ANALYSES` | 2 | analyses run at the same time; extra requests wait up to 30 s |
| `TORCH_THREADS` | 2 | CPU threads for the embedding model |

## AI synthesis on your own machine (the MSI)

The "Generate AI synthesis" panel is written by an LLM on your own computer. The page sends the analysis numbers, the
server writes the prompt (`synthesis.py`), and the note streams back as it is written. Visitors cannot send their own
prompts, each visitor gets 3 notes a minute, and the machine writes one note at a time.

**Worker mode (recommended).** The MSI runs `synth_worker.py`, which connects *out* to the server, so there is no port to
open and no tunnel, and it works on any Wi-Fi. If the MSI sleeps or loses the network, the panel says it is offline and
the worker reconnects by itself.

1. Make a token, once: `python -c "import secrets; print(secrets.token_urlsafe(32))"`
2. Railway → Variables: `SYNTH_WORKER_TOKEN=<token>` (the service redeploys).
3. On the MSI: install [Ollama](https://ollama.com), then `ollama pull qwen2.5:7b-instruct` (or the model you use).
4. Copy `deploy/synth_worker.py`, `deploy/llm_stream.py` and `deploy/start_synth_worker.bat` into one folder on the MSI.
   Python 3.8+ is the only requirement.
5. Windows: run `setx SYNTH_WORKER_TOKEN "<token>"` once in a command prompt, open a new one, then double-click
   `start_synth_worker.bat`. It checks the setup, then runs and restarts itself if it stops.
   macOS/Linux: `SYNTH_WORKER_TOKEN=<token> python3 synth_worker.py --server https://terminal.brahmanda.com.au --model qwen2.5:7b-instruct`

`python synth_worker.py --check` tests Ollama and the server login and says what to fix. To keep the model in memory
between notes (no one-minute load the first time), set `OLLAMA_KEEP_ALIVE=24h` on the MSI. Set Windows power options so
the MSI does not sleep while it is plugged in.

**Try prompts and models first.** `prompt_lab.py` runs the same prompt on your machine without the terminal: it takes
a real event from the dashboard snapshot, builds exactly the input the live page sends, and reports speed and any
numbers the model made up. Run it on the MSI from the repo's `deploy/` folder:

```
python prompt_lab.py --list fed                                    # find events
python prompt_lab.py --event 12 --show-prompt                      # one event, see the prompt
python prompt_lab.py --random 3 --model qwen2.5:7b-instruct,qwen3:8b --save compare.md   # compare models
python prompt_lab.py --event 12 --template my_prompt.txt           # your own wording ({facts} = the numbers)
```

The live prompt is in `synth_prompt.py`; change it there and the terminal uses the new wording after a redeploy.

**Chat ("💬 Ask AI", bottom right of the terminal).** Ask anything about the analysis on screen. The AI gets the results
as JSON (the event, its score breakdown, the forecast cone, the top analogues, the posterior panel and the backtest)
plus a field guide (`synth_prompt.CHAT_SYSTEM`), and answers from your MSI. "Show the JSON the AI sees" lists exactly
what it was given; click any field to have it explained. Each visitor can ask 8 questions a minute (`SYNTH_CHAT_PER_MINUTE`);
`SYNTH_CHAT=0` turns chat off.

**Fine-tuning from the chat.** Under each answer: 👍 keeps it as a good example, 👎 marks it wrong, ✎ Improve lets you
write the answer it should have given. These are saved in `DATA_DIR/chat_feedback.jsonl` (set `DATA_DIR=/data` with a
Railway volume, or they are lost on redeploy). Only answers the server itself produced can be rated, so nobody can
upload made-up conversations, but corrections are whatever was typed: read them before training.

```
curl -H "Authorization: Bearer <SYNTH_ADMIN_TOKEN or SYNTH_WORKER_TOKEN>" \
     "https://terminal.brahmanda.com.au/api/chat/dataset?kind=sft" -o chat_sft.jsonl     # or kind=dpo / raw
python finetune_chat.py --data chat_sft.jsonl --base Qwen/Qwen2.5-7B-Instruct --out runs/chat_v1
```

`finetune_chat.py` trains a LoRA adapter on the answers only (not the instructions or the JSON), reports validation
loss before and after, and prints the commands to load the result into Ollama. Compare it with the current model in
`prompt_lab.py` before switching the worker's `SYNTH_MODEL` to it. A few dozen good corrections improve tone and field
explanations; fine-tuning does not teach the model new market facts.

**Your own model (e.g. a fine-tuned Qwen) for one task.** Load it into Ollama on the MSI (`ollama create
brahmanda-causal -f Modelfile`), then set it per task in `start_synth_worker.bat`: `SYNTH_NOTE_MODEL=brahmanda-causal`
for the analyst note, `SYNTH_CHAT_MODEL` for the chat; empty means `SYNTH_MODEL`. Same on the command line:
`python synth_worker.py --model qwen2.5:7b-instruct --note-model brahmanda-causal`. `--check` tests every model, and
the terminal shows which model wrote each note and chat answer. In direct mode the server variables are the same names.
Compare first: `python prompt_lab.py --random 5 --model brahmanda-causal,qwen2.5:7b-instruct`.

**Direct mode.** If the MSI already has an address the server can reach (a Cloudflare Tunnel or Tailscale Funnel), set
`SYNTH_URL` instead and the server calls it itself. Never expose Ollama to the internet without a token in front of it.

| Variable | Default | Meaning |
|---|---|---|
| `SYNTH_WORKER_TOKEN` | – | turns on worker mode; the MSI uses the same value |
| `SYNTH_URL` | – | direct mode: base URL of the LLM server |
| `SYNTH_API` | `ollama` | direct mode: `ollama`, or `openai` for LM Studio, llama.cpp, vLLM |
| `SYNTH_MODEL` | `qwen2.5:7b-instruct` | direct mode: the model name |
| `SYNTH_NOTE_MODEL` / `SYNTH_CHAT_MODEL` | `SYNTH_MODEL` | direct mode: a different model for the note / the chat |
| `SYNTH_TOKEN` | – | direct mode: sent as `Authorization: Bearer` |
| `SYNTH_TIMEOUT` | 180 | seconds to wait for the first words (model loading) |
| `SYNTH_MAX_TOKENS` | 700 | length limit of a note |
| `SYNTH_PER_MINUTE` | 3 | notes per visitor per minute |
| `SYNTH_CHAT_PER_MINUTE` | 8 | chat questions per visitor per minute |
| `SYNTH_CHAT` | 1 | `0` turns the chat off |
| `SYNTH_NUM_CTX` | 8192 | Ollama context window (the chat's results JSON needs more than Ollama's default) |
| `SYNTH_ADMIN_TOKEN` | the worker token | needed to download the feedback dataset |
| `DATA_DIR` | deploy/runtime | where chat feedback is stored; use a Railway volume (`/data`) |

`/api/health` and `/api/synthesis/status` show whether the MSI is online and which model it runs.

## API

`POST /api/analyze` with `{"headline": "...", "date": "YYYY-MM-DD"}`; `date` is optional and defaults to today.
It returns the analogues, the forecast for each horizon, the score, and a `live` block. `live.price_context` is `false`
when the price file does not cover the event date; similarity still works, but the price-shape and price-level parts of
the weighting are neutral. Interactive API docs are at `/api/docs`.

A precedent only counts once its whole 30-day outcome window had closed before the event being analysed
(`analogue_maturity_days` in `/api/health`), so no result uses returns that overlap the event itself.

## Live terminal with Refinitiv (`/live`)

A second dashboard at `/live` shows Refinitiv gold news as it arrives, scores every headline in the background, and
lets you choose **which time series the KDE is measured on** (any instrument you have stored, such as `XAU=`,
`GCc1`, `LCOc1` or `CLc1`) and **which horizons** (1 to 90 days). Changing either recomputes the outcome
distribution, the forecast table and each precedent's outcome on that series.

```
deploy/feeds/refinitiv.py    Refinitiv / LSEG Data Library adapter: headlines and daily history
deploy/feeds/store.py        SQLite store: series values and the news feed with each headline's score
deploy/feeds/pipeline.py     pull loop shared by the collector and the server
deploy/feeds/collector.py    runs next to Refinitiv and pushes to the server
deploy/live_routes.py        /live page, /api/live/* (viewer login), /api/ingest/* (collector token)
deploy/live_dashboard.html   the live dashboard
```

**Licence first.** Refinitiv content cannot normally be shown to other people under a standard Workspace licence.
That is why `/live` requires a login and is never public. Check your licence before giving anyone else access.

### Where the data comes from

Most university access is **Workspace on a desktop**, which only works on that computer. So the usual setup is:

1. On the computer with Workspace: `pip install -r deploy/feeds/requirements-collector.txt`.
2. In Workspace, open **App Key Generator** and create a key.
3. Test the connection without sending anything:
   `REFINITIV_APP_KEY=... python deploy/feeds/collector.py --check --rics "XAU=,LCOc1"`
4. Run it (keep it running while Workspace is open):
   ```
   REFINITIV_APP_KEY=... INGEST_TOKEN=... python deploy/feeds/collector.py \
       --server https://terminal.brahmanda.com.au \
       --rics "XAU=,GCc1,LCOc1,CLc1" --names "XAU=:Gold spot,GCc1:Gold future,LCOc1:Brent,CLc1:WTI" \
       --query "Topic:GOL AND Language:LEN"
   ```
   The first run sends each series' history from 1999. After that it checks news every minute and prices every hour,
   and remembers where it got to in `collector_state.json`.

If your licence includes **Data Platform** access (a cloud login), the server can pull by itself instead: set
`SERVER_REFINITIV=1`, `REFINITIV_MODE=platform`, `REFINITIV_APP_KEY`, `REFINITIV_USERNAME`, `REFINITIV_PASSWORD`,
`SERIES_RICS` and `NEWS_QUERIES`, and `INSTALL_REFINITIV=1` so the image includes the library.

The news query and the instrument codes (RICs) above are starting points: confirm them in Workspace for your entitlements.

### Railway variables for the live terminal

| Variable | Example | Meaning |
|---|---|---|
| `LIVE_USERNAME`, `LIVE_PASSWORD` | your choice | login for `/live`; without them `/live` stays off |
| `INGEST_TOKEN` | a long random string | the collector's key; the same value goes in the collector's `INGEST_TOKEN` |
| `DEFAULT_SERIES` | `XAU=` | series used to score the feed; default is the built-in gold series |
| `DATA_DIR` | `/data` | where the feed and series are stored. Add a Railway **Volume** mounted at `/data`, or the data is lost on each redeploy. If the volume is not writable, also set `RAILWAY_RUN_UID=0` |

Server-side Refinitiv only: `SERVER_REFINITIV`, `REFINITIV_MODE`, `REFINITIV_APP_KEY`, `REFINITIV_USERNAME`,
`REFINITIV_PASSWORD`, `NEWS_QUERIES` (several separated by `|`), `SERIES_RICS` (comma-separated),
`NEWS_POLL_SECONDS` (60), `SERIES_POLL_SECONDS` (3600), `INSTALL_REFINITIV=1`.

### How the KDE uses the chosen series

The precedents are found the same way whatever series you choose: by the meaning of the headline in the gold event
memory. Each precedent's path and outcome are then measured on the chosen series, and the KDE is built from those
outcomes. A precedent only counts once its longest outcome window has closed before the event, and an event whose
own window has not finished shows no realised outcome.

## Run locally

```
docker build -t gold-terminal .
docker run -p 8000:8000 gold-terminal        # then open http://localhost:8000
```
