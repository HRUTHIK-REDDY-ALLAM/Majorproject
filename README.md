# Detective AI — Multi-Agent Forensic Reasoning System

> Upload CCTV footage of any length, ask anything about it, and get an investigation report in which every claim cites its evidence, every inference is marked as one, and the confidence is computed rather than guessed.

Detective AI takes the evidence of a case (camera footage, access-control logs, witness statements), works out what happened with a team of AI agents that argue with each other, and writes a report a person can check. It treats every conclusion as a hypothesis to be tested: alternatives are tracked and their rejection is recorded, a dedicated critic attacks the leading explanation, an auditor checks each claim against the evidence it cites, and anything that was inferred rather than seen is labelled.

Everything runs on a CPU and on free tiers (Groq's free API, a local SQLite file or a free Postgres database). No GPU is needed.

## What you can do with it

| | |
|---|---|
| **Upload a video** | Any length. It is scanned for activity on the CPU, the activity is cut into clips, and each clip is described by a vision model. Hours of empty footage cost nothing. |
| **Ask** | "What happened at 14:06?", "What did the person in the white top carry?", "Was anyone there in the first ten minutes?". Answers cite the clips they rest on; when the stored description does not say, the frames are looked at again with your question. |
| **Investigate** | Agents propose competing explanations, reconstruct movement, attack and defend the leading one, write a report and audit it. |
| **Read the report** | Bottom line, conclusion with computed confidence, findings, people seen, timeline, explanations considered and why each was rejected, objections left open, movement (seen and inferred), what is still not known, and the audit. Print it or save it as PDF. |
| **Ask "what if?"** | Click any piece of evidence the conclusion rests on: it is removed and every confidence is recomputed, showing whether the conclusion would change. |

## How a long video is processed

Cost grows with the amount of *activity*, not with the length of the recording.

```
video file ──► 1 SCAN ──► 2 EVENTS ──► 3 CLIPS ──► 4 VISION ──► 5 MEMORY ──► evidence
               CPU only    activity     one contact  one call     periods,     (clips,
               no API      grouped      sheet each   per clip     the account  people)
```

1. **Scan (CPU, no API calls).** Frames are sampled (2 a second by default) and compared with a learned background. An object detector runs only on the part of the picture that moved, plus an occasional check for someone standing still. A clock burned into the picture is recognised and ignored, so a ticking timestamp is not mistaken for activity. Frames are streamed: memory stays flat for any length.
2. **Events.** Movement closer together than a few seconds is one event; flicker with nobody in it is dropped.
3. **Clips.** Events are cut or packed so that each clip fills one *contact sheet*: 16 to 20 time-stamped frames laid out as a single 1344 x 896 image, zoomed in on where the movement was, with one un-zoomed frame for context.
4. **Vision.** Each sheet is described by the vision model as structured data: who is there (labelled P1, P2, ... by appearance and matched against people seen earlier in the recording), what each does, objects, vehicles, the moment of each event, and what is unclear. The model is told what the previous clip showed.
5. **Memory.** Clips are rolled up into period summaries that carry their "open threads" forward, and the periods into one account of the recording, which also reconciles the people ("the person in clips 3 and 9 is the same").

Times are real clock times when the start time is given at upload or can be read from the camera's on-screen clock. The clock is read on six frames spread over the recording (in one image, so at the cost of one call) and trusted only if the readings advance in step with the video: one frame out of step is taken for a misread digit, more than one means the file is a screen recording of a playback or was cut, and the clock is not used. Moments are then named by their position in the video.

**Why contact sheets.** Measured on Groq's free tier: an image costs a flat ~2,050 tokens against the rate limit whatever its size or content. One frame costs the same as twenty, so every call carries a full sheet. That allows two to three vision calls a minute and about 75 a day, each covering roughly 24 seconds of activity.

For a multi-hour file, process it where it is instead of uploading it. The results go into the same database:

```bash
python -m detective_ai.ingestion.video_pipeline path/to/recording.mp4 --case-id my-case --start-time 2026-11-09T08:00:00
```

## How an investigation runs

```
                 ┌──────────────────────────── Orchestrator ────────────────────────────┐
                 │  scores every hypothesis from its cited evidence, rejects the weak,   │
                 │  names the leader, decides who works next          (no model call)   │
                 └───┬───────────┬──────────┬───────────┬───────────┬──────────┬────────┘
                     ▼           ▼          ▼           ▼           ▼          ▼
               Investigator  Trajectory   Critic   Investigator  Reporter   Auditor ──► report
               hypotheses    seen vs      attacks  rebuts or     writes     checks
               + evidence    inferred     leader   concedes      the report every claim
```

Built on LangGraph. Every specialist hands back to the orchestrator.

| Agent | What it does |
|---|---|
| **Orchestrator** | The multi-hypothesis tracker. Computes each hypothesis's confidence, rejects those that fall below 15% (recording why), names the leader, and routes. Deterministic: it never asks a model. |
| **Investigator** | Reads the evidence and proposes competing hypotheses, each with the evidence for and against it. Never sets a confidence. |
| **Trajectory** | Lays each person's sightings end to end. In view of a camera is *observed*; everything between is *inferred*, with a confidence. Where the camera layout is known, a move through a blind spot gets the possible routes with a probability for each, and time the journey does not explain is reported as unaccounted for. |
| **Critic** | A separate role on a separate model. Attacks the leading hypothesis and gives a verdict on each alternative. |
| **Investigator (rebuttal)** | Must rebut each objection *with evidence* or concede it. A rebuttal that cites nothing does not count. It may also reject an explanation, giving the reason. If the leader changes as a result, the new leader faces the Critic too. |
| **Reporter** | Writes the readable parts of the report from what the investigation established. |
| **Auditor** | Checks every claim in the draft against the evidence it cites. Unsupported claims stay in the report, visibly flagged. |

**Confidence is computed, not asked for.** Each piece of evidence a hypothesis cites has a weight: how directly it bears on the hypothesis (strong 1.0, moderate 0.6, weak 0.3) times how reliable its source is (an access-log entry 0.95, a clip the vision model described 0.85, a clip only the motion detector saw 0.5, a witness as assessed).

```
balance    = weight for / (weight for + weight against)
certainty  = 1 - 1 / (1 + 0.45 x total weight)        more evidence, more certainty; never 100%
confidence = 0.5 + (balance - 0.5) x certainty  -  penalties
```

A hypothesis that cites nothing sits at 25%. Each objection the Investigator could not answer costs 15 points (critical), 7 (major) or 3 (minor). A conclusion below 60% is reported as **unconfirmed**. Because the number is a function of the cited evidence, "what if this evidence were false?" has a real answer: remove it and recompute.

## Asking questions

A question is answered in up to two steps.

1. **From what is written down.** The clips that match the question are retrieved (by meaning, by words, by a time such as "14:05", "3 pm", "ten minutes in", "the last minute", by a person label such as P2), each with the clip before and after it, together with a one-line index of *everything* in the recording, so nothing that happened is invisible. If the question names a time when nothing was recorded, the answer says so and names the activity before and after it.
2. **By looking.** If the answer is a visible detail the description does not state, the frames of that clip are shown to the vision model again together with the question.

## Measured results

Benchmark: synthetic scenarios, each with a ground-truth suspect path, camera blind spots and a planted false lead (`benchmarks/`). The evidence given to the system never includes the answers.

| Metric | Offline pipeline (10 scenarios) | Multi-agent pipeline (3 scenarios) |
|---|---|---|
| The conclusion is about the right person | 10 of 10 | 3 of 3 |
| Camera path reconstructed (IoU with the true path) | 1.000 | 1.000 |
| The planted false lead considered and not adopted | 10 of 10 | 3 of 3 |
| Expected Calibration Error | 0.168 | 0.382 |
| Mean time per scenario | 0.1 s | 246 s |

How to read the multi-agent column (one run, 12 November 2026, Critic on `openai/gpt-oss-20b`):

- Three scenarios are too few to draw conclusions from; the free tier's daily budget does not stretch to many more in one sitting.
- "The right person" is all the benchmark scores. In all three the system followed the right person through the building, blind spots included, but concluded that what they did was ordinary ("authorized employee using an alternate route"), because the synthetic evidence shows movements and badge entries and never the offence itself, and the agents are told not to conclude an offence that the evidence does not directly show.
- The calibration error is large because the system was *under*-confident: right about the person every time while reporting 54% to 71%. Its confidence is in the whole explanation, and each objection the Investigator could not answer lowered it.
- The time is two or three rounds of critique per scenario, most of it spent waiting for the per-minute token budget.

```bash
python -m benchmarks.runner --mode offline --count 10
python -m benchmarks.runner --mode llm --count 3      # needs GROQ_API_KEY
```

The whole path through the running app, real models, on a laptop CPU (12 November 2026). The recording is a 35-minute test file (640 x 480, 257 MB) with a clock burned into the picture and three visits to a patio:

| | |
|---|---|
| Upload to evidence ready | 4 min 40 s for the 35 minutes |
| Scan for activity (no API calls) | 23 to 32 s: 116 s of activity found, in 3 events, cut into 6 clips |
| On-screen clock | read on six frames, all agreeing: the start time came out exact, and the camera's name was read off the picture |
| Vision calls | 7 (the clock and 6 clips), at about two a minute |
| People | one person recognised as the same across all three visits, in a t-shirt and later a tank top; a passing motorcyclist kept apart as background |
| "What happened at 14:18?" | answered in 1 to 2 s, citing the two clips of that visit |
| "Was there any activity around 14:12?" | "no movement between 14:11:30 and 14:13:29" |
| "What is the person wearing on their feet, and what colour is the ground?" (not in any description) | the frames of that clip were looked at again: "dark shoes ... a mosaic of small grey tiles with a central circular design", in 6 s |
| Investigation (four hypotheses, one round of critique) | 129 s: "ordinary use, no tampering" at 77%, three alternatives rejected or not adopted with reasons, 15 claims audited and all supported |
| "What if the first clip were false?" | the conclusion stands, 78% to 75%; no model call |

A 58-second phone recording of a DVR playback, whose on-screen clock stalls at the start, took 86 s. Its clock was read and not trusted ("47 s of clock in 56 s of video"), so its moments are named by their position in the video.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows (source .venv/bin/activate on Unix)
pip install -e ".[dev]"

copy .env.example .env                  # then put your GROQ_API_KEY in it

pytest tests -q                         # over 500 tests, all offline, no API key needed
python -m uvicorn detective_ai.api.app:app --port 8000
```

Open **http://localhost:8000** for the app and **http://localhost:8000/api/docs** for the API.

If PostgreSQL is not running, storage falls back to SQLite at `data/detective_ai.db` on its own. Without a `GROQ_API_KEY`, videos are still scanned for movement (clips are marked "detector only") and the deterministic offline pipeline still runs; describing video, asking questions and investigating need the key.

Optional extras: `pip install -e ".[embeddings]"` adds matching by meaning (sentence-transformers); `".[cv]"` upgrades the bundled MobileNet-SSD detector to YOLOv8.

### Docker

```bash
docker compose up --build                           # app + pgvector Postgres; reads .env
docker compose --profile tracking up                # optional MLflow server on :5000
```

### Kubernetes

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/config.yaml        # set GROQ_API_KEY in the Secret first
kubectl apply -f k8s/postgres.yaml
kubectl apply -f k8s/app.yaml
```

The app runs as a single instance: video jobs, the kept footage and the pacing of API calls live inside the server process.

## Configuration

`.env.example` lists every setting with what it does. The ones that matter most:

| Setting | Default | |
|---|---|---|
| `GROQ_API_KEY` | | Free key from console.groq.com |
| `VISION_MODEL` | `qwen/qwen3.8-27b` | The only free-tier model that can look at images |
| `AGENT_MODEL` | `openai/gpt-oss-120b` | Investigator, rebuttal, report writer, questions |
| `CRITIC_MODEL` | `qwen/qwen3.8-27b` | A different model family, for an independent review |
| `VERIFIER_MODEL` | `openai/gpt-oss-20b` | The Auditor |
| `VIDEO_VISION_MAX_CALLS` | `30` | Vision calls per video (the upload form's quick / thorough use 12 / 60) |
| `CONFIDENCE_THRESHOLD` | `0.6` | Below this a conclusion is reported as unconfirmed |

Groq's free limits are per model (measured: 8,000 tokens a minute and about 200,000 a day each), so the jobs are spread over different models. Every call is paced to those limits, and a job whose model is out of budget passes to the next one automatically. The vision model is a text job's last resort, because its budget is what limits how much footage can be described.

One request can carry about 6,400 tokens of prompt on the free tier; a larger one is refused outright, however long it waits. So prompts are sized, not just built: the evidence digest is held to a token budget, the Reporter is given the evidence the investigation cited rather than the whole case, sections are shortened from the least important when a case is too big, and the audit is split over several requests when it has to be.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/ingest/video` | Upload a video (form fields: `file`, `camera_id`, `start_time`, `case_id`, `detail`); returns a job id |
| `GET /api/v1/ingest/video/jobs/{job_id}` | Progress of a video job |
| `POST /api/v1/ingest/logs` | Ingest access-control logs (JSON or CSV) |
| `POST /api/v1/ingest/statements` | Ingest a witness statement |
| `GET /api/v1/cases` | List cases |
| `GET /api/v1/cases/{case_id}/evidence` | Everything filed under a case: recordings, clips, people, logs, statements |
| `GET /api/v1/video/{video_id}/frame?t=&w=` | One frame of an ingested video, as a JPEG |
| `POST /api/v1/qa/{case_id}` | Ask a question (with the last few turns as `history`) |
| `POST /api/v1/investigate/` | Start the investigation |
| `GET /api/v1/investigate/{case_id}` | Its progress |
| `GET /api/v1/report/{case_id}` | The report |
| `POST /api/v1/counterfactual/` | "What if this evidence were false?" |
| `DELETE /api/v1/cases/{case_id}` | Delete a case with its evidence and footage |
| `GET /api/v1/system/status` | Which model does which job, and budget used |
| `GET /api/health` | Health probe |

### MCP tools

`python -m detective_ai.mcp` serves a case to any Model Context Protocol client: `list_cases`, `get_case_evidence`, `query_evidence`, `query_access_logs`, `ask_question`, `get_investigation_status`, `get_report`, `get_hypotheses`, `get_trajectory`, `what_if`.

## Project structure

```
src/detective_ai/
├── llm.py          # Gateway to the models: pacing, fallback between models, JSON repair
├── qa.py           # Answering questions, and looking at footage again
├── ingestion/      # video_scan (activity), video_understanding (vision), video_memory
│                   # (people, periods), video_pipeline (the whole thing), logs, statements
├── storage/        # Database (PostgreSQL + pgvector, SQLite fallback); case_context:
│                   # the evidence of a case as each stage is shown it, with references
├── agents/         # The LangGraph investigation: graph, six agents, their prompts
├── hypothesis/     # Confidence scoring, hypothesis tracker, counterfactuals
├── trajectory/     # Camera layout, Markov model, blind-spot gap filler
├── pipeline/       # Deterministic offline investigation (no API calls; CI baseline)
├── cv/             # Detectors (bundled MobileNet-SSD; optional YOLOv8)
├── mcp/            # Model Context Protocol server
└── api/            # FastAPI server and routes
frontend/           # The web app (plain HTML, CSS, JavaScript; served by the API)
benchmarks/         # Scenario generator, evaluator, runner
tests/              # Over 500 tests, all offline (the models are replaced by stand-ins)
k8s/                # Kubernetes manifests
```

## Limits worth knowing

- **A label is not an identity.** People are labelled P1, P2, ... from clothing and build as a vision model describes them. Nothing here recognises faces or names anyone, and two people dressed alike can be confused. The report says so.
- **Across cameras, people are matched from their descriptions** (appearance and whether the times allow it), by a model, and such a match is always marked uncertain. Trained re-identification is not part of the default install.
- **The camera layout** that makes blind-spot route inference possible is supplied by the benchmark's scenarios. For uploaded videos the layout is not known, so a move between two cameras is reported as "not seen, route unknown".
- **The vision model can be wrong**, and sees 16 to 20 frames of a clip, not the video. Small, dark or brief details can be missed; the description lists what was unclear, and the Auditor only checks that the report matches the descriptions, not that the descriptions match reality.
- **Free-tier budgets** bound how much footage can be described in a day (about 75 vision calls). When the budget runs out mid-video the remaining clips are kept as "detector only" and can be looked at later by asking about them.
- **One instance.** Job status is kept in memory and is lost on a restart (the stored evidence is not). On a host without a persistent disk, kept footage is lost on restart too: Ask and the report still work from the stored descriptions, but frames can no longer be shown.

## Data & ethics

The quantitative benchmark uses synthetic scenarios with constructed ground truth, which is what makes accuracy and calibration measurable. The video pipeline works on any footage: use it only on recordings you are entitled to analyse. Its reports describe what the evidence shows. They do not identify anyone, an observed action does not establish intent, and their conclusions are leads to be verified, not findings of fact.

## License

MIT
