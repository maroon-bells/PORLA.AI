# PorlaAI

porlaai.uz

Detects visible acne on a face photograph and reports how much and where.
MediaPipe locates and frames the face, a YOLO11m trained on ACNE04 finds the lesions.

Not a medical device. It reports what is visible, never a diagnosis.

## Requirements

- Python 3.10
- NVIDIA GPU only for training. Inference runs on CPU; one `/report` takes about a
  second on a laptop.
- Roughly 3 GB of disk for dependencies

## Setup

Everything runs inside a virtual environment. Never install into the system
Python: another project upgrading torch will silently break this one.

### WSL or Linux

    make venv
    make models

`make venv` creates `.venv` and installs pinned dependencies, roughly 3 GB
because of torch and the CUDA libraries. Every `make` target uses `.venv`
automatically, so there is nothing to activate.

### Windows, native

A virtual environment is not portable between WSL and Windows: the binaries
differ. Build a separate one.

    py -m venv .venv-win
    .venv-win\Scripts\python -m pip install --upgrade pip
    .venv-win\Scripts\python -m pip install -r requirements.txt
    .venv-win\Scripts\python scripts\fetch_models.py

Then run commands directly, since the Makefile assumes the WSL path:

    .venv-win\Scripts\python scripts\check_gpu.py
    set PYTHONPATH=. && .venv-win\Scripts\python demo\app.py

`make models` downloads the face landmarker and test assets, verifying each by
SHA-256. It does **not** download the trained detector.

### The trained detector

Detector weights are deliberately not in git, alongside every dataset and photograph.
Obtain them separately. `make api` uses the first one present:

    models/acne04_yolo.pt   YOLO11m on ACNE04-v2, 41 MB, with acne04_yolo.json beside it
    models/head_a.pt        the earlier YOLO11n, 5.4 MB

The checksum and measurements of `acne04_yolo.pt` are in `docs/AI.md`. Without either
file the API raises `FileNotFoundError` on first use. Everything else, including the
quality gate and zone detection, works without them.

## Commands

| Command | What it does |
|---------|--------------|
| `make venv` | Create `.venv` and install dependencies |
| `make test` | Run the suite |
| `make lint` | Run ruff |
| `make gpu` | Verify the GPU is usable for training |
| `make models` | Fetch and verify model assets |
| `make demo` | Photo and live camera in one app, localhost:7860 |
| `make share` | The demo through a public tunnel. See the warning below |
| `make api` | HTTP API, localhost:8000, docs at /docs |
| `make app` | API plus the report interface at localhost:8000/app/ |
| `make benchmark` | The accuracy and consistency table, see below |
| `make tunnel` | Public Cloudflare tunnel to a running demo |

`make app` and `make benchmark` use `models/acne04_yolo.pt` when it is present, at the
confidence chosen in `models/acne04_yolo.json`; otherwise `head_a.pt`; otherwise
`models/standin.pt`. The stand-in is an older thirteen-class acne detector; every report
it produces says so (`model.standin: true`) and the interface shows a banner. Its numbers
are not the product's numbers.

Run demos from a browser on the host machine. Under WSL the camera belongs to
the Windows browser, so open the localhost link there.

## API

    POST /analyse    one image                ->  verdict
    POST /pose       one image + step          ->  angles, mesh, prompt
    POST /scan       up to 5 images            ->  merged verdict
    POST /report     up to 5 images + answers  ->  everything the report screen shows
    GET  /health     model status

`/report` adds visible-skin indices, an overall figure, ranked concerns, zone outlines
and a routine with products chosen from `recommend/catalog.json`. Its contract is in
`docs/REPORT_API.md`.

Accepted:

    {
      "accepted": true,
      "severity": "few",
      "total": 13,
      "dominant_zone": "chin",
      "zones": {"chin": 10, "cheek_left": 2, "forehead": 1},
      "confidence": 0.31,
      "boxes": [{"label": "acne", "confidence": 0.42, "xyxy": [678, 1548, 696, 1564]}]
    }

Refused:

    {"accepted": false, "reason": "too_dark", ...}

The API returns codes, never sentences. The client owns all user-facing text.

- Reasons: `no_face`, `multiple_faces`, `face_too_small`, `head_turned`,
  `too_dark`, `too_bright`, `too_blurry`
- Severity: `clear`, `very_few`, `few`, `moderate`, `many`
- Zones: `forehead`, `nose`, `cheek_right`, `cheek_left`, `perioral`, `chin`

Cheeks are named for the subject's anatomy, so `cheek_right` appears on the left
of the image.

Box coordinates are pixels in the original image. Each box carries the `zone` it
falls in.

### Guided capture

`POST /pose` drives the live loop. Send a frame and the current step; it returns
yaw, pitch, roll, the 478 mesh points for the overlay, the Uzbek prompt, and
whether the pose satisfies the step.

    front  To'g'ri qarang      right  O'ngga buring       left  Chapga buring
    up     Yuqoriga qarang     down   Pastga qarang

Positive yaw is a turn toward the subject's own right in an unmirrored feed. A
mirrored preview reverses what the user sees, so the client decides which prompt
a sign maps to. The pitch sign is unverified; see `docs/PROGRESS.md`.

`POST /scan` takes the captured frames and merges them. Per zone it keeps the
highest count across angles rather than summing, because the same lesion seen
from two angles cannot be matched without 3D. Surfaces visible only when turned
are therefore added, and nothing is double counted.

## Security

CORS is restricted to an explicit allowlist, never `*`. The default covers common
local development ports. Set the real origin in production:

    CORS_ORIGINS=https://porlaai.uz make api

Rate limits are per client address, per minute:

    /pose              600    the guided capture loop runs at about 5 fps
    /analyse, /scan     30    each call runs the detector

Uploads are capped at 12 MB and 40 megapixels, and anything that does not decode
as an image is refused with 415.

There is no authentication yet. Do not expose this to the internet without a
reverse proxy providing TLS, and add authentication before any real user data
passes through it.

## Load

Measured on 8 cores, 1923x2560 photographs, `/analyse`, with the earlier YOLO11n
detector. YOLO11m is slower; these figures have not been re-measured.

| Concurrent | 1 worker | 4 workers, threads capped |
|-----------|----------|---------------------------|
| 20 | 37 req/s, p95 665 ms | 92 req/s, p95 270 ms |
| 50 | 42 req/s, p95 1463 ms | 89 req/s, p95 739 ms |
| 100 | 49 req/s, p95 2546 ms | 93 req/s, p95 1272 ms |

No request failed at any level; excess load queues rather than erroring.

`make api` runs four workers with `OMP_NUM_THREADS=2`. Both halves matter. torch
and ONNX each default to using every core, so four workers without the cap gives
32 threads on 8 cores and throughput falls below a single worker. Override with
`WORKERS=` and `THREADS=`, keeping their product near the core count.

Rate limits are also configurable: `ANALYSE_LIMIT` and `POSE_LIMIT`, per client
per minute.

### More than one machine

Rate limiting is in-memory by default, which is per process. Two machines would
give each client two independent budgets and neither would see the other. Set a
shared store before adding a second machine:

    REDIS_URL=redis://localhost:6379/0 make api

The interface is unchanged; only the backend differs. Nothing else in the system
holds state, so machines are otherwise interchangeable behind a load balancer.

## Measuring it

`make benchmark` prints one table. Two kinds of row are never mixed:

- **accuracy** compares the system with labels a person made: ACNE04 severity grades set
  by dermatologists (Hayashi, the same bands the API reports), annotated lesion counts,
  and mAP on a held-out detection split. The target is 90% exact grade agreement.
- **consistency** checks the system against itself on photographs it altered: the same
  face re-captured with small changes, spots painted in, degraded photos refused. It can
  expose a fault; it can never show the system is right.

Current result on ACNE04 fold 0 (292 test photographs): the severity grader reaches about
85% exact grade (84.9-85.6% depending on the ensemble) and 99.7% within one grade. Counting
the lesion detector's boxes gives 54.1% (46.6% for the old detector at its best
confidence); its test mAP50 is 0.526 on 238 photographs with boxes, against 0.043. The 90% target is not met, and accuracy on frontal
selfies is unmeasured; see `docs/AI.md`.

Training the grader needs a CUDA or Apple GPU:

    python -m scripts.train_grader --fold 0 --epochs 30 --batch 32 --seed 1 --out e5.pt
    python -m scripts.eval_grader e1.pt e5.pt e6.pt e7.pt

The weights go in `models/` with a `grader.json` listing them and the validation-chosen
blend. Without them `/report` falls back to the detector's count.

Rows without data say `no data`. Data goes under `data/`, which is gitignored:
`data/acne04/images/` (see `docs/DATASETS.md`), a YOLO split with `data.yaml`, and
`data/selfies/` for consented real photographs used only for testing.

## Privacy

Photographs are processed in memory and never written to disk. Uploads are held in
memory rather than spooled to a temporary file, and the request body is capped before
parsing. Nothing is
uploaded, no third-party inference service is used, and no identity is computed:
the system detects that a face is present, never who it belongs to.

`make share` is the exception. It routes images through Gradio's servers and
exists for demonstration only. Never point it at a real user's photograph.

## Documentation

Everything else is in `docs/`. Start with `docs/PROJECT.md`, which lists each document
and what it covers.

## Licence note

ACNE04 is academic use only. Roboflow dataset terms are per dataset. Verify
before any commercial use; see `docs/DATASETS.md`.
