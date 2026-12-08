# PorlaAI

A computer-vision pipeline that reads a face photo and reports what is visibly happening
on the skin. Submitted for the President's Award: research and demonstration, not a
commercial product.

1. **Region detection** - forehead, cheeks, nose, chin/jawline, perioral area
2. **Head A, discrete lesions** - acne, blackheads, dark spots. Boxes and counts.
3. **Head B, diffuse conditions** - dryness, irritation. Severity over a region.

Heads run in parallel, not as a cascade. Region detection uses pretrained landmarks and
needs no training data. The heads need labeled data, and that is the real work.

The system will be tested live, on a stranger's face, in a room with fluorescent
lighting. Every decision serves that moment.

Plan and acceptance gates: `docs/PHASES.md`

Not a medical device. Never diagnoses disease. Never predicts allergic reactions.
Reports only what is visible in the image, with a confidence level.

## Working Agreement

Mandatory every session.

1. Never write code without asking permission first. Explain what and why before writing.
2. After writing code, explain it, then ask permission before the next function or file.
3. State which file you are starting with before touching it.
4. Clean, fast, understandable. No unnecessary comments. No emojis. No bloat.
5. Shorter and cleaner beats longer. Every line earns its place.
6. Top priority: privacy and security.
7. Check your own code after writing. Alert on concerns.
8. Never skip or forget these rules.

Full rules, engineering preferences, and the review protocol: `docs/RULES.md`
Current phase and status: `docs/PROGRESS.md`

## Non-Negotiables

- A face photo is biometric data. Opt-in, encrypted at rest, deletable on request.
- Never output "safe", "healthy", or a diagnosis. Describe what is visible, nothing more.
- Every output carries a confidence level and the reason behind it.
- A low-quality photo is rejected, not guessed at. Bad input produces no verdict.
- Model weights and datasets never enter git. They are tracked by version and checksum.
- Object storage is S3-compatible but never AWS S3. Use DO Spaces, R2, B2, or MinIO.
- Measure accuracy across skin tones separately. An aggregate number hides bias.

## Standing Decisions

- **Region detection is MediaPipe, not YOLO.** MediaPipe gives exact face-part contours
  with no training data. YOLO would mean weeks of annotation to build a worse, box-shaped
  version of a solved problem. YOLO belongs in Head A, where the targets are custom.
- **Heads run in parallel, not as a cascade.** Discrete lesions and diffuse conditions are
  different problems. Dryness cannot be boxed. A cascade compounds errors; parallel heads
  fail independently.
- **Licensing is unconstrained while this stays research.** Non-commercial datasets and
  AGPL-3.0 Ultralytics YOLO are all acceptable. If the project ever turns commercial, this
  reverses: re-verify every dataset licence and switch to YOLOX or RF-DETR (Apache-2.0).
- **Training data is Roboflow facial-skin plus ACNE04-v2 to start.** Adding datasets
  before a measurement asks for them adds noise, not signal. See `docs/DATASETS.md`.
