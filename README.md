# face-cascade

Fast multi-view face detection in Rust, written from scratch: no OpenCV, no GPU, no
neural network runtime. It finds faces looking at the camera, turned halfway and in
profile, estimates yaw, pitch, roll and five landmarks for each, and follows them between
frames, also when the head is tilted. The same code runs natively and in the browser.

```mermaid
flowchart LR
  frame[gray frame] --> pyr[image pyramid]
  pyr --> int[integral images: gray + gradient channels]
  int --> root[root cascade: any face?]
  root --> f[frontal]
  root --> h[half profile, both sides]
  root --> p[profile, both sides]
  f & h & p --> nms[cluster and merge]
  nms --> track[Kalman tracker]
  track --> pose[pose estimator: angles, landmarks, exact box]
  pose --> out[steady boxes, confidence, head pose]
```

## How it works

The detector follows the Viola-Jones recipe that OpenCV's Haar cascades use (integral
images, rectangle features, a boosted rejection cascade), with these changes:

- **Channel features.** Rectangle sums are taken over the gray image and over seven
  gradient channels (magnitude and six orientations). Plain intensity Haar features
  needed about five times as many features per stage on the training data.
- **Look-up-table weak learners.** Each weak learner bins one feature value into 16
  bins and votes per bin (Real AdaBoost), instead of a single threshold.
- **Soft cascade.** The score accumulates over the whole cascade and every weak learner
  has its own rejection threshold. Most windows stop after a few features, and the
  survivors carry a score that is calibrated to a confidence in 0..1.
- **Pose branches.** A root cascade trained on all poses feeds three branches (frontal,
  half profile, profile). Each branch continues from the root's score. Left-facing
  heads are found by running the right-facing branches with mirrored features, so they
  cost no extra model size or training data.
- **Yaw estimate.** Overlapping hits of different branches are merged; the yaw is the
  confidence-weighted mean of the branch angles (-72, -40, 0, 40, 72 degrees).
- **Tracking.** `facecascade::track::Tracker` keeps one constant-velocity Kalman filter
  per face ([`minikalman`](https://crates.io/crates/minikalman)) and searches only
  around the predictions. A full-frame scan runs every few frames to pick up new faces.
- **Tilted heads.** The cascades only know upright faces, so the tracker turns each search
  region upright by the head's roll. Every other full scan is upright, the rest take turns
  through ±30 and ±60 degrees.
- **Integer window scan.** Scanning the windows uses only integer arithmetic: 32-bit
  adds, multiplies and shifts per weak learner, plus one 64-bit square root and division
  per window. This is a first step toward microcontrollers without a floating-point unit;
  the pyramid, the confidence calibration and the tracker still use floats. The float
  model is quantized when it is loaded: rectangle weights become exact integer
  fractions, each window's contrast normalization comes from its exact integer variance,
  and scores are fixed point with 13 fraction bits. The trainer bins, votes and sets its
  thresholds on the same integer scores, so a model behaves in the detector as it did in
  training. On held-out WIDER FACE images it finds the same faces as the float reference
  it replaced, give or take one face per column of the `eval` table.
- **Head pose.** A small fully connected network (`facecascade::pose`, evaluated with a few
  lines of plain Rust) reads angles, landmarks and the exact box off the 24x24 patch. On
  larger faces the pupils are then located in the full image and set the roll. Angles are
  learned from landmarks, not from measured 3D poses, and describe the head, not the gaze.
- **Steady boxes.** Each face is aligned with its image in the previous frame to a fraction
  of a pixel; the estimator only corrects the slow drift.

## Workspace

| Crate | Contents |
| --- | --- |
| `crates/facecascade` | The detector and tracker library. Depends on `serde`, `postcard` and `minikalman` only. |
| `crates/train` | `fc-train`: data preparation, training, evaluation and a still-image test tool. |
| `crates/app` | The egui demo: camera selection, live overlay, settings. Native and WebAssembly. |
| `models/` | The trained models the demo embeds: faces, eyes and head pose. |

## Using the library

```rust
use facecascade::{Detector, GrayImage, Model, Params};

let model = Model::from_bytes(&std::fs::read("models/default.fcm")?)?;
let mut detector = Detector::new(model);
let frame = GrayImage::from_rgba(width, height, &rgba)?;

for face in detector.detect(&frame, &Params::default()) {
    println!("{:?} yaw {:+.0} confidence {:.2}", face.view, face.yaw_deg, face.confidence);
}
```

For video, hand the detector to a `Tracker` and call `tracker.step(&mut detector, &frame,
&params, dt)` once per frame.

## Running the demo

```sh
cargo run --release -p facecascade-app          # native window
cd crates/app && trunk serve --release          # browser, http://127.0.0.1:8080
```

The native build uses `Video4Linux` or, elsewhere, [`nokhwa`](https://crates.io/crates/nokhwa) for the camera; on
Linux it needs `libclang` and the V4L2 headers at build time. The browser build uses
`getUserMedia`. In both, an image file dropped onto the window is searched as a still.

Pushing to `main` builds the browser demo and deploys it to GitHub Pages
(`.github/workflows/pages.yml`). Pages must be enabled for the repository with
"GitHub Actions" as the source.

## Training

Training needs [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) (training images and the
`wider_face_split` annotations) and the five-point landmark annotations from the
RetinaFace project (`label.txt`). The landmarks provide the pose label: the sideways
offset of the nose from the eye-mouth axis grows with yaw.

```sh
fc-train prepare --images WIDER_train/images --labels label.txt \
    --attributes wider_face_split/wider_face_train_bbx_gt.txt --out data
fc-train train --data data --out models/default.fcm --stage-hit 0.99 --stage-fpr 0.4 \
    --root-fpr 0.05 --root-stages 2
fc-train eval --images WIDER_train/images
fc-train compare --images WIDER_train/images
fc-train detect photo.jpg --out detections.png
```

`prepare` cuts 24x24 face patches per pose, aligned on the landmarks, and keeps every
tenth image for validation. `train` boosts the root and the three branches; each stage
mines new false positives from the training images with the cascade so far.

Part of the patches and scenes go through a simulation of cheap cameras in bad light (side
light, gamma, under-exposure, noise, JPEG), faces looking up or down get extra copies, and
tilted faces are turned upright. `eval --degrade` measures a model under the same
conditions. `compare` runs every window through the integer scan and the float
reference and reports how often they disagree. The bundled `default.fcm` was still trained without all this.

The head pose estimator is trained straight from the images:

```sh
fc-train train-pose --images WIDER_train/images --labels label.txt \
    --attributes wider_face_split/wider_face_train_bbx_gt.txt --out models/pose.fcm
```

The eye locator is a second, single cascade. `prepare-eyes` cuts eye patches (mirrored so
that every eye looks like the image-left one) and uses the rest of each face as
background; `train --single` trains it without root and branches:

```sh
fc-train prepare-eyes --images WIDER_train/images --labels label.txt \
    --attributes wider_face_split/wider_face_train_bbx_gt.txt --out data-eyes
fc-train train --single --data data-eyes --out models/eyes.fcm --stage-hit 0.99 \
    --stage-fpr 0.4 --max-stages 9 --target-fpr 2e-4
```

The demo searches each face for its eyes, draws them and weighs the face's confidence by how many eyes it finds where the pose says they
should be. Camera frames wider than the chosen working width (960 px by default) are
shrunk before detection, which keeps large sensors as fast as small ones.

### Current model

On 300 held-out WIDER images, faces from 48 px:

| min confidence | recall | frontal | half profile | profile | false positives / image |
|---|---|---|---|---|---|
| 0.0 | 0.85 | 0.89 | 0.81 | 0.80 | 1.03 |
| 0.5 | 0.79 | 0.84 | 0.76 | 0.68 | 0.28 |
| 0.8 | 0.73 | 0.78 | 0.68 | 0.65 | 0.06 |
| 0.95 | 0.61 | 0.69 | 0.53 | 0.46 | 0.01 |

The eye locator puts 95 % of its eyes within 0.3 eye distances of the landmark on faces
the detector finds, and both eyes on 90 % of them.

WIDER FACE is licensed for non-commercial research. A model trained on it inherits that
restriction; train on your own data before using a model commercially.
