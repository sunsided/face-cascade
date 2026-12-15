# face-cascade

Fast multi-view face detection in Rust, written from scratch: no OpenCV, no GPU, no
neural network runtime. It finds faces looking at the camera, turned halfway and in
profile, reports a confidence and an approximate yaw for each, and follows them between
frames with a Kalman filter. The same code runs natively and in the browser.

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
  track --> out[boxes, confidence, yaw]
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

## Workspace

| Crate | Contents |
| --- | --- |
| `crates/facecascade` | The detector and tracker library. Depends on `serde`, `postcard` and `minikalman` only. |
| `crates/train` | `fc-train`: data preparation, training, evaluation and a still-image test tool. |
| `crates/app` | The egui demo: camera selection, live overlay, settings. Native and WebAssembly. |
| `models/default.fcm` | The trained model the demo embeds. |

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

The native build uses [`nokhwa`](https://crates.io/crates/nokhwa) for the camera; on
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
fc-train train --data data --out models/default.fcm --stage-hit 0.99 --root-stages 2
fc-train eval --images WIDER_train/images
fc-train detect photo.jpg --out detections.png
```

`prepare` cuts 24x24 face patches per pose, aligned on the landmarks, and keeps every
tenth image for validation. `train` boosts the root and the three branches; each stage
mines new false positives from the training images with the cascade so far.

WIDER FACE is licensed for non-commercial research. A model trained on it inherits that
restriction; train on your own data before using a model commercially.
