# iOS stub

TODO: Implement AVFoundation capture + on-device inference.

Suggested modules:
- `Capture/`: frame capture, pixel buffer handling
- `Preprocess/`: resize/normalize, ROI cropping, alignment
- `Inference/`: CoreML model execution (+ optional Metal acceleration)
- `UI/`: realtime overlay and risk messaging

Data contract (from model):
- denom: Int
- denomConfidence: Double
- counterfeitRisk: Double

