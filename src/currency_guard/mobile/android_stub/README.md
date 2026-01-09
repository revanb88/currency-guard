# Android stub

TODO: Implement camera pipeline + on-device inference.

Suggested modules:
- `camera/`: CameraX frame capture, YUV → RGB conversion
- `preprocess/`: resize/normalize, ROI cropping, alignment
- `inference/`: TFLite/CoreML-equivalent (Android: TFLite + NNAPI delegate)
- `ui/`: realtime overlay and risk messaging

Data contract (from model):
- denom: Int
- denomConfidence: Float
- counterfeitRisk: Float

