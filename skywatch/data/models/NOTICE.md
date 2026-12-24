# Third-party model

`face_detection_yunet_2023mar.onnx` is YuNet from the OpenCV model zoo
(https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
distributed under the MIT License. It is used only to detect faces so they can be
blurred; SKYWATCH performs no face recognition.

SHA-256: 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4

`yamnet_fp16.onnx` is YAMNet (Google, https://github.com/tensorflow/models/tree/master/research/audioset/yamnet),
distributed under the Apache License 2.0. Changed here: `tools/export_yamnet.py` converted the published
`yamnet.h5` to ONNX, folded batch norms into the convolutions and stored the weights as float16.

SHA-256: 74d939ff9cf36c748de904d6c2cd243ac7ce30f42b453677b973a32be7526b81

`audio_head.json` and `audio_bands.json` are small linear classifiers trained by `tools/train_audio.py`;
the recordings behind them are credited in `AUDIO_TRAINING_DATA.md`.
