# NeuralVault — Zero-Egress In-Browser AI Studio

**NeuralVault** is a 100% client-side AI studio powered by **Transformers.js v3** and **ONNX Runtime** inside a dedicated **Web Worker**. It performs object detection, sentiment analysis, and zero-shot text classification directly inside the user's browser—with zero backend servers, zero API keys, and zero data leaving the device.

**Live Demo:** [https://jmanuelric8-max.github.io/neuralvault-ai/](https://jmanuelric8-max.github.io/neuralvault-ai/)

## Engineering Highlights

- **Dedicated Web Worker Inference (`js/ai.worker.js`):** Isolates ONNX model loading and tensor computation from the main UI thread so animations and interactions stay responsive.
- **Computer Vision (`Xenova/yolos-tiny`):** Drag-and-drop image object detection rendered with bounding boxes and instant client-side confidence threshold filtering.
- **Zero-Shot NLP & Sentiment (`Xenova/nli-deberta-v3-xsmall` + `DistilBERT SST-2`):** Classify arbitrary text into user-invented categories on the fly without retraining.
- **Offline Cache Inspector:** Uses the Browser Cache Storage API and `navigator.storage.estimate()` to track cached model weights and confirm offline readiness.
- **Zero-Egress Privacy:** All images and text remain strictly inside local browser memory.

## Project Structure

```text
neuralvault-ai/
├── index.html
├── README.md
├── css/
│   └── styles.css
└── js/
    ├── ai.worker.js
    └── app.js