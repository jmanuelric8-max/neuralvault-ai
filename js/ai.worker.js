import { pipeline, env, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;

let detectorPromise = null;
let sentimentPromise = null;
let zeroShotPromise = null;

function makeProgressCallback() {
  return (info) => self.postMessage({ type: 'progress', info });
}

async function getDetector() {
  if (!detectorPromise) {
    detectorPromise = pipeline('object-detection', 'Xenova/yolos-tiny', {
      progress_callback: makeProgressCallback()
    });
  }
  return detectorPromise;
}

async function getSentimentPipe() {
  if (!sentimentPromise) {
    sentimentPromise = pipeline(
      'sentiment-analysis',
      'Xenova/distilbert-base-uncased-finetuned-sst-2-english',
      { progress_callback: makeProgressCallback() }
    );
  }
  return sentimentPromise;
}

async function getZeroShotPipe() {
  if (!zeroShotPromise) {
    zeroShotPromise = pipeline(
      'zero-shot-classification',
      'Xenova/nli-deberta-v3-xsmall',
      { progress_callback: makeProgressCallback() }
    );
  }
  return zeroShotPromise;
}

self.addEventListener('message', async (event) => {
  const { id, type, payload } = event.data;

  try {
    if (type === 'detect-objects') {
      self.postMessage({ type: 'status', text: 'Cargando YOLOS-Tiny ONNX...' });
      const detector = await getDetector();

      self.postMessage({ type: 'status', text: 'Analizando imagen en local...' });
      const t0 = performance.now();

      const rawImage = new RawImage(
        new Uint8ClampedArray(payload.rgba),
        payload.width,
        payload.height,
        4
      );

      const detections = await detector(rawImage, { threshold: 0.15 });
      const elapsedMs = Math.round(performance.now() - t0);

      self.postMessage({ type: 'vision-result', id, detections, elapsedMs });
      return;
    }

    if (type === 'analyze-text') {
      self.postMessage({ type: 'status', text: 'Cargando modelos NLP (SST-2 + DeBERTa)...' });
      const sentimentPipe = await getSentimentPipe();
      const zeroShotPipe = await getZeroShotPipe();

      self.postMessage({ type: 'status', text: 'Ejecutando inferencia NLP local...' });
      const t0 = performance.now();

      const sentimentOut = await sentimentPipe(payload.text);
      const zeroShotOut = await zeroShotPipe(payload.text, payload.labels, {
        multi_label: Boolean(payload.multiLabel)
      });

      const elapsedMs = Math.round(performance.now() - t0);

      const zs = Array.isArray(zeroShotOut) ? zeroShotOut[0] : zeroShotOut;
      const zeroShot = (zs.labels || []).map((label, idx) => ({
        label,
        score: zs.scores[idx]
      }));

      self.postMessage({
        type: 'nlp-result',
        id,
        sentiment: Array.isArray(sentimentOut) ? sentimentOut[0] : sentimentOut,
        zeroShot,
        elapsedMs
      });
    }
  } catch (error) {
    self.postMessage({
      type: 'error',
      id,
      message: error?.message || 'Error ejecutando el modelo neuronal.'
    });
  }
});