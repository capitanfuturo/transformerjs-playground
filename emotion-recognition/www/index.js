import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js";

const video = document.getElementById("webcam");
const canvas = document.getElementById("snapshot");
const context = canvas.getContext("2d");
const statusEl = document.getElementById("status");

let faceDetector, emotionClassifier;

// 1️⃣ Start camera
async function startCamera() {
  // Start webcam
  navigator.mediaDevices
    .getUserMedia({ video: true })
    .then((stream) => (video.srcObject = stream))
    .catch((err) => console.error("Webcam error:", err));
}

// 2️⃣ Load models
async function loadModels() {
  statusEl.textContent = "Loading models...";

  faceDetector = await pipeline("object-detection", "Xenova/detr-resnet-50");
  emotionClassifier = await pipeline(
    "image-classification",
    "onnx-community/vit-face-expression-ONNX"
  );
  statusEl.textContent = "✅ Models loaded!";
}

// 3️⃣ Analyze frame (every 2s)
async function analyzeFrame() {
  // Draw current video frame to canvas
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  // Run prediction
  const output = await emotionClassifier(canvas);
  statusEl.textContent = JSON.stringify(output[0], null, 2);
}

// 5️⃣ Initialize
(async () => {
  await startCamera();
  await loadModels();

  analyzeFrame(); // run once immediately
  setInterval(analyzeFrame, 2000); // repeat every 2s
})();
