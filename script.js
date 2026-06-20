let model;
let classNames = [];

const MODEL_URL = "./tfjs_model/model.json";
const CLASS_NAMES_URL = "./tfjs_model/class_names.json";

async function loadClassNames() {
  const response = await fetch(CLASS_NAMES_URL, { cache: "no-store" });
  if (!response.ok) {
    throw new Error("class_names.json tidak ditemukan.");
  }
  classNames = await response.json();
  console.log("Class names:", classNames);
}

async function loadModel() {
  const resultEl = document.getElementById("result");
  const confidenceEl = document.getElementById("confidence");
  const predictButton = document.getElementById("predictButton");

  resultEl.innerText = "Model sedang dimuat...";
  confidenceEl.innerText = "Mohon tunggu hingga model siap digunakan.";
  predictButton.disabled = true;

  try {
    await loadClassNames();
    model = await tf.loadGraphModel(MODEL_URL);

    resultEl.innerText = "Model siap digunakan.";
    confidenceEl.innerText = "Unggah gambar buah, lalu klik tombol cek.";
    predictButton.disabled = false;
  } catch (error) {
    console.error("Model load error:", error);
    resultEl.innerText = "Model gagal dimuat.";
    confidenceEl.innerText = error.message;
  }
}

function showPreview(file) {
  const preview = document.getElementById("previewImage");
  const resultEl = document.getElementById("result");
  const confidenceEl = document.getElementById("confidence");

  if (!file) return;

  preview.src = URL.createObjectURL(file);
  preview.style.display = "block";

  resultEl.innerText = "Gambar berhasil diunggah.";
  confidenceEl.innerText = model ? "Klik tombol cek untuk melihat hasil." : "Menunggu model selesai dimuat.";
}

document.getElementById("imageUpload").addEventListener("change", (event) => {
  showPreview(event.target.files[0]);
});

const dropArea = document.getElementById("dropArea");

dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropArea.classList.add("dragover");
});

dropArea.addEventListener("dragleave", () => {
  dropArea.classList.remove("dragover");
});

dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragover");

  const file = event.dataTransfer.files[0];

  if (file) {
    document.getElementById("imageUpload").files = event.dataTransfer.files;
    showPreview(file);
  }
});

async function predictImage() {
  const image = document.getElementById("previewImage");
  const resultEl = document.getElementById("result");
  const confidenceEl = document.getElementById("confidence");

  if (!model) {
    resultEl.innerText = "Model belum siap.";
    confidenceEl.innerText = "Mohon tunggu hingga model selesai dimuat.";
    return;
  }

  if (!image.src) {
    resultEl.innerText = "Belum ada gambar.";
    confidenceEl.innerText = "Silakan unggah gambar terlebih dahulu.";
    return;
  }

  resultEl.innerText = "Sedang memprediksi...";
  confidenceEl.innerText = "";

  try {
    const input = tf.tidy(() => {
      return tf.browser.fromPixels(image)
        .resizeBilinear([160, 160])
        .toFloat()
        .div(127.5)
        .sub(1)
        .expandDims(0);
    });

    const output = model.predict(input);
    const outputTensor = Array.isArray(output) ? output[0] : output;
    const data = await outputTensor.data();

    input.dispose();
    if (Array.isArray(output)) {
      output.forEach(t => t.dispose());
    } else {
      output.dispose();
    }

    const confidence = Math.max(...data);
    const predictedIndex = data.indexOf(confidence);
    const predictedLabel = classNames[predictedIndex] || "Kelas " + predictedIndex;

    resultEl.innerText = "Prediksi: " + predictedLabel;
    confidenceEl.innerText = "Tingkat keyakinan: " + (confidence * 100).toFixed(2) + "%";
  } catch (error) {
    console.error("Prediction error:", error);
    resultEl.innerText = "Prediksi gagal.";
    confidenceEl.innerText = error.message;
  }
}

loadModel();
