const form = document.getElementById("predict-form");
const textArea = document.getElementById("email-text");
const fileInput = document.getElementById("email-file");
const fileName = document.getElementById("file-name");
const uploadCard = document.querySelector(".upload-card");
const resultCard = document.getElementById("result-card");
const resultTitle = document.getElementById("result-title");
const resultCopy = document.getElementById("result-copy");
const confidenceValue = document.getElementById("confidence-value");
const scoreValue = document.getElementById("score-value");
const resultLabel = document.querySelector(".result-label");
const resultBadge = document.querySelector(".result-badge");

function setState(state) {
  resultCard.classList.remove("idle", "spam", "not-spam");
  resultCard.classList.add(state);
}

function setSelectedFile(selectedFile) {
  fileName.textContent = selectedFile ? selectedFile.name : "No file selected";
}

function updateInputFiles(files) {
  const dataTransfer = new DataTransfer();
  Array.from(files).forEach((file) => dataTransfer.items.add(file));
  fileInput.files = dataTransfer.files;
}

function renderResult(data) {
  const isSpam = data.label === "Spam";
  setState(isSpam ? "spam" : "not-spam");
  resultBadge.textContent = isSpam ? "Spam detected" : "Looks safe";
  resultLabel.textContent = isSpam ? "Risky email" : "Benign email";
  resultTitle.textContent = isSpam ? "This message looks like spam." : "This message looks legitimate.";
  resultCopy.textContent = isSpam
    ? "The model classified this content as spam. You can review the message before acting on it."
    : "The model classified this content as not spam. It does not look suspicious from the current model view.";
  confidenceValue.textContent = `${data.confidence.toFixed(2)}%`;
  scoreValue.textContent = data.score.toFixed(4);
}

async function predictEmail(formData) {
  const response = await fetch("/api/predict", {
    method: "POST",
    body: formData,
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Prediction failed.");
  }

  return payload;
}

document.querySelectorAll(".sample-btn").forEach((button) => {
  button.addEventListener("click", () => {
    textArea.value = button.dataset.sample || "";
    fileInput.value = "";
    setSelectedFile(null);
    textArea.focus();
  });
});

fileInput.addEventListener("change", () => {
  const selectedFile = fileInput.files && fileInput.files[0];
  setSelectedFile(selectedFile);
});

["dragenter", "dragover"].forEach((eventName) => {
  uploadCard.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadCard.classList.add("drag-active");
  });
});

["dragleave", "dragend"].forEach((eventName) => {
  uploadCard.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadCard.classList.remove("drag-active");
  });
});

uploadCard.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadCard.classList.remove("drag-active");

  if (!event.dataTransfer || !event.dataTransfer.files || !event.dataTransfer.files.length) {
    return;
  }

  updateInputFiles(event.dataTransfer.files);
  const selectedFile = fileInput.files && fileInput.files[0];
  setSelectedFile(selectedFile);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const formData = new FormData();
  const text = textArea.value.trim();
  const selectedFile = fileInput.files && fileInput.files[0];

  if (text) {
    formData.append("text", text);
  }

  if (selectedFile) {
    formData.append("email_file", selectedFile);
  }

  setState("idle");
  resultBadge.textContent = "Analyzing...";
  resultLabel.textContent = "Running prediction";
  resultTitle.textContent = "Please wait";
  resultCopy.textContent = "The backend is loading the model and checking the content now.";
  confidenceValue.textContent = "--";
  scoreValue.textContent = "--";

  try {
    const data = await predictEmail(formData);
    renderResult(data);
  } catch (error) {
    setState("idle");
    resultBadge.textContent = "Error";
    resultLabel.textContent = "Prediction failed";
    resultTitle.textContent = "Could not analyze this message.";
    resultCopy.textContent = error.message;
    confidenceValue.textContent = "--";
    scoreValue.textContent = "--";
  }
});