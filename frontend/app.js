const predictBtn = document.getElementById("predict");
const textInput = document.getElementById("text");
const resultEl = document.getElementById("result");
const labelEl = document.getElementById("label");
const confidenceEl = document.getElementById("confidence");
const errorEl = document.getElementById("error");

const MESSAGES = {
  empty: "Введите текст сообщения.",
  modelUnavailable: "Модель недоступна. Попробуйте позже.",
  validation: "Проверьте текст запроса.",
  network: "Сервер недоступен.",
  generic: "Не удалось получить результат. Попробуйте позже.",
};

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function clearError() {
  errorEl.textContent = "";
  errorEl.hidden = true;
}

function showResult(label, confidence) {
  labelEl.textContent = label;
  confidenceEl.textContent = (confidence * 100).toFixed(1) + "%";
  resultEl.classList.remove("hidden");
}

function hideResult() {
  labelEl.textContent = "";
  confidenceEl.textContent = "";
  resultEl.classList.add("hidden");
}

function isModelNotFound(data) {
  return Boolean(
    data &&
      typeof data.error === "string" &&
      data.error.toLowerCase().includes("model not found")
  );
}

function messageForError(status, detail) {
  const detailText = typeof detail === "string" ? detail : "";
  if (status === 503 || detailText.toLowerCase().includes("model not found")) {
    return MESSAGES.modelUnavailable;
  }
  if (status === 422) {
    return MESSAGES.validation;
  }
  if (detailText) {
    return detailText;
  }
  return MESSAGES.generic;
}

predictBtn.addEventListener("click", async () => {
  const text = textInput.value.trim();
  const originalLabel = predictBtn.textContent;

  clearError();
  hideResult();

  if (!text) {
    showError(MESSAGES.empty);
    return;
  }

  predictBtn.disabled = true;
  predictBtn.textContent = "Классифицируем…";

  try {
    let response;
    try {
      response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
    } catch (err) {
      showError(MESSAGES.network);
      return;
    }

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      showError(messageForError(response.status, data && data.detail));
      return;
    }

    if (isModelNotFound(data)) {
      showError(MESSAGES.modelUnavailable);
      return;
    }

    if (
      !data ||
      typeof data.label !== "string" ||
      typeof data.confidence !== "number" ||
      !Number.isFinite(data.confidence)
    ) {
      showError(MESSAGES.generic);
      return;
    }

    showResult(data.label, data.confidence);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = originalLabel;
  }
});
