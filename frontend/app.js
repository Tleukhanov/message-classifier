const predictBtn = document.getElementById("predict");
const textInput = document.getElementById("text");
const resultEl = document.getElementById("result");
const labelEl = document.getElementById("label");
const confidenceEl = document.getElementById("confidence");
const tokensEl = document.getElementById("tokens");
const errorEl = document.getElementById("error");
const explanationEl = document.getElementById("explanation");
const explanationSourceEl = document.getElementById("explanation-source");
const explanationSummaryEl = document.getElementById("explanation-summary");
const explanationReasonsEl = document.getElementById("explanation-reasons");
const explanationMetaEl = document.getElementById("explanation-meta");

const MESSAGES = {
  empty: "Введите текст сообщения.",
  modelUnavailable: "Модель недоступна. Попробуйте позже.",
  validation: "Проверьте текст запроса.",
  network: "Сервер недоступен.",
  generic: "Не удалось получить результат. Попробуйте позже.",
  explainFailed: "Не удалось получить объяснение. Результат классификации выше остаётся в силе.",
};

let requestSeq = 0;

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = false;
}

function clearError() {
  errorEl.textContent = "";
  errorEl.hidden = true;
}

function showResult(label, confidence, topTokens) {
  labelEl.textContent = label;
  confidenceEl.textContent = (confidence * 100).toFixed(1) + "%";
  const tokens = Array.isArray(topTokens) ? topTokens.slice(0, 6) : [];
  tokensEl.textContent = tokens.length
    ? "Слова: " + tokens
        .map((item) => {
          const value = Number(item.contribution);
          const signed = Number.isFinite(value) ? (value > 0 ? "+" : "") + value.toFixed(2) : "";
          return `${item.token} ${signed}`.trim();
        })
        .join(" · ")
    : "";
  resultEl.classList.remove("hidden");
}

function hideResult() {
  labelEl.textContent = "";
  confidenceEl.textContent = "";
  tokensEl.textContent = "";
  resultEl.classList.add("hidden");
}

function hideExplanation() {
  explanationEl.classList.add("hidden");
  explanationSourceEl.textContent = "";
  explanationSummaryEl.textContent = "";
  explanationReasonsEl.replaceChildren();
  explanationMetaEl.textContent = "";
}

function showExplanationLoading() {
  explanationSourceEl.textContent = "…";
  explanationSourceEl.className = "badge";
  explanationSummaryEl.textContent = "Объясняем решение модели…";
  explanationReasonsEl.replaceChildren();
  explanationMetaEl.textContent = "";
  explanationEl.classList.remove("hidden");
}

function fallbackReasonLabel(reason) {
  if (reason === "no_api_key") return "LLM не настроен";
  if (reason === "validation_failed") return "LLM-ответ не прошёл проверку фактов";
  if (reason === "provider_error") return "LLM временно недоступен";
  if (reason === "llm_unavailable") return "LLM недоступен";
  return typeof reason === "string" ? reason : "";
}

function renderExplanation(data) {
  const isLlm = data && data.source === "llm";
  explanationSourceEl.textContent = isLlm ? "LLM" : "без LLM";
  explanationSourceEl.className = `badge ${isLlm ? "badge-llm" : "badge-fallback"}`;
  explanationSummaryEl.textContent =
    data && typeof data.summary === "string" ? data.summary : "";

  const reasons = data && Array.isArray(data.reasons) ? data.reasons : [];
  explanationReasonsEl.replaceChildren(
    ...reasons.map((reason) => {
      const item = document.createElement("li");
      item.textContent = reason;
      return item;
    }),
  );

  if (isLlm) {
    const provider = data.provider || "provider";
    const model = data.model || "model";
    explanationMetaEl.textContent = `${provider} · ${model}`;
  } else {
    const reason = fallbackReasonLabel(data && data.fallback_reason);
    explanationMetaEl.textContent = reason
      ? `Объяснение сформировано без LLM · ${reason}`
      : "Объяснение сформировано без LLM";
  }
  explanationEl.classList.remove("hidden");
}

function renderExplanationError() {
  explanationSourceEl.textContent = "—";
  explanationSourceEl.className = "badge";
  explanationSummaryEl.textContent = MESSAGES.explainFailed;
  explanationReasonsEl.replaceChildren();
  explanationMetaEl.textContent = "";
  explanationEl.classList.remove("hidden");
}

async function loadExplanation(text, seq) {
  showExplanationLoading();
  try {
    const response = await fetch("/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await response.json().catch(() => null);
    if (seq !== requestSeq) return;
    if (!response.ok || !data || typeof data.summary !== "string") {
      renderExplanationError();
      return;
    }
    renderExplanation(data);
  } catch {
    if (seq === requestSeq) renderExplanationError();
  }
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
  const seq = ++requestSeq;

  clearError();
  hideResult();
  hideExplanation();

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

    showResult(data.label, data.confidence, data.top_tokens);
    loadExplanation(text, seq);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = originalLabel;
  }
});
