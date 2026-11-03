const predictBtn = document.getElementById("predict");
const textInput = document.getElementById("text");
const resultEl = document.getElementById("result");
const labelEl = document.getElementById("label");
const confidenceEl = document.getElementById("confidence");
const categoriesEl = document.getElementById("categories");
const tokensCategoryEl = document.getElementById("tokens-category");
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

const CATEGORY_ORDER = ["spam", "threat", "manipulation", "abuse"];
const CATEGORY_DISPLAY = {
  spam: "спам",
  threat: "угроза",
  manipulation: "манипуляция",
  abuse: "оскорбления / hate",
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

function categoryDisplay(key) {
  const ru = CATEGORY_DISPLAY[key];
  return ru ? `${key} — ${ru}` : key;
}

function headlineForLabel(label) {
  if (label === "ham") return "ham (обычное)";
  const ru = CATEGORY_DISPLAY[label];
  return ru ? `${label} (${ru})` : label;
}

function createCategoryChip(key, entry) {
  const chip = document.createElement("div");
  chip.className = "category-chip";
  chip.setAttribute("role", "listitem");

  const rawProbability = entry && Number(entry.probability);
  const probability = Number.isFinite(rawProbability) ? rawProbability : 0;
  const rawThreshold = entry && Number(entry.threshold);
  const threshold = Number.isFinite(rawThreshold) ? rawThreshold : 0.5;
  const detected =
    entry && typeof entry.detected === "boolean"
      ? entry.detected
      : probability >= threshold;
  if (detected) chip.classList.add("is-detected");

  const head = document.createElement("div");
  head.className = "category-head";
  const name = document.createElement("span");
  name.className = "category-name";
  name.textContent = key;
  const ru = document.createElement("span");
  ru.className = "category-ru";
  ru.textContent = CATEGORY_DISPLAY[key] || "";
  head.append(name, ru);

  const value = document.createElement("div");
  value.className = "category-value";
  const probabilityEl = document.createElement("span");
  probabilityEl.className = "category-probability";
  probabilityEl.textContent = `${(probability * 100).toFixed(1)}%`;
  const thresholdEl = document.createElement("span");
  thresholdEl.className = "category-threshold";
  thresholdEl.textContent = `порог ${(threshold * 100).toFixed(0)}%`;
  value.append(probabilityEl, thresholdEl);

  const bar = document.createElement("div");
  bar.className = "category-bar";
  const fill = document.createElement("div");
  fill.className = "category-bar-fill";
  const ratio = Math.max(0, Math.min(1, probability));
  fill.style.width = `${(ratio * 100).toFixed(1)}%`;
  bar.append(fill);

  const status = document.createElement("span");
  status.className = "category-status";
  status.textContent = detected ? "обнаружено" : "не обнаружено";

  chip.append(head, value, bar, status);
  return chip;
}

function renderCategories(categories) {
  if (!categories || typeof categories !== "object") {
    categoriesEl.replaceChildren();
    return;
  }

  const keys = CATEGORY_ORDER.filter((key) => key in categories);
  Object.keys(categories).forEach((key) => {
    if (!CATEGORY_ORDER.includes(key)) keys.push(key);
  });

  categoriesEl.replaceChildren(
    ...keys.map((key) => createCategoryChip(key, categories[key]))
  );
}

function tokensLine(tokens) {
  const list = Array.isArray(tokens) ? tokens.slice(0, 6) : [];
  if (!list.length) return "";
  return (
    "Слова: " +
    list
      .map((item) => {
        if (!item || typeof item !== "object") return "";
        const value = Number(item.contribution);
        const signed = Number.isFinite(value)
          ? (value > 0 ? "+" : "") + value.toFixed(2)
          : "";
        const token = item.token != null ? String(item.token) : "";
        return `${token} ${signed}`.trim();
      })
      .filter(Boolean)
      .join(" · ")
  );
}

function renderTokens(data) {
  const byCategory =
    data.top_tokens_by_category && typeof data.top_tokens_by_category === "object"
      ? data.top_tokens_by_category
      : null;
  let category =
    typeof data.top_tokens_category === "string" ? data.top_tokens_category : "";
  let tokens = Array.isArray(data.top_tokens) ? data.top_tokens : [];

  if (byCategory) {
    const withTokens = Object.keys(byCategory).filter(
      (key) => Array.isArray(byCategory[key]) && byCategory[key].length
    );
    const selected =
      category && withTokens.includes(category) ? category : withTokens[0];
    if (selected) {
      category = selected;
      tokens = byCategory[selected];
    }
  }

  const line = tokensLine(tokens);
  let prefix = "";
  if (line && category) {
    prefix =
      data.label === "ham"
        ? `Слова, объясняющие, почему категория «${categoryDisplay(category)}» не сработала:`
        : `Слова, объясняющие категорию «${categoryDisplay(category)}»:`;
  }
  tokensCategoryEl.textContent = prefix;
  tokensEl.textContent = line;
}

function showResult(data) {
  labelEl.textContent = headlineForLabel(data.label);
  confidenceEl.textContent = (data.confidence * 100).toFixed(1) + "%";
  renderCategories(data.categories);
  renderTokens(data);
  resultEl.classList.remove("hidden");
}

function hideResult() {
  labelEl.textContent = "";
  confidenceEl.textContent = "";
  categoriesEl.replaceChildren();
  tokensCategoryEl.textContent = "";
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
  const detail = data && typeof data.detail === "string" ? data.detail : "";
  return detail.toLowerCase().includes("model not found");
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

    showResult(data);
    loadExplanation(text, seq);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = originalLabel;
  }
});
