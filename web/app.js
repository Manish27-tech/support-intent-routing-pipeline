const state = { info: null };

const $ = (id) => document.getElementById(id);

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function setError(message) {
  const box = $("error");
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

function updateCount() {
  $("char-count").textContent = `${$("ticket").value.length} / 5000`;
  $("route").disabled = $("ticket").value.trim().length < 3;
}

async function loadInfo() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error("model info unavailable");
    state.info = await response.json();
    $("model-name").textContent = state.info.best_model.replaceAll("_", " ");
    const metrics = state.info.metrics || {};
    const entries = [
      ["holdout acc", metrics.accuracy],
      ["macro F1", metrics.macro_f1],
      ["top-2 acc", metrics.top2_accuracy],
      ["ROC AUC", metrics.roc_auc_ovr],
    ].filter(([, value]) => typeof value === "number");
    $("metrics").innerHTML = entries
      .map(
        ([label, value]) =>
          `<div class="metric"><span>${label}</span><strong>${value.toFixed(3)}</strong></div>`
      )
      .join("");
    renderExamples(state.info.examples || []);
  } catch (error) {
    $("model-name").textContent = "model offline";
    setError(`Could not load model info: ${error.message}`);
  }
}

function renderExamples(examples) {
  const container = $("examples");
  container.innerHTML = "";
  examples.slice(0, 4).forEach((example) => {
    const button = document.createElement("button");
    button.className = "example";
    button.type = "button";
    button.innerHTML = `<b>${example.intent}</b>${example.text}`;
    button.addEventListener("click", () => {
      $("ticket").value = example.text;
      updateCount();
      routeTicket();
    });
    container.appendChild(button);
  });
}

function renderBars(probabilities) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  $("probability-bars").innerHTML = rows
    .map(
      ([name, value], index) => `
        <div class="bar-row${index === 0 ? " top" : ""}">
          <span>${name}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(value * 100, 2)}%"></div></div>
          <span class="bar-value">${value.toFixed(3)}</span>
        </div>`
    )
    .join("");
}

function renderTokens(tokens) {
  if (!tokens.length) {
    $("tokens").innerHTML = '<span class="muted small">No positive word evidence for this ticket.</span>';
    return;
  }
  $("tokens").innerHTML = tokens
    .map((item) => `<span class="token">${item.token} <em>${item.weight.toFixed(2)}</em></span>`)
    .join("");
}

function renderDiagnostics(values) {
  const labels = {
    word_count: "words",
    character_count: "characters",
    avg_word_length: "avg word length",
    uppercase_ratio: "uppercase ratio",
    digit_count: "digits",
    question_marks: "question marks",
    exclamation_marks: "exclamations",
    urgency_hits: "urgency terms",
    urgency: "urgency",
  };
  $("diagnostics").innerHTML = Object.entries(labels)
    .filter(([key]) => key in values)
    .map(([key, label]) => {
      const value = values[key];
      const text = typeof value === "number" ? value.toFixed(3) : value;
      return `<dt>${label}</dt><dd>${text}</dd>`;
    })
    .join("");
}

function renderResult(result) {
  $("result-panel").classList.remove("hidden");
  $("verdict-label").textContent = result.intent;
  $("confidence-value").textContent = formatPercent(result.confidence);
  $("verdict-pill").textContent = result.intent;
  const runnerUp = result.top_intents[1];
  $("verdict-copy").textContent = runnerUp
    ? `Runner-up ${runnerUp.intent} at ${formatPercent(runnerUp.probability)}. Token evidence and message shape agree on this queue.`
    : "Single-queue evidence.";
  renderBars(result.probabilities);
  renderTokens(result.tokens || []);
  renderDiagnostics(result.diagnostics || {});
}

async function routeTicket() {
  const text = $("ticket").value.trim();
  if (text.length < 3) return;
  const button = $("route");
  button.disabled = true;
  button.firstChild.textContent = "Routing ";
  setError("");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `request failed (${response.status})`);
    }
    renderResult(await response.json());
  } catch (error) {
    setError(typeof error.message === "string" ? error.message : "Routing failed");
  } finally {
    button.firstChild.textContent = "Route ticket ";
    button.disabled = false;
    updateCount();
  }
}

$("ticket").addEventListener("input", updateCount);
$("route").addEventListener("click", routeTicket);
$("ticket").addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") routeTicket();
});

updateCount();
loadInfo();
