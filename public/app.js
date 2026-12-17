(() => {
  const API = window.TravelAPI;
  const UI = window.TravelRender;

  const DEFAULT_INTERESTS = [
    "Food",
    "History",
    "Nature",
    "Nightlife",
    "Relaxation",
    "Adventure",
    "Shopping",
    "Culture",
    "Art",
  ];

  const selectedInterests = new Set(["Food", "History"]);
  let lastResult = null;
  let healthState = { providers: {}, default_models: {} };

  const form = document.getElementById("planner-form");
  const providerSelect = document.getElementById("provider");
  const providerBanner = document.getElementById("provider-banner");
  const interestsContainer = document.getElementById("interests-container");
  const recGrid = document.getElementById("recommendations-grid");
  const statusEl = document.getElementById("provider-status");
  const submitBtn = document.getElementById("submit-btn");
  const submitLabel = document.getElementById("submit-label");
  const extractBtn = document.getElementById("extract-btn");
  const extractLabel = document.getElementById("extract-label");
  const errorBanner = document.getElementById("error-banner");
  const loadingPanel = document.getElementById("loading-panel");
  const loadingTitle = document.getElementById("loading-title");
  const loadingSub = document.getElementById("loading-sub");
  const intelSection = document.getElementById("intel-section");
  const resultsSection = document.getElementById("results-section");
  const refineForm = document.getElementById("refine-form");
  const refineInput = document.getElementById("refine-input");
  const refineBtn = document.getElementById("refine-btn");

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function setBusy(busy, titleText = "", subText = "") {
    submitBtn.disabled = busy;
    extractBtn.disabled = busy;
    refineBtn.disabled = busy;
    if (busy) {
      loadingTitle.textContent = titleText || "Running Multi-Agent Pipeline…";
      loadingSub.textContent = subText || "Please wait…";
      loadingPanel.classList.remove("hidden");
    } else {
      loadingPanel.classList.add("hidden");
    }
  }

  function renderInterestChips(list = DEFAULT_INTERESTS) {
    interestsContainer.innerHTML = "";
    list.forEach((interest) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (selectedInterests.has(interest) ? " active" : "");
      btn.textContent = interest;
      btn.addEventListener("click", () => {
        if (selectedInterests.has(interest)) {
          selectedInterests.delete(interest);
        } else {
          selectedInterests.add(interest);
        }
        btn.classList.toggle("active", selectedInterests.has(interest));
      });
      interestsContainer.appendChild(btn);
    });
  }

  function applyRecommendation(rec) {
    document.getElementById("destination").value = rec.destination;
    document.getElementById("duration_days").value = rec.duration_days;
    document.getElementById("budget_target_inr").value = rec.budget;
    selectedInterests.clear();
    (rec.interests || []).forEach((item) => selectedInterests.add(item));
    renderInterestChips();
  }

  function renderHistory() {
    const items = API.loadHistory();
    const section = document.getElementById("history-section");
    const list = document.getElementById("history-list");
    list.innerHTML = "";
    if (!items.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    items.forEach((entry) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";
      btn.textContent = entry.label;
      const small = document.createElement("small");
      small.textContent = entry.sub;
      btn.appendChild(small);
      btn.addEventListener("click", () => showResults(entry.data, false));
      list.appendChild(btn);
    });
  }

  function showResults(data, saveToHistory = true) {
    lastResult = data;
    UI.renderPlanResults(resultsSection, data);
    if (saveToHistory) {
      API.saveHistoryItem(data);
      renderHistory();
    }
  }

  function readFormPayload() {
    return {
      origin: document.getElementById("origin").value.trim(),
      destination: document.getElementById("destination").value.trim(),
      duration_days: Number(document.getElementById("duration_days").value),
      budget_target_inr: Number(document.getElementById("budget_target_inr").value),
      interests: Array.from(selectedInterests),
      traveler_profile: document.getElementById("traveler_profile").value,
      travel_pace: document.getElementById("travel_pace").value,
      top_k: Number(document.getElementById("top_k").value),
      provider: document.getElementById("provider").value,
    };
  }

  function refreshProviderUI() {
    UI.syncProviderSelector(
      providerSelect,
      providerBanner,
      healthState.providers,
      healthState.default_models
    );
    UI.renderStatusPills(
      statusEl,
      healthState.providers,
      providerSelect.value,
      (chosenProvider) => {
        providerSelect.value = chosenProvider;
        refreshProviderUI();
      }
    );
    if (!submitBtn.disabled) {
      submitLabel.textContent = UI.getSubmitButtonLabel(providerSelect.value, healthState.providers);
    }
  }

  async function loadInitialData() {
    renderInterestChips();
    renderHistory();
    try {
      const [health, recs] = await Promise.all([
        API.fetchHealth(),
        API.fetchRecommendations(document.getElementById("origin").value),
      ]);
      if (health) {
        healthState = {
          providers: health.providers || {},
          default_models: health.default_models || {},
        };
        if (health.options && Array.isArray(health.options.interests)) {
          renderInterestChips(health.options.interests);
        }
      }
      refreshProviderUI();
      UI.renderRecommendations(recGrid, recs, applyRecommendation);
    } catch {
      refreshProviderUI();
    }
  }

  providerSelect.addEventListener("change", refreshProviderUI);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    const payload = readFormPayload();
    if (payload.origin.length < 2) {
      showError("Please enter a valid origin city.");
      return;
    }
    if (payload.destination.length < 2) {
      showError("Please enter a valid destination.");
      return;
    }
    if (!Number.isInteger(payload.duration_days) || payload.duration_days < 1 || payload.duration_days > 21) {
      showError("Duration must be a whole number between 1 and 21 days.");
      return;
    }
    if (!Number.isFinite(payload.budget_target_inr) || payload.budget_target_inr < 1000 || payload.budget_target_inr > 100000000) {
      showError("Budget target must be between ₹1,000 and ₹10,00,00,000 INR.");
      return;
    }

    submitLabel.textContent = "Generating Itinerary…";
    setBusy(
      true,
      "Running Multi-Agent Travel Pipeline…",
      "Guardrail Agent → Wikivoyage + Live Web RAG → Weather Agent → Multi-LLM Synthesis & Verification"
    );

    try {
      const { ok, body } = await API.generatePlan(payload);
      if (!ok) {
        showError(API.extractErrorDetail(body, "Request failed. Please check your inputs."));
        return;
      }
      showResults(body, true);
    } catch {
      showError("Network error while reaching the planner API. Please try again.");
    } finally {
      submitLabel.textContent = UI.getSubmitButtonLabel(providerSelect.value, healthState.providers);
      setBusy(false);
    }
  });

  extractBtn.addEventListener("click", async () => {
    clearError();
    const payload = readFormPayload();
    if (payload.destination.length < 2) {
      showError("Please enter a destination before extracting intelligence.");
      return;
    }

    extractLabel.textContent = "Extracting Intel…";
    setBusy(
      true,
      `Extracting Live Intelligence for ${payload.destination}…`,
      "Querying Wikivoyage structured listings, live search, JSON-LD, weather & INR price signals"
    );

    try {
      const { ok, body } = await API.extractIntel({
        destination: payload.destination,
        origin: payload.origin || "India",
        interests: payload.interests,
        top_k: payload.top_k,
      });
      if (!ok) {
        showError(API.extractErrorDetail(body, "Extraction failed. Please check your destination."));
        return;
      }
      UI.renderDestinationIntel(intelSection, body);
    } catch {
      showError("Network error while calling /api/extract. Please try again.");
    } finally {
      extractLabel.textContent = "Explore Destination Intel";
      setBusy(false);
    }
  });

  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      refineInput.value = chip.getAttribute("data-refine") || "";
      refineInput.focus();
    });
  });

  refineForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    if (!lastResult) return;
    const instruction = refineInput.value.trim();
    if (instruction.length < 4) {
      showError("Please enter a refinement instruction (at least 4 characters).");
      return;
    }

    setBusy(
      true,
      "Refining Your Itinerary…",
      "Guardrail Agent → Refinement Agent → Budget & Uniqueness Re-Verification"
    );

    try {
      const req = lastResult.request || readFormPayload();
      const { ok, body } = await API.refinePlan({
        itinerary: lastResult.itinerary,
        instruction,
        origin: req.origin,
        destination: req.destination,
        duration_days: req.duration_days,
        budget_target_inr: req.budget_target_inr,
        interests: req.interests,
        traveler_profile: req.traveler_profile,
        travel_pace: req.travel_pace,
        provider: document.getElementById("provider").value,
        extracted_entities: lastResult.extracted_entities || null,
      });
      if (!ok) {
        showError(API.extractErrorDetail(body, "Refinement failed. Please adjust your instruction."));
        return;
      }
      const merged = {
        ...lastResult,
        ...body,
        rag: lastResult.rag,
        extracted_entities: lastResult.extracted_entities,
      };
      refineInput.value = "";
      showResults(merged, true);
    } catch {
      showError("Network error while refining itinerary.");
    } finally {
      setBusy(false);
    }
  });

  document.getElementById("copy-md-btn").addEventListener("click", async () => {
    if (!lastResult) return;
    try {
      await navigator.clipboard.writeText(API.itineraryToMarkdown(lastResult));
      const btn = document.getElementById("copy-md-btn");
      btn.textContent = "Copied Markdown!";
      setTimeout(() => { btn.textContent = "Copy Markdown"; }, 1600);
    } catch {
      showError("Clipboard copy failed in this browser.");
    }
  });

  document.getElementById("download-json-btn").addEventListener("click", () => {
    if (!lastResult) return;
    const blob = new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const destSlug = (lastResult.request?.destination || "itinerary").toLowerCase().replace(/[^a-z0-9]+/g, "-");
    a.download = `itinerary-${destSlug}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.getElementById("print-btn").addEventListener("click", () => window.print());

  let originDebounceTimer = null;
  document.getElementById("origin").addEventListener("input", (e) => {
    clearTimeout(originDebounceTimer);
    const originVal = e.target.value.trim();
    originDebounceTimer = setTimeout(async () => {
      try {
        const recs = await API.fetchRecommendations(originVal);
        UI.renderRecommendations(recGrid, recs, applyRecommendation);
      } catch {
        // Ignore transient network errors while typing
      }
    }, 350);
  });

  loadInitialData();
})();
