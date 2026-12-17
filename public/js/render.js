(() => {
  const { formatINR } = window.TravelAPI;

  const LLM_META = [
    { key: "anthropic", label: "Anthropic", value: "Anthropic Claude", env: "ANTHROPIC_API_KEY" },
    { key: "openai", label: "OpenAI", value: "OpenAI GPT", env: "OPENAI_API_KEY" },
    { key: "gemini", label: "Gemini", value: "Google Gemini", env: "GEMINI_API_KEY" },
    { key: "groq", label: "Groq", value: "Groq Llama", env: "GROQ_API_KEY" },
  ];

  function getActiveSearchLabels(providers) {
    const out = [];
    if (providers?.tavily) out.push("Tavily");
    if (providers?.google_cse) out.push("Google CSE");
    if (providers?.bing) out.push("Bing");
    if (providers?.duckduckgo) out.push("DuckDuckGo");
    if (providers?.wikivoyage ?? true) out.push("Wikivoyage");
    return out;
  }

  function renderStatusPills(container, providers, selectedProvider = "Auto (Best Available)", onSelectProvider = null) {
    container.innerHTML = "";
    const activeLlms = LLM_META.filter((m) => Boolean(providers?.[m.key]));

    LLM_META.forEach((m) => {
      const active = Boolean(providers?.[m.key]);
      const isSelected =
        selectedProvider === m.value ||
        (selectedProvider === "Auto (Best Available)" && active && activeLlms[0]?.key === m.key);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className =
        "pill pill-clickable " +
        (active ? "pill-ok" : "pill-muted") +
        (isSelected ? " pill-selected" : "");
      btn.textContent = (active ? "● " : "○ ") + m.label;
      btn.title = active
        ? `${m.value} API key active — click to select`
        : `${m.env} not set — click to select (auto-failover enabled)`;
      if (typeof onSelectProvider === "function") {
        btn.addEventListener("click", () => onSelectProvider(m.value));
      }
      container.appendChild(btn);
    });

    const searchEntries = [
      ["Tavily", Boolean(providers?.tavily)],
      ...(providers?.google_cse ? [["Google CSE", true]] : []),
      ["Wikivoyage", Boolean(providers?.wikivoyage ?? true)],
    ];
    searchEntries.forEach(([label, active]) => {
      const span = document.createElement("span");
      span.className = "pill " + (active ? "pill-ok" : "pill-muted");
      span.textContent = (active ? "● " : "○ ") + label;
      container.appendChild(span);
    });
  }

  function syncProviderSelector(selectEl, bannerEl, providers, defaultModels = {}) {
    const activeLlms = LLM_META.filter((m) => Boolean(providers?.[m.key]));
    const searchLabels = getActiveSearchLabels(providers);
    const searchSummary = searchLabels.slice(0, 3).join(" + ") || "Wikivoyage";

    Array.from(selectEl.options).forEach((opt) => {
      const val = opt.value;
      if (val === "Auto (Best Available)") {
        opt.textContent = activeLlms.length
          ? `Auto (Best Available — ${activeLlms.map((m) => m.label).join(", ")})`
          : "Auto (Web Research Mode — No LLM keys)";
        return;
      }
      const llm = LLM_META.find((m) => m.value === val);
      if (llm) {
        const active = Boolean(providers?.[llm.key]);
        const model = defaultModels?.[llm.key];
        opt.textContent = active
          ? `${llm.value} ✓ (${model || "Ready"})`
          : `${llm.value} (No API key)`;
        return;
      }
      if (val === "Web Research Mode (No LLM)") {
        opt.textContent = `Web Research Mode (${searchSummary})`;
      }
    });

    const chosen = selectEl.value;
    bannerEl.classList.remove("provider-banner-ready", "provider-banner-warn", "provider-banner-info");

    if (chosen === "Auto (Best Available)") {
      if (activeLlms.length) {
        const chainText = activeLlms.map((m) => m.label).join(" → ");
        bannerEl.classList.add("provider-banner-ready");
        bannerEl.textContent = `✓ Auto mode active: ${chainText} → Web Research. Grounded via ${searchSummary}.`;
      } else {
        bannerEl.classList.add("provider-banner-info");
        bannerEl.textContent = `No LLM API keys configured — running in live ${searchSummary} Web Research Mode.`;
      }
      return;
    }

    const llm = LLM_META.find((m) => m.value === chosen);
    if (llm) {
      const active = Boolean(providers?.[llm.key]);
      const model = defaultModels?.[llm.key] || "default";
      if (active) {
        bannerEl.classList.add("provider-banner-ready");
        bannerEl.textContent = `✓ ${llm.value} key detected (${model}). Grounded via ${searchSummary}.`;
      } else {
        const fallbackTarget = activeLlms.length
          ? activeLlms.map((m) => m.label).join(" → ")
          : "Web Research Mode";
        bannerEl.classList.add("provider-banner-warn");
        bannerEl.textContent = `⚠ ${llm.env} is not set — requests will fail over automatically to ${fallbackTarget}.`;
      }
      return;
    }

    if (chosen === "Web Research Mode (No LLM)") {
      bannerEl.classList.add("provider-banner-info");
      bannerEl.textContent = `Zero-LLM mode — uses live ${searchSummary} extraction with deterministic synthesis.`;
      return;
    }

    bannerEl.classList.add("provider-banner-info");
    bannerEl.textContent = "Offline-safe demo mode with deterministic itinerary generation.";
  }

  function getSubmitButtonLabel(selectedProvider, providers) {
    if (selectedProvider === "Auto (Best Available)") {
      const hasAny = LLM_META.some((m) => Boolean(providers?.[m.key]));
      return hasAny ? "Generate Live AI Itinerary" : "Generate Web Research Itinerary";
    }
    const llm = LLM_META.find((m) => m.value === selectedProvider);
    if (llm) {
      return providers?.[llm.key]
        ? `Generate with ${llm.label}`
        : `Generate (Auto-Fallback from ${llm.label})`;
    }
    if (selectedProvider === "Web Research Mode (No LLM)") {
      return "Generate (Web Research Mode)";
    }
    return "Generate (Demo Mode)";
  }

  function renderRecommendations(container, items, onSelect) {
    container.innerHTML = "";
    items.forEach((rec) => {
      const card = document.createElement("article");
      card.className = "rec-card";

      const top = document.createElement("div");
      const h3 = document.createElement("h3");
      h3.textContent = rec.title;

      const meta = document.createElement("div");
      meta.className = "rec-meta";
      const lines = [
        `Destination: ${rec.destination}`,
        `Duration: ${rec.duration_days} days • Target: ${formatINR(rec.budget)}`,
        `Focus: ${(rec.interests || []).join(", ")}`,
        rec.description || "",
      ];
      lines.forEach((line, idx) => {
        const div = document.createElement("div");
        div.textContent = line;
        if (idx === lines.length - 1) div.style.marginTop = "0.4rem";
        meta.appendChild(div);
      });

      top.appendChild(h3);
      top.appendChild(meta);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rec-btn";
      btn.textContent = "Use This Trip";
      btn.addEventListener("click", () => onSelect(rec));

      card.appendChild(top);
      card.appendChild(btn);
      container.appendChild(card);
    });
  }

  function renderTagCloud(containerId, items, limit = 10) {
    const el = document.getElementById(containerId);
    el.innerHTML = "";
    const list = (items || []).slice(0, limit);
    if (!list.length) {
      const sp = document.createElement("span");
      sp.className = "hint";
      sp.textContent = "None extracted";
      el.appendChild(sp);
      return;
    }
    list.forEach((item) => {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = item;
      el.appendChild(tag);
    });
  }

  function renderDestinationIntel(intelSection, data) {
    document.getElementById("intel-heading").textContent = `Destination Intelligence — ${data.destination}`;
    document.getElementById("intel-meta").textContent =
      `Source: ${data.context_mode} • ${data.total_chunks_indexed} chunks • ${data.latency_ms} ms`;
    document.getElementById("intel-weather").textContent = data.weather_summary || "";

    const ent = data.entities || {};
    renderTagCloud("intel-zones", ent.zones, 8);
    renderTagCloud("intel-attractions", ent.attractions, 12);
    renderTagCloud("intel-restaurants", ent.restaurants, 10);
    renderTagCloud("intel-hotels", ent.hotels, 6);

    const pricesWrap = document.getElementById("intel-prices-wrap");
    const prices = data.price_signals || [];
    if (prices.length) {
      renderTagCloud(
        "intel-prices",
        prices.map((p) => `${p.original} (≈ ${formatINR(p.approx_inr)})`),
        8
      );
      pricesWrap.classList.remove("hidden");
    } else {
      pricesWrap.classList.add("hidden");
    }

    intelSection.classList.remove("hidden");
    intelSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function createSlot(timeLabel, titleText, descText) {
    const slot = document.createElement("div");
    slot.className = "slot-card";

    const t = document.createElement("div");
    t.className = "slot-time";
    t.textContent = timeLabel;

    const body = document.createElement("div");
    const title = document.createElement("div");
    title.className = "slot-title";
    title.textContent = titleText;

    const desc = document.createElement("div");
    desc.className = "slot-desc";
    desc.textContent = descText;

    body.appendChild(title);
    body.appendChild(desc);
    slot.appendChild(t);
    slot.appendChild(body);
    return slot;
  }

  function renderDayPanel(days, idx) {
    const panel = document.getElementById("day-panel");
    panel.innerHTML = "";
    const item = days[idx];
    if (!item) return;

    const header = document.createElement("div");
    header.className = "day-header";

    const left = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.textContent = `Day ${item.day}: ${item.zone || item.place || ""}`;
    const sub = document.createElement("div");
    sub.className = "day-sub";
    sub.textContent = `Stay: ${item.accommodation || "Central Hotel"}`;
    left.appendChild(h3);
    left.appendChild(sub);

    const right = document.createElement("div");
    right.className = "day-sub";
    right.textContent = `Day Total: ${formatINR(item.estimated_total_day_cost)}`;

    header.appendChild(left);
    header.appendChild(right);
    panel.appendChild(header);

    panel.appendChild(createSlot("09:00 AM", `🏛️ ${item.morning_activity}`, item.morning_description || ""));
    panel.appendChild(createSlot("12:30 PM", `🍲 ${item.lunch}`, "Lunch near morning activity to minimize transit."));
    panel.appendChild(createSlot("02:00 PM", `🧭 ${item.afternoon_activity}`, "Clustered afternoon stop in the same zone."));
    panel.appendChild(createSlot("05:00 PM", "☕ Downtime / Buffer", item.buffer_plan || "Cafe break and rest."));
    panel.appendChild(createSlot("07:00 PM", `🌆 ${item.evening_activity}`, "Evening dining and local neighborhood walk."));

    const tr = item.transit_times || {};
    const transitBar = document.createElement("div");
    transitBar.className = "transit-bar";
    transitBar.textContent =
      `Transit: Stay→Morning ${tr.accommodation_to_morning || "15-20 min"} • ` +
      `Morning→Lunch ${tr.morning_to_lunch || "10-15 min"} • ` +
      `Lunch→Afternoon ${tr.lunch_to_afternoon || "10-15 min"} • ` +
      `Afternoon→Evening ${tr.afternoon_to_evening || "15-20 min"}`;
    panel.appendChild(transitBar);

    const costs = item.estimated_cost_breakdown || {};
    const costRow = document.createElement("div");
    costRow.className = "cost-row";
    [
      ["Stay", costs.stay],
      ["Food + Transport", costs.food_local_transport],
      ["Activities", costs.activities],
      ["Day Total", item.estimated_total_day_cost],
    ].forEach(([label, val]) => {
      const box = document.createElement("div");
      box.className = "cost-box";
      const sp = document.createElement("span");
      sp.textContent = label;
      const st = document.createElement("strong");
      st.textContent = formatINR(val);
      box.appendChild(sp);
      box.appendChild(st);
      costRow.appendChild(box);
    });
    panel.appendChild(costRow);

    const tip = document.createElement("div");
    tip.className = "protip";
    tip.textContent = `💡 Pro-Tip: ${item.pro_tip || ""}`;
    panel.appendChild(tip);
  }

  function renderAuditDrawer(data) {
    const traceList = document.getElementById("agents-trace-list");
    traceList.innerHTML = "";
    (data.agents_trace || []).forEach((step) => {
      const li = document.createElement("li");
      li.textContent = `${step.agent} [${step.status}]: ${step.detail}`;
      traceList.appendChild(li);
    });
    (data.failover_errors || []).forEach((err) => {
      const li = document.createElement("li");
      li.textContent = `Failover detail: ${String(err).slice(0, 180)}`;
      traceList.appendChild(li);
    });

    const gList = document.getElementById("guardrails-list");
    gList.innerHTML = "";
    const g = data.guardrails || {};
    [
      ["Input validation", g.input_validated],
      ["Prompt-injection filter", g.prompt_injection_checked],
      ["SSRF scraper protection", g.ssrf_protection_enabled],
      ["Strict JSON schema", g.schema_enforced],
      ["INR cost reconciliation", g.costs_reconciled],
      ["Cross-slot day uniqueness", g.day_uniqueness_enforced],
    ].forEach(([label, passed]) => {
      const li = document.createElement("li");
      li.textContent = `${passed ? "✓" : "✗"} ${label}`;
      gList.appendChild(li);
    });
    (g.warnings || []).forEach((w) => {
      const li = document.createElement("li");
      li.textContent = `Note: ${w}`;
      gList.appendChild(li);
    });

    const srcList = document.getElementById("sources-list");
    srcList.innerHTML = "";
    const sources = (data.rag && data.rag.sources) || [];
    if (!sources.length) {
      const li = document.createElement("li");
      li.textContent = `Context mode: ${(data.rag && data.rag.context_mode) || "refinement"}`;
      srcList.appendChild(li);
    } else {
      sources.forEach((src) => {
        const li = document.createElement("li");
        if (src.url && /^https?:\/\//i.test(src.url)) {
          const a = document.createElement("a");
          a.href = src.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = src.title || src.url;
          li.appendChild(a);
        } else {
          li.textContent = src.title || "Web source";
        }
        srcList.appendChild(li);
      });
    }
  }

  function renderPlanResults(resultsSection, data) {
    const req = data.request || {};
    const itin = data.itinerary || {};
    const days = Array.isArray(itin.days) ? itin.days : [];

    const fallbackBanner = document.getElementById("fallback-banner");
    const failovers = Array.isArray(data.failover_errors) ? data.failover_errors : [];
    const requested = req.provider || "Auto (Best Available)";
    const used = data.provider_used || "Web Research Mode";
    if (fallbackBanner) {
      if (failovers.length) {
        const shortReason = String(failovers[0]).replace(/\s+/g, " ").slice(0, 140);
        fallbackBanner.textContent =
          `Engine Failover Notice: Used ${used}` +
          (requested !== "Auto (Best Available)" && requested !== used ? ` (requested ${requested})` : "") +
          ` — ${shortReason}`;
        fallbackBanner.classList.remove("hidden");
      } else {
        fallbackBanner.classList.add("hidden");
      }
    }

    document.getElementById("trip-heading").textContent = `${req.origin} → ${req.destination}`;
    document.getElementById("conditions-line").textContent =
      itin.current_conditions_summary || data.weather_summary || "";

    const estTotal = Number(itin.estimated_total_cost || 0);
    const target = Number(req.budget_target_inr || 0);
    const delta = target - estTotal;
    const pct = target > 0 ? Math.min(100, Math.round((estTotal / target) * 100)) : 0;

    document.getElementById("metric-cost").textContent = formatINR(estTotal);
    document.getElementById("metric-days").textContent = String(days.length);
    document.getElementById("metric-pace").textContent = req.travel_pace || "Moderate";

    const latencyText = data.latency_ms ? ` (${Math.round(data.latency_ms)} ms)` : "";
    const modelText = data.llm_meta?.model ? ` • ${data.llm_meta.model}` : "";
    const tokIn = data.llm_meta?.input_tokens;
    const tokOut = data.llm_meta?.output_tokens;
    const tokText = tokIn && tokOut ? ` • ${tokIn}/${tokOut} tok` : "";
    document.getElementById("metric-provider").textContent = `${used}${modelText}${tokText}${latencyText}`;

    const deltaEl = document.getElementById("budget-delta");
    deltaEl.textContent = `${formatINR(Math.abs(delta))} ${delta >= 0 ? "under target" : "over target"}`;
    deltaEl.classList.toggle("over", delta < 0);

    const barEl = document.getElementById("budget-bar");
    barEl.style.width = `${pct}%`;
    barEl.classList.toggle("over", delta < 0);

    document.getElementById("budget-caption").textContent =
      `Estimated spend ${formatINR(estTotal)} vs soft target ${formatINR(target)} (${pct}% of budget).`;

    const tabsEl = document.getElementById("day-tabs");
    tabsEl.innerHTML = "";
    days.forEach((d, idx) => {
      const tab = document.createElement("button");
      tab.type = "button";
      tab.role = "tab";
      tab.className = "day-tab" + (idx === 0 ? " active" : "");
      tab.textContent = `Day ${d.day || idx + 1}`;
      tab.addEventListener("click", () => {
        Array.from(tabsEl.children).forEach((el, i) => el.classList.toggle("active", i === idx));
        renderDayPanel(days, idx);
      });
      tabsEl.appendChild(tab);
    });
    renderDayPanel(days, 0);
    renderAuditDrawer(data);

    resultsSection.classList.remove("hidden");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  window.TravelRender = {
    renderStatusPills,
    syncProviderSelector,
    getSubmitButtonLabel,
    renderRecommendations,
    renderDestinationIntel,
    renderPlanResults,
  };
})();
