(() => {
  const HISTORY_KEY = "ai_travel_architect_recent_v1";

  function formatINR(num) {
    const val = Number(num);
    if (!Number.isFinite(val)) return "₹0";
    return "₹" + Math.round(val).toLocaleString("en-IN");
  }

  function extractErrorDetail(body, fallback) {
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail) && body.detail[0]?.msg) return body.detail[0].msg;
    return fallback;
  }

  function itineraryToMarkdown(data) {
    const req = data.request || {};
    const itin = data.itinerary || {};
    const lines = [
      `# ${req.origin} → ${req.destination} (${req.duration_days} Days)`,
      `**Engine:** ${data.provider_used} | **Estimated Total:** ${formatINR(itin.estimated_total_cost)} (Target: ${formatINR(req.budget_target_inr)})`,
      `**Conditions:** ${itin.current_conditions_summary || ""}`,
      "",
    ];
    (itin.days || []).forEach((d) => {
      lines.push(`## Day ${d.day}: ${d.zone}`);
      lines.push(`- **Stay:** ${d.accommodation}`);
      lines.push(`- **09:00 AM Morning:** ${d.morning_activity} — ${d.morning_description}`);
      lines.push(`- **12:30 PM Lunch:** ${d.lunch}`);
      lines.push(`- **02:00 PM Afternoon:** ${d.afternoon_activity}`);
      lines.push(`- **05:00 PM Buffer:** ${d.buffer_plan}`);
      lines.push(`- **07:00 PM Evening:** ${d.evening_activity}`);
      lines.push(`- **Day Total:** ${formatINR(d.estimated_total_day_cost)}`);
      lines.push(`- **Pro-Tip:** ${d.pro_tip}`);
      lines.push("");
    });
    return lines.join("\n");
  }

  function loadHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function saveHistoryItem(data) {
    try {
      const existing = loadHistory();
      const entry = {
        id: Date.now(),
        label: `${data.request?.destination || "Trip"} (${data.request?.duration_days || 0}d)`,
        sub: `${formatINR(data.itinerary?.estimated_total_cost)} • ${data.provider_used}`,
        data,
      };
      const updated = [entry, ...existing].slice(0, 5);
      localStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
    } catch {
      // Ignore storage quota errors
    }
  }

  async function postJson(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await resp.json().catch(() => ({}));
    return { ok: resp.ok, status: resp.status, body };
  }

  async function fetchHealth() {
    const resp = await fetch("/api/health");
    return resp.ok ? resp.json() : null;
  }

  async function fetchRecommendations(origin) {
    const resp = await fetch("/api/recommendations?origin=" + encodeURIComponent(origin || ""));
    if (!resp.ok) return [];
    const data = await resp.json();
    return data.recommendations || [];
  }

  window.TravelAPI = {
    formatINR,
    extractErrorDetail,
    itineraryToMarkdown,
    loadHistory,
    saveHistoryItem,
    fetchHealth,
    fetchRecommendations,
    generatePlan: (payload) => postJson("/api/plan", payload),
    extractIntel: (payload) => postJson("/api/extract", payload),
    refinePlan: (payload) => postJson("/api/plan/refine", payload),
  };
})();
