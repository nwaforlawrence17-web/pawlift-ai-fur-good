/**
 * PawLift 1-Line Embeddable PetFinder.my Widget (<script src="/embed/pawlift-widget.js" data-pet-id="...">)
 * Uses isolated Shadow DOM so host listing styles never conflict.
 */
(() => {
  const currentScript = document.currentScript;

  function resolveOrigin(scriptEl) {
    if (scriptEl && scriptEl.src) {
      try {
        return new URL(scriptEl.src).origin;
      } catch (_e) {}
    }
    return window.location.origin;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function mountWidget(hostEl, petRef, origin) {
    if (!hostEl || !petRef) return;
    const shadow = hostEl.shadowRoot || hostEl.attachShadow({ mode: "open" });
    shadow.innerHTML = `<div style="font-family:system-ui,-apple-system,sans-serif;padding:14px;border:1px solid #cbd5e1;border-radius:14px;background:#ffffff;color:#0f172a;font-size:13px;">Loading PawLift Counterfactual Widget...</div>`;

    try {
      const res = await fetch(`${origin}/api/widget/pet/${encodeURIComponent(petRef)}`);
      if (!res.ok) {
        shadow.innerHTML = `<div style="font-family:system-ui,sans-serif;padding:12px;border:1px solid #fecdd3;border-radius:12px;background:#fff1f2;color:#9f1239;font-size:12px;">PawLift widget: pet '${escapeHtml(petRef)}' not found or quarantined.</div>`;
        return;
      }
      const data = await res.json();
      const basePct = Math.round((data.baseline_adoption_prob || 0) * 100);
      const projPct = Math.round((data.projected_adoption_prob || 0) * 100);
      const liftPct = Math.max(0, projPct - basePct);
      const bounty = data.top_bounty;
      const fundedPct = bounty
        ? Math.min(100, Math.round((bounty.funded_amount_cents / bounty.target_amount_cents) * 100))
        : 100;

      shadow.innerHTML = `
        <style>
          .pl-card { font-family: system-ui, -apple-system, sans-serif; border: 1.5px solid #10b981; border-radius: 16px; padding: 16px; background: linear-gradient(135deg, #f0fdf4 0%, #ffffff 100%); color: #0f172a; box-shadow: 0 6px 20px rgba(15, 23, 42, 0.07); max-width: 420px; }
          .pl-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
          .pl-brand { font-weight: 800; font-size: 13px; color: #065f46; display: flex; align-items: center; gap: 6px; }
          .pl-badge { font-size: 10px; font-weight: 700; background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; padding: 2px 8px; border-radius: 999px; }
          .pl-odds { background: #ffffff; border: 1px solid #d1fae5; border-radius: 12px; padding: 10px 12px; margin-bottom: 12px; }
          .pl-odds-row { display: flex; justify-content: space-between; align-items: baseline; font-size: 12px; color: #475569; margin-bottom: 4px; }
          .pl-odds-val { font-size: 16px; font-weight: 800; color: #047857; }
          .pl-bounty-title { font-size: 13px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
          .pl-bounty-desc { font-size: 12px; color: #475569; margin-bottom: 8px; line-height: 1.4; }
          .pl-bar-wrap { width: 100%; height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-bottom: 10px; }
          .pl-bar-fill { height: 100%; background: #10b981; border-radius: 999px; }
          .pl-cta { display: block; text-align: center; background: #059669; color: #ffffff; text-decoration: none; font-weight: 700; font-size: 13px; padding: 10px 14px; border-radius: 10px; }
          .pl-cta:hover { background: #047857; }
        </style>
        <div class="pl-card">
          <div class="pl-top">
            <span class="pl-brand">🐾 PawLift Adoption Booster</span>
            <span class="pl-badge">Simulated Sandbox</span>
          </div>
          <div class="pl-odds">
            <div class="pl-odds-row">
              <span>${escapeHtml(data.name)} · Full-Care Target (All Bounties)</span>
              <span style="color:#047857;font-weight:700;">+${liftPct}% Total Lift</span>
            </div>
            <div class="pl-odds-val">${basePct}% → ${projPct}%</div>
          </div>
          ${
            bounty
              ? `
                <div class="pl-bounty-title">Top Single Bounty: ${escapeHtml(bounty.title)} ($${(bounty.target_amount_cents / 100).toFixed(2)} · +${Math.round((bounty.delta_prob || 0) * 100)}%)</div>
                <div class="pl-bounty-desc">${escapeHtml(bounty.explanation_text)}</div>
                <div class="pl-bar-wrap"><div class="pl-bar-fill" style="width:${fundedPct}%"></div></div>
              `
              : `<div class="pl-bounty-desc">All current micro-bounties funded!</div>`
          }
          <a class="pl-cta" href="${origin}/?pet=${encodeURIComponent(data.external_pet_id || data.pet_id)}" target="_top">
            Fund Lift Bounty on PawLift →
          </a>
        </div>
      `;
    } catch (_err) {
      shadow.innerHTML = `<div style="font-family:system-ui,sans-serif;padding:12px;border:1px solid #fecdd3;border-radius:12px;background:#fff1f2;color:#9f1239;font-size:12px;">Unable to load PawLift widget.</div>`;
    }
  }

  window.PawLiftWidget = {
    mount(container, petRef) {
      mountWidget(container, petRef, window.location.origin);
    },
  };

  if (currentScript) {
    const petId = currentScript.getAttribute("data-pet-id");
    if (petId) {
      const container = document.createElement("div");
      container.className = "pawlift-embed-root";
      currentScript.parentNode.insertBefore(container, currentScript.nextSibling);
      mountWidget(container, petId, resolveOrigin(currentScript));
    }
  }
})();
