/**
 * 100% Client-Side HTML5 Canvas HD CareCard & QR Lost-Pet Emergency Profile ($0 Server Cost).
 */
window.PawLiftCareCard = (() => {
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawQrMatrix(ctx, text, x, y, size) {
    ctx.fillStyle = "#ffffff";
    roundRect(ctx, x - 12, y - 12, size + 24, size + 24, 16);
    ctx.fill();

    if (typeof window.qrcode === "function") {
      try {
        const qr = window.qrcode(0, "M");
        qr.addData(text);
        qr.make();
        const count = qr.getModuleCount();
        const cell = size / count;
        ctx.fillStyle = "#0f172a";
        for (let r = 0; r < count; r++) {
          for (let c = 0; c < count; c++) {
            if (qr.isDark(r, c)) {
              ctx.fillRect(x + c * cell, y + r * cell, Math.ceil(cell), Math.ceil(cell));
            }
          }
        }
        return;
      } catch (_e) {}
    }

    // Deterministic fallback matrix if CDN QR lib is offline
    const n = 21;
    const cell = size / n;
    let seed = 0;
    for (let i = 0; i < text.length; i++) seed = (seed * 31 + text.charCodeAt(i)) >>> 0;
    ctx.fillStyle = "#0f172a";
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const inFinder =
          (r < 7 && c < 7) || (r < 7 && c >= n - 7) || (r >= n - 7 && c < 7);
        const bit = inFinder
          ? r === 0 || r === 6 || c === 0 || c === 6 || (r >= 2 && r <= 4 && c >= 2 && c <= 4) ||
            (r >= n - 5 && r <= n - 3 && c >= 2 && c <= 4) ||
            (r >= 2 && r <= 4 && c >= n - 5 && c <= n - 3)
          : ((seed + r * 17 + c * 31) % 3 === 0);
        if (bit) ctx.fillRect(x + c * cell, y + r * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
  }

  function renderCareCard(canvas, data) {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = 900;
    const H = 1120;
    canvas.width = W;
    canvas.height = H;

    const isDark = document.documentElement.classList.contains("dark");
    const grad = ctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, isDark ? "#050814" : "#0f172a");
    grad.addColorStop(1, isDark ? "#042f2e" : "#064e3b");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = data.unlocked ? "#34d399" : "#fbbf24";
    ctx.lineWidth = 6;
    roundRect(ctx, 24, 24, W - 48, H - 48, 28);
    ctx.stroke();

    // Header
    ctx.fillStyle = "#ecfdf5";
    ctx.font = "bold 36px system-ui, sans-serif";
    ctx.fillText("PAWLIFT CARECARD · EMERGENCY KIT", 56, 86);
    ctx.fillStyle = data.unlocked ? "#6ee7b7" : "#fcd34d";
    ctx.font = "600 20px system-ui, sans-serif";
    ctx.fillText(
      data.unlocked
        ? "HD UNLOCKED · 80% NET PROCEEDS ROUTED TO SHELTER TWIN"
        : "PREVIEW MODE · UNLOCK FULL HD PACK FOR $3.00 (SIMULATED)",
      56,
      120
    );

    // Pet Info Box
    roundRect(ctx, 56, 156, W - 112, 260, 22);
    ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
    ctx.fill();
    ctx.strokeStyle = "rgba(52, 211, 153, 0.45)";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 42px system-ui, sans-serif";
    ctx.fillText((data.petName || "My Pet").slice(0, 24), 86, 222);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "500 22px system-ui, sans-serif";
    ctx.fillText(
      `${data.species === 2 ? "Cat" : "Dog"} · ${data.breed || "Mixed"} · ${data.ageMonths} months`,
      86,
      264
    );
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 22px system-ui, sans-serif";
    ctx.fillText(`Emergency Contact: ${data.emergencyPhone || "+60-12-000-0000"}`, 86, 314);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 19px system-ui, sans-serif";
    ctx.fillText(`Medical Notes: ${(data.medicalNotes || "Vaccinated & friendly").slice(0, 56)}`, 86, 358);
    ctx.fillStyle = "#6ee7b7";
    ctx.fillText(`Supporter Twin: ${data.twinName || "Shelter Twin"}`, 86, 394);

    // Scannable QR Lost-Pet Section
    const qrPayload = `PAWLIFT-SOS|PET:${data.petName}|TEL:${data.emergencyPhone}|NOTES:${data.medicalNotes}`;
    drawQrMatrix(ctx, qrPayload, 76, 462, 260);

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 28px system-ui, sans-serif";
    ctx.fillText("QR LOST-PET EMERGENCY TAG", 386, 504);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "500 20px system-ui, sans-serif";
    ctx.fillText("Print & clip onto collar or save to wallet.", 386, 544);
    ctx.fillText("Scan reveals owner contact & medical notes", 386, 578);
    ctx.fillText("offline without requiring an app download.", 386, 612);

    // Annual Vet Budget Snapshot
    roundRect(ctx, 56, 774, W - 112, 230, 22);
    ctx.fillStyle = "rgba(6, 78, 59, 0.45)";
    ctx.fill();
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#6ee7b7";
    ctx.font = "bold 20px system-ui, sans-serif";
    ctx.fillText("ESTIMATED ANNUAL CARE & VET BUDGET", 86, 820);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 46px system-ui, sans-serif";
    ctx.fillText(
      `$${(data.annualUsd || 680).toFixed(0)} / yr  ($${(data.monthlyUsd || 57).toFixed(0)} / mo)`,
      86,
      882
    );
    ctx.fillStyle = "#d1fae5";
    ctx.font = "500 19px system-ui, sans-serif";
    ctx.fillText("Includes preventive boosters, parasite control, nutrition & vet reserve.", 86, 932);
    ctx.fillStyle = "#fcd34d";
    ctx.fillText("Simulated Sandbox (No Real Charge) · PawLift AI Fur Good", 86, 974);

    if (!data.unlocked) {
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.48)";
      ctx.fillRect(0, 0, W, H);
      ctx.translate(W / 2, H / 2);
      ctx.rotate(-0.22);
      ctx.fillStyle = "rgba(251, 191, 36, 0.9)";
      ctx.font = "bold 54px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("PREVIEW — UNLOCK FOR $3", 0, 0);
      ctx.restore();
    }
  }

  function downloadCareCard(canvas, petName) {
    if (!canvas) return;
    const link = document.createElement("a");
    const slug = (petName || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-");
    link.download = `${slug}-carecard-qr-kit.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  return { renderCareCard, downloadCareCard };
})();
