/**
 * 100% Client-Side HTML5 Canvas Pet Collector Card Renderer ($0 Server Cost).
 */
window.PawLiftCard = (() => {
  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  async function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = (err) => reject(err);
      img.src = src;
    });
  }

  async function renderCollectorCard(canvas, payload) {
    if (!canvas || !payload) return;
    const ctx = canvas.getContext("2d");
    const W = 720;
    const H = 960;
    canvas.width = W;
    canvas.height = H;

    const isDark = document.documentElement.classList.contains("dark");

    // Warm collectible gradient frame (deep cyber-neon in dark mode)
    const bgGrad = ctx.createLinearGradient(0, 0, W, H);
    if (isDark) {
      bgGrad.addColorStop(0, "#050814");
      bgGrad.addColorStop(0.5, "#0d1630");
      bgGrad.addColorStop(1, "#042f2e");
    } else {
      bgGrad.addColorStop(0, "#0f172a");
      bgGrad.addColorStop(0.55, "#1e293b");
      bgGrad.addColorStop(1, "#064e3b");
    }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, W, H);

    // Outer neon border
    ctx.save();
    if (isDark) {
      ctx.shadowColor = "#22d3ee";
      ctx.shadowBlur = 18;
    }
    ctx.strokeStyle = isDark ? "#22d3ee" : "#34d399";
    ctx.lineWidth = 6;
    drawRoundedRect(ctx, 20, 20, W - 40, H - 40, 28);
    ctx.stroke();
    ctx.restore();

    // Header bar
    ctx.fillStyle = "#ecfdf5";
    ctx.font = "bold 30px system-ui, -apple-system, sans-serif";
    ctx.fillText("PAWLIFT COLLECTOR CARD", 48, 76);

    ctx.fillStyle = "#6ee7b7";
    ctx.font = "600 18px system-ui, -apple-system, sans-serif";
    ctx.fillText("AI FUR GOOD · CPU PAWSCORE EDITION", 48, 106);

    // PawScore badge top-right
    drawRoundedRect(ctx, W - 186, 36, 138, 86, 18);
    ctx.fillStyle = "#10b981";
    ctx.fill();
    ctx.fillStyle = "#06281e";
    ctx.font = "bold 14px system-ui, -apple-system, sans-serif";
    ctx.fillText("PAWSCORE", W - 154, 58);
    ctx.font = "bold 32px system-ui, -apple-system, sans-serif";
    const scoreText = `${Math.round(payload.pawpularity_display)}/100`;
    ctx.fillText(scoreText, W - 170, 92);
    ctx.font = "600 11px system-ui, -apple-system, sans-serif";
    ctx.fillText("PETFINDER AVG ~38", W - 170, 111);

    // Pet Portrait container
    const imgX = 48;
    const imgY = 134;
    const imgW = W - 96;
    const imgH = 440;
    ctx.save();
    drawRoundedRect(ctx, imgX, imgY, imgW, imgH, 24);
    ctx.clip();
    ctx.fillStyle = "#334155";
    ctx.fillRect(imgX, imgY, imgW, imgH);

    if (payload.imageDataUrl) {
      try {
        const img = await loadImage(payload.imageDataUrl);
        const scale = Math.max(imgW / img.width, imgH / img.height);
        const drawW = img.width * scale;
        const drawH = img.height * scale;
        const dx = imgX + (imgW - drawW) / 2;
        const dy = imgY + (imgH - drawH) / 2;
        ctx.drawImage(img, dx, dy, drawW, drawH);
      } catch (_e) {
        // Fallback text inside portrait box
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "600 22px system-ui, sans-serif";
        ctx.fillText("Pet Portrait Preview", imgX + 200, imgY + 220);
      }
    }
    ctx.restore();

    // Pet Name Banner
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 38px system-ui, -apple-system, sans-serif";
    const petName = (payload.pet_name || "My Pet").slice(0, 24);
    ctx.fillText(petName, 48, 628);

    // Composition highlights pills
    const activeFlags = (payload.composition_flags || [])
      .filter((f) => (f.name === "Blur" ? !f.active : f.active))
      .slice(0, 4)
      .map((f) => (f.name === "Blur" ? "Crisp Focus" : f.name));
    if (activeFlags.length === 0) activeFlags.push("Candid Moment");

    let pillX = 48;
    const pillY = 648;
    ctx.font = "600 17px system-ui, -apple-system, sans-serif";
    activeFlags.forEach((label) => {
      const tw = ctx.measureText(label).width + 28;
      if (pillX + tw < W - 48) {
        drawRoundedRect(ctx, pillX, pillY, tw, 36, 18);
        ctx.fillStyle = "rgba(16, 185, 129, 0.22)";
        ctx.fill();
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = "#d1fae5";
        ctx.fillText(label, pillX + 14, pillY + 24);
        pillX += tw + 12;
      }
    });

    // Shelter Twin callout card
    const twin = payload.shelter_twin || {};
    drawRoundedRect(ctx, 48, 712, W - 96, 166, 20);
    ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
    ctx.fill();
    ctx.strokeStyle = "rgba(251, 191, 36, 0.65)";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 16px system-ui, -apple-system, sans-serif";
    ctx.fillText("INVISIBLE GEM SHELTER TWIN MATCH", 72, 748);

    ctx.fillStyle = "#f8fafc";
    ctx.font = "bold 28px system-ui, -apple-system, sans-serif";
    const simPct = Math.round((twin.cosine_similarity || 0.8) * 100);
    ctx.fillText(`${twin.name || "Rescue Twin"} (${simPct}% visual match)`, 72, 788);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "500 18px system-ui, -apple-system, sans-serif";
    ctx.fillText(
      `${twin.breed1 || "Mixed Breed"} · ${twin.shelter_name || "Partner Shelter"}`,
      72,
      822
    );

    const basePct = Math.round((twin.baseline_adoption_prob || 0.25) * 100);
    const projPct = Math.round((twin.projected_adoption_prob || 0.55) * 100);
    ctx.fillStyle = "#6ee7b7";
    ctx.font = "600 18px system-ui, -apple-system, sans-serif";
    ctx.fillText(`Full-Care Target (All Bounties): ${basePct}% -> ${projPct}%`, 72, 856);

    // Footer disclosure
    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 15px system-ui, -apple-system, sans-serif";
    ctx.fillText(
      "Rendered 100% locally via HTML5 Canvas ($0 server cost) · Simulated Sandbox",
      48,
      916
    );
  }

  function downloadCollectorCard(canvas, petName) {
    if (!canvas) return;
    const safeName = (petName || "pawlift-card")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    const link = document.createElement("a");
    link.download = `${safeName || "pawlift"}-collector-card.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  }

  return {
    renderCollectorCard,
    downloadCollectorCard,
  };
})();
