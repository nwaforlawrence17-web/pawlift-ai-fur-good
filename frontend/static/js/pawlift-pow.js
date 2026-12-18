/**
 * PawLift invisible client-side JS hashcash Proof-of-Work solver & helper.
 * Zero server cost, solves ~12-bit SHA-256 challenges in <10 ms via Web Crypto.
 */
window.PawLiftSecurity = (() => {
  function getDeviceFingerprint() {
    let fp = sessionStorage.getItem("pawlift_fp");
    if (!fp) {
      const raw = [
        navigator.userAgent || "ua",
        screen.width + "x" + screen.height,
        Intl.DateTimeFormat().resolvedOptions().timeZone || "utc",
        Math.random().toString(36).slice(2, 10),
      ].join("|");
      fp = btoa(unescape(encodeURIComponent(raw))).slice(0, 32);
      sessionStorage.setItem("pawlift_fp", fp);
    }
    return fp;
  }

  function meetsDifficulty(bytes, difficultyBits) {
    const fullBytes = Math.floor(difficultyBits / 8);
    const remBits = difficultyBits % 8;
    for (let i = 0; i < fullBytes; i++) {
      if (bytes[i] !== 0) return false;
    }
    if (remBits > 0) {
      const mask = (0xff << (8 - remBits)) & 0xff;
      if ((bytes[fullBytes] & mask) !== 0) return false;
    }
    return true;
  }

  async function solvePowChallenge() {
    const res = await fetch("/api/security/pow-challenge");
    if (!res.ok) {
      throw new Error("Failed to obtain proof-of-work challenge.");
    }
    const data = await res.json();
    const enc = new TextEncoder();
    let nonce = 0;
    while (true) {
      const candidate = String(nonce);
      const buf = await crypto.subtle.digest(
        "SHA-256",
        enc.encode(`${data.challenge}:${candidate}`)
      );
      const bytes = new Uint8Array(buf);
      if (meetsDifficulty(bytes, data.difficulty_bits)) {
        return {
          pow_challenge: data.challenge,
          pow_nonce: candidate,
          pow_signature: data.signature,
        };
      }
      nonce += 1;
    }
  }

  function newIdempotencyKey(prefix = "pl") {
    if (crypto.randomUUID) {
      return `${prefix}-${crypto.randomUUID()}`;
    }
    return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  }

  return {
    getDeviceFingerprint,
    solvePowChallenge,
    newIdempotencyKey,
  };
})();

window.PawLiftFX = (() => {
  function celebrate() {
    const canvas = document.createElement("canvas");
    canvas.style.cssText =
      "position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:9999;";
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    document.body.appendChild(canvas);
    const ctx = canvas.getContext("2d");
    const colors = ["#10b981", "#22d3ee", "#fbbf24", "#f472b6", "#34d399"];
    const pieces = Array.from({ length: 55 }, () => ({
      x: canvas.width * (0.2 + Math.random() * 0.6),
      y: canvas.height * 0.45,
      vx: (Math.random() - 0.5) * 10,
      vy: -6 - Math.random() * 8,
      size: 5 + Math.random() * 6,
      color: colors[Math.floor(Math.random() * colors.length)],
      life: 0,
    }));

    function frame() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      let alive = false;
      for (const p of pieces) {
        p.x += p.vx;
        p.y += p.vy;
        p.vy += 0.35;
        p.life += 1;
        if (p.life < 65) {
          alive = true;
          ctx.globalAlpha = Math.max(0, 1 - p.life / 65);
          ctx.fillStyle = p.color;
          ctx.fillRect(p.x, p.y, p.size, p.size);
        }
      }
      if (alive) {
        requestAnimationFrame(frame);
      } else {
        canvas.remove();
      }
    }
    requestAnimationFrame(frame);
  }

  return { celebrate };
})();

window.PawLiftMedia = (() => {
  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function _readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = (e) => resolve(e.target.result);
      reader.onerror = () => reject(new Error("Could not read file preview."));
      reader.readAsDataURL(file);
    });
  }

  function _decodeDataUrlToImage(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = async () => {
        try {
          if (typeof img.decode === "function") {
            await img.decode();
          }
        } catch (_e) {
          // onload already completed
        }
        resolve(img);
      };
      img.onerror = () => reject(new Error("Could not decode image in browser."));
      img.src = dataUrl;
    });
  }

  function _canvasHasRenderedContent(ctx, width, height) {
    try {
      // Sample center & 5x5 grid points to detect Android GPU blank/all-white canvas frames
      let minVal = 255;
      let maxVal = 0;
      let hasOpaque = false;
      for (let gy = 1; gy <= 5; gy++) {
        for (let gx = 1; gx <= 5; gx++) {
          const px = Math.min(width - 1, Math.floor((width * gx) / 6));
          const py = Math.min(height - 1, Math.floor((height * gy) / 6));
          const d = ctx.getImageData(px, py, 1, 1).data;
          if (d[3] > 0) hasOpaque = true;
          const lum = Math.min(d[0], d[1], d[2]);
          const hi = Math.max(d[0], d[1], d[2]);
          if (lum < minVal) minVal = lum;
          if (hi > maxVal) maxVal = hi;
        }
      }
      return hasOpaque && (maxVal - minVal > 4 || minVal < 245);
    } catch (_e) {
      return true;
    }
  }

  async function preparePhotoForUpload(
    file,
    { maxEdge = 1024, quality = 0.85, maxServerBytes = 5 * 1024 * 1024 } = {}
  ) {
    if (!file) {
      return { ok: false, error: "Please choose an image file." };
    }

    let originalDataUrl = null;
    try {
      originalDataUrl = await _readFileAsDataUrl(file);
    } catch (_e) {
      if (file.size > maxServerBytes) {
        return {
          ok: false,
          error: "File exceeds the 5 MB limit and could not be read.",
        };
      }
      return {
        ok: true,
        file,
        dataUrl: null,
        compressed: false,
        originalBytes: file.size,
        finalBytes: file.size,
        note: "",
      };
    }

    let img = null;
    try {
      img = await _decodeDataUrlToImage(originalDataUrl);
    } catch (_e) {
      if (file.size > maxServerBytes) {
        return {
          ok: false,
          error: "File exceeds the 5 MB limit and could not be compressed in browser.",
        };
      }
      return {
        ok: true,
        file,
        dataUrl: originalDataUrl,
        compressed: false,
        originalBytes: file.size,
        finalBytes: file.size,
        note: "",
      };
    }

    const width = img.naturalWidth || img.width || 1;
    const height = img.naturalHeight || img.height || 1;
    const longest = Math.max(width, height, 1);
    const supportedDirectType =
      file.type === "image/jpeg" || file.type === "image/png" || file.type === "image/webp";

    // Keep already-compact supported images within 1024px untouched to preserve crispness
    if (longest <= maxEdge && supportedDirectType && file.size <= 750 * 1024) {
      return {
        ok: true,
        file,
        dataUrl: originalDataUrl,
        compressed: false,
        originalBytes: file.size,
        finalBytes: file.size,
        width,
        height,
        note: `Ready: ${formatBytes(file.size)} (${width}×${height})`,
      };
    }

    try {
      const scale = longest > maxEdge ? maxEdge / longest : 1;
      const targetW = Math.max(1, Math.round(width * scale));
      const targetH = Math.max(1, Math.round(height * scale));

      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, 0, 0, targetW, targetH);

      // Guard against Android Chrome blank/all-white canvas draw failures
      if (!_canvasHasRenderedContent(ctx, targetW, targetH) && file.size <= maxServerBytes && supportedDirectType) {
        return {
          ok: true,
          file,
          dataUrl: originalDataUrl,
          compressed: false,
          originalBytes: file.size,
          finalBytes: file.size,
          width,
          height,
          note: `Ready: ${formatBytes(file.size)} (${width}×${height})`,
        };
      }

      // Composite opaque white behind transparent areas only if PNG/WEBP has alpha
      if (file.type === "image/png" || file.type === "image/webp") {
        ctx.globalCompositeOperation = "destination-over";
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, targetW, targetH);
        ctx.globalCompositeOperation = "source-over";
      }

      const blob = await new Promise((resolve) =>
        canvas.toBlob((b) => resolve(b), "image/jpeg", quality)
      );

      if (!blob) {
        throw new Error("Canvas JPEG encoding failed.");
      }

      const keepOriginal =
        (scale === 1 && supportedDirectType && file.size <= blob.size) ||
        (blob.size < 4096 && file.size > 20480 && file.size <= maxServerBytes && supportedDirectType);

      const finalFile = keepOriginal
        ? file
        : new File(
            [blob],
            `${(file.name || "pet-photo").replace(/\.[^/.]+$/, "")}.jpg`,
            { type: "image/jpeg", lastModified: Date.now() }
          );

      if (finalFile.size > maxServerBytes) {
        return {
          ok: false,
          error: "Compressed photo still exceeds the 5 MB server limit.",
        };
      }

      const dataUrl = keepOriginal
        ? originalDataUrl
        : canvas.toDataURL("image/jpeg", quality);

      const note = keepOriginal
        ? `Ready: ${formatBytes(finalFile.size)} (${width}×${height})`
        : `Optimized on device: ${formatBytes(file.size)} → ${formatBytes(finalFile.size)} (${targetW}×${targetH} JPEG)`;

      return {
        ok: true,
        file: finalFile,
        dataUrl,
        compressed: !keepOriginal,
        originalBytes: file.size,
        finalBytes: finalFile.size,
        width: keepOriginal ? width : targetW,
        height: keepOriginal ? height : targetH,
        note,
      };
    } catch (_err) {
      if (file.size > maxServerBytes) {
        return {
          ok: false,
          error: "File exceeds the 5 MB limit. Please choose a smaller photo.",
        };
      }
      return {
        ok: true,
        file,
        dataUrl: originalDataUrl,
        compressed: false,
        originalBytes: file.size,
        finalBytes: file.size,
        note: "",
      };
    }
  }

  return { formatBytes, preparePhotoForUpload };
})();

window.PawLiftCamera = (() => {
  function openSnapshotModal({ onCapture, onError } = {}) {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      onError?.("Live camera is not supported in this browser — use Take Photo or Choose Photo instead.");
      return;
    }

    let activeStream = null;
    let facingMode = "environment";

    const overlay = document.createElement("div");
    overlay.style.cssText =
      "position:fixed;inset:0;z-index:9998;background:rgba(2,6,23,0.88);backdrop-filter:blur(4px);display:flex;align-items:center;justify-content:center;padding:16px;";

    overlay.innerHTML = `
      <div style="width:100%;max-width:440px;background:#0f172a;border:1px solid rgba(52,211,153,0.35);border-radius:20px;overflow:hidden;color:#f8fafc;box-shadow:0 20px 50px rgba(0,0,0,0.6);">
        <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid rgba(148,163,184,0.2);">
          <div style="font-weight:800;font-size:14px;">🎥 Live Pet Camera</div>
          <div style="display:flex;gap:8px;align-items:center;">
            <button type="button" data-cam-flip style="background:#1e293b;border:1px solid #334155;color:#e2e8f0;border-radius:8px;padding:5px 10px;font-size:12px;font-weight:700;cursor:pointer;">🔄 Flip</button>
            <button type="button" data-cam-close style="background:transparent;border:none;color:#94a3b8;font-size:18px;font-weight:700;cursor:pointer;padding:2px 6px;">✕</button>
          </div>
        </div>
        <div style="position:relative;background:#020617;aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;overflow:hidden;">
          <video autoplay playsinline muted style="width:100%;height:100%;object-fit:cover;"></video>
          <div style="position:absolute;inset:14%;border:2px dashed rgba(52,211,153,0.55);border-radius:16px;pointer-events:none;"></div>
          <div data-cam-status style="position:absolute;bottom:10px;left:50%;transform:translateX(-50%);background:rgba(2,6,23,0.75);padding:4px 10px;border-radius:999px;font-size:11px;color:#a7f3d0;">Keep pet’s eyes at level</div>
        </div>
        <div style="padding:14px 16px;display:flex;gap:10px;">
          <button type="button" data-cam-cancel style="flex:1;background:#1e293b;border:1px solid #334155;color:#cbd5e1;border-radius:12px;padding:10px;font-size:13px;font-weight:700;cursor:pointer;">Cancel</button>
          <button type="button" data-cam-snap style="flex:2;background:#10b981;border:none;color:#022c22;border-radius:12px;padding:10px;font-size:13px;font-weight:800;cursor:pointer;">📸 Capture Snapshot</button>
        </div>
      </div>
    `;

    const videoEl = overlay.querySelector("video");
    const statusEl = overlay.querySelector("[data-cam-status]");
    const snapBtn = overlay.querySelector("[data-cam-snap]");
    const flipBtn = overlay.querySelector("[data-cam-flip]");
    const closeBtn = overlay.querySelector("[data-cam-close]");
    const cancelBtn = overlay.querySelector("[data-cam-cancel]");

    function stopStream() {
      if (activeStream) {
        activeStream.getTracks().forEach((track) => track.stop());
        activeStream = null;
      }
    }

    function cleanup() {
      stopStream();
      window.removeEventListener("keydown", onKeyDown);
      overlay.remove();
    }

    function onKeyDown(e) {
      if (e.key === "Escape") cleanup();
    }

    async function startStream() {
      stopStream();
      if (statusEl) statusEl.textContent = "Starting camera...";
      try {
        activeStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 960 } },
          audio: false,
        });
        videoEl.srcObject = activeStream;
        await videoEl.play().catch(() => {});
        if (statusEl) statusEl.textContent = "Keep pet’s eyes at level";
      } catch (err) {
        cleanup();
        const msg =
          err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")
            ? "Camera permission denied. You can still use Take Photo or Choose Photo."
            : "Could not access live camera (requires HTTPS or localhost). Use Take Photo or Choose Photo instead.";
        onError?.(msg);
      }
    }

    flipBtn.addEventListener("click", () => {
      facingMode = facingMode === "environment" ? "user" : "environment";
      startStream();
    });

    closeBtn.addEventListener("click", cleanup);
    cancelBtn.addEventListener("click", cleanup);
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) cleanup();
    });

    snapBtn.addEventListener("click", () => {
      const vw = videoEl.videoWidth || 640;
      const vh = videoEl.videoHeight || 480;
      if (!vw || !vh) {
        onError?.("Camera frame not ready yet. Please try again.");
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = vw;
      canvas.height = vh;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, vw, vh);
      canvas.toBlob(
        (blob) => {
          cleanup();
          if (!blob) {
            onError?.("Failed to capture snapshot.");
            return;
          }
          const file = new File([blob], `camera-snap-${Date.now()}.jpg`, {
            type: "image/jpeg",
            lastModified: Date.now(),
          });
          onCapture?.(file);
        },
        "image/jpeg",
        0.9
      );
    });

    window.addEventListener("keydown", onKeyDown);
    document.body.appendChild(overlay);
    startStream();
  }

  return { openSnapshotModal };
})();
