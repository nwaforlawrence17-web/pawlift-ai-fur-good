---
trigger: model_decision
description: Rules for mobile-first Jinja2/Tailwind/Alpine UI, client-side Canvas cards, and simulated sandbox disclosures.
---

# Frontend, UX & Operating Budget Rules

1. **Zero Build-Chain Bloat:** Use Jinja2 templates + Tailwind CSS + Alpine.js + native HTML5 Canvas. Do not introduce Node/React/Next.js build pipelines.
2. **Client-Side Card Rendering:** Render shareable Pet Collector Cards and CareCard QR graphics 100% client-side in HTML5 Canvas (`$0` server image-generation cost).
3. **Mobile-First Responsive Range:** Every page (`/`, `/studio`, `/submit`, `/widget-demo`, `/carecard`, `/impact`) must render cleanly from `390px` mobile viewports up to `1440px` desktop without horizontal overflow.
4. **Mandatory Sandbox Disclosure:** Every donation modal, sponsor match action, CareCard checkout, and digital receipt MUST prominently show a `"Simulated Sandbox (No Real Charge)"` badge and itemized modeled fee breakdown.
5. **Runtime Cost Efficiency:** Keep server responses lightweight and measure real RAM/latency telemetry for `/impact` so operating cost per 1,000 MAU remains transparent and minimal.
