---
version: 1.0
name: RoboData Obsidian Workstation Design System
applies_to: frontend/src/**
---

# RoboData DESIGN.md

Visual and micro-motion constitution for **RoboData Workbench** (`v2.6+`). Any AI agent or engineer modifying Studio UI must follow these tokens and guardrails so every panel stays coherent, calm, and unmistakably hardware-grade.

## 1. Visual Identity & Surfaces

Grounded in **Rerun `re_ui`**, **Foxglove Studio**, and **Linear**: a high-density robotics telemetry workstation with zero decorative neon or purple-indigo AI gradients.

| Role | Dark (Default Obsidian) | Light (Clean Lab) | Usage |
| :--- | :--- | :--- | :--- |
| Canvas | `#0b0d10` (`--bg-canvas`) | `#eef1f5` | App backdrop and sunken slots |
| Panel | `#111419` (`--bg-panel`) | `#f8f9fb` | Primary cards, sidebars, modals |
| Elevated | `#171b22` (`--bg-elevated`) | `#ffffff` | Highlighted cards, hover states, popovers |
| Muted | `#1c212b` (`--bg-muted`) | `#e5e9f0` | Secondary buttons, inactive tracks |
| Viewport | `#080a0d` (`--bg-viewport`) | `#10141b` | Camera feeds and Three.js 3D stage |
| Border Subtle | `#222731` (`--border-subtle`) | `#d3d9e3` | Outer card hairlines |
| Border Strong | `#343d4c` (`--border-strong`) | `#aeb8c7` | Modal shells, outline buttons, focus boundaries |
| Accent (Primary) | `#38bdf8` (`--accent`) | `#0284c7` | Primary CTA, active step, telemetry focus |
| Semantic OK | `#10b981` (`--ok`) | `#059669` | Healthy pass, score improvement |
| Semantic Warn | `#f59e0b` (`--warn`) | `#d97706` | Trimmable dead-zone, soft warning, human step |
| Semantic Danger | `#f43f5e` (`--danger`) | `#e11d48` | Hard error, destructive drop/quit actions |

## 2. Hierarchy & Single Primary CTA Rule

1. **One primary solid CTA per visible action group**: Never place two competing solid `variant="default"` cyan buttons side-by-side. Example: in Step 2 (Inspect), `1-Click Auto-Clean` holds `default` while uncleaned; once cleaned, it drops to `secondary` and hands `default` to `Next: Relabel & Split`.
2. **Auxiliary toggles never wear primary solid fill**: Collapsible drawers (e.g. 3D Trajectory toggle), filter pills, and secondary helpers use `secondary` / `outline` / `ghost`.
3. **Never rely on color alone**: Pair semantic tints with status icons, dots, or numeric counters.

## 3. Shape, Nested Radius & Spacing

- **Radius hierarchy**:
  - Outer modals / large shells: `rounded-2xl` (16px) or `rounded-xl` (12px)
  - Nested cards / panels: `rounded-lg` (8px)
  - Controls, buttons, matrix chips, rule items: `rounded-md` (6px)
  - Do not turn all buttons and tags into full pills (`rounded-full` is reserved for status dots and floating toast pills).
- **Spacing scale**: Prefer `4, 8, 12, 16, 24, 32, 48` px (`gap-1 / 2 / 3 / 4 / 6 / 8 / 12`). Inner group spacing must stay tighter than inter-group spacing.
- **Avoid card-inside-card border clutter**: When placing compact metric tiles or passing rule chips inside an already bordered card, prefer subtle surface contrast (`bg-[var(--bg-canvas)]/75` or `bg-[var(--bg-panel)]/85` with `border-transparent`) over stacked double hairlines.

## 4. Typography & Numeric Discipline

- UI text: `Inter`, PingFang SC / Microsoft YaHei fallback.
- Telemetry, scores, frame counts, durations, episode IDs: `.font-mono` with `font-variant-numeric: tabular-nums` so live counts never jitter horizontally.
- Avoid bolding entire blocks; keep headings clear, body regular, helper hints muted yet legible.

## 5. Micro-Motion Rules (Engineering-Grade, Zero Lag)

- **GPU-composited properties only**: Animate `opacity`, `transform`, `stroke-dashoffset`, `width`/`height` on small indicator bars only. Never use `transition-all` on interactive buttons, chips, or virtualized rows.
- **Timing curve**: `cubic-bezier(0.16, 1, 0.3, 1)` (crisp deceleration, zero toy bounce).
- **Duration budget**:
  - Popovers / dropdowns (`.rd-popover-in`): `140ms`
  - Buttons / chips tactile press (`active:scale-[0.98]`): `150ms`
  - Overlays & modals (`.rd-overlay-anim`, `.rd-dialog-anim`): `150ms–170ms`
  - Wizard step switch & inline alerts (`.rd-panel-in`, `.rd-toast-in`): `170ms–180ms`
  - Data change feedback (score roll-up `useAnimatedNumber`, score ring, histogram bars): `360ms–500ms`
- **Accessibility**: All `.rd-*` animations and JS number roll-ups must honor `@media (prefers-reduced-motion: reduce)` immediately.

## 6. Hard Anti-Patterns

- No purple/indigo gradients, glowing neon cards, or decorative ambient blurs.
- No fake metrics, placeholder demo claims, or simulated cursor animations inside the workbench.
- No third-party runtime animation libraries (`framer-motion`, `gsap`) — keep bundle lean and 5,000-episode virtualized scrolling silky at 60 FPS.
