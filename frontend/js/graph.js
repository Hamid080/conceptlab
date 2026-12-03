/** Interactive SVG Conceptual Framework Graph Editor. */

const SVG_NS = "http://www.w3.org/2000/svg";
const NODE_W = 166;
const NODE_H = 62;

const ROLE_COLORS = {
  exogenous: "#38bdf8",
  mediator: "#22d3ee",
  moderator: "#a78bfa",
  outcome: "#10b981",
  control: "#94a3b8",
};

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function rectBorderPoint(cx, cy, w, h, tx, ty) {
  const dx = tx - cx;
  const dy = ty - cy;
  if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) return { x: cx, y: cy };
  const hw = w / 2 + 4;
  const hh = h / 2 + 4;
  const scale = Math.min(
    Math.abs(dx) > 1e-4 ? hw / Math.abs(dx) : Infinity,
    Math.abs(dy) > 1e-4 ? hh / Math.abs(dy) : Infinity
  );
  return { x: cx + dx * scale, y: cy + dy * scale };
}

export class FrameworkGraphEditor {
  constructor(svgElement, callbacks = {}) {
    this.svg = svgElement;
    this.callbacks = callbacks;
    this.framework = null;
    this.evaluation = null;
    this.diagOverlay = false;
    this.mode = "select"; // "select" | "connect"
    this.connectSourceId = null;
    this.selection = null; // { type: "construct"|"edge", id: string }
    this.view = { x: 0, y: 0, scale: 1 };
    this._dragState = null;

    this._bindEvents();
    this.render();
  }

  setData(framework, evaluation = null) {
    this.framework = framework;
    this.evaluation = evaluation;
    this.render();
  }

  setMode(mode) {
    this.mode = mode;
    this.connectSourceId = null;
    this.render();
  }

  setDiagOverlay(enabled) {
    this.diagOverlay = Boolean(enabled);
    this.render();
  }

  setSelection(sel) {
    this.selection = sel;
    this.render();
  }

  zoomBy(factor) {
    const rect = this.svg.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const oldScale = this.view.scale;
    const newScale = Math.max(0.35, Math.min(2.2, oldScale * factor));
    this.view.x = cx - ((cx - this.view.x) * newScale) / oldScale;
    this.view.y = cy - ((cy - this.view.y) * newScale) / oldScale;
    this.view.scale = newScale;
    this.render();
  }

  fitView() {
    if (!this.framework || !this.framework.constructs.length) {
      this.view = { x: 0, y: 0, scale: 1 };
      this.render();
      return;
    }
    const rect = this.svg.getBoundingClientRect();
    const w = Math.max(300, rect.width || 800);
    const h = Math.max(300, rect.height || 500);
    const xs = this.framework.constructs.map((c) => c.x);
    const ys = this.framework.constructs.map((c) => c.y);
    const minX = Math.min(...xs) - NODE_W / 2 - 40;
    const maxX = Math.max(...xs) + NODE_W / 2 + 40;
    const minY = Math.min(...ys) - NODE_H / 2 - 40;
    const maxY = Math.max(...ys) + NODE_H / 2 + 40;
    const bw = Math.max(200, maxX - minX);
    const bh = Math.max(200, maxY - minY);
    const scale = Math.max(0.4, Math.min(1.15, Math.min(w / bw, h / bh)));
    this.view.scale = scale;
    this.view.x = (w - bw * scale) / 2 - minX * scale;
    this.view.y = (h - bh * scale) / 2 - minY * scale;
    this.render();
  }

  _clientToWorld(clientX, clientY) {
    const rect = this.svg.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.view.x) / this.view.scale,
      y: (clientY - rect.top - this.view.y) / this.view.scale,
    };
  }

  _bindEvents() {
    this.svg.addEventListener("pointerdown", (ev) => {
      if (ev.target === this.svg || ev.target.dataset.bg === "1") {
        this._dragState = {
          type: "pan",
          startX: ev.clientX,
          startY: ev.clientY,
          origX: this.view.x,
          origY: this.view.y,
          moved: false,
        };
        this.svg.setPointerCapture?.(ev.pointerId);
      }
    });

    window.addEventListener("pointermove", (ev) => {
      if (!this._dragState) return;
      const dx = ev.clientX - this._dragState.startX;
      const dy = ev.clientY - this._dragState.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        this._dragState.moved = true;
      }
      if (this._dragState.type === "pan") {
        this.view.x = this._dragState.origX + dx;
        this.view.y = this._dragState.origY + dy;
        this.render();
      } else if (this._dragState.type === "node" && this.framework) {
        const node = this.framework.constructs.find((c) => c.id === this._dragState.nodeId);
        if (node) {
          node.x = Math.round(this._dragState.origNodeX + dx / this.view.scale);
          node.y = Math.round(this._dragState.origNodeY + dy / this.view.scale);
          this.render();
        }
      }
    });

    window.addEventListener("pointerup", () => {
      if (!this._dragState) return;
      const st = this._dragState;
      this._dragState = null;
      if (st.type === "pan" && !st.moved) {
        this.selection = null;
        this.connectSourceId = null;
        this.render();
        this.callbacks.onSelect?.(null);
      } else if (st.type === "node" && st.moved) {
        this.callbacks.onPositionsChanged?.();
      }
    });

    this.svg.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY < 0 ? 1.1 : 0.9;
        const rect = this.svg.getBoundingClientRect();
        const mx = ev.clientX - rect.left;
        const my = ev.clientY - rect.top;
        const oldScale = this.view.scale;
        const newScale = Math.max(0.35, Math.min(2.2, oldScale * factor));
        this.view.x = mx - ((mx - this.view.x) * newScale) / oldScale;
        this.view.y = my - ((my - this.view.y) * newScale) / oldScale;
        this.view.scale = newScale;
        this.render();
      },
      { passive: false }
    );
  }

  render() {
    const svg = this.svg;
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    // Arrowhead markers
    const defs = svgEl("defs");
    const markerColors = {
      direct: "#38bdf8",
      moderates: "#a78bfa",
      mediates: "#22d3ee",
      correlates: "#94a3b8",
      strong: "#10b981",
      weak: "#f59e0b",
      unsupported: "#f43f5e",
      selected: "#facc15",
    };
    for (const [name, color] of Object.entries(markerColors)) {
      const marker = svgEl("marker", {
        id: `arrow-${name}`,
        viewBox: "0 0 10 10",
        refX: "8.5",
        refY: "5",
        markerWidth: "7",
        markerHeight: "7",
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1.2 L 9 5 L 0 8.8 z", fill: color }));
      defs.appendChild(marker);
    }
    svg.appendChild(defs);

    svg.appendChild(
      svgEl("rect", {
        x: 0,
        y: 0,
        width: "100%",
        height: "100%",
        fill: "transparent",
        "data-bg": "1",
      })
    );

    if (!this.framework) {
      const t = svgEl("text", {
        x: "50%",
        y: "50%",
        "text-anchor": "middle",
        fill: "#6f80a8",
        "font-size": "14",
      });
      t.textContent = "Run Stage 2 Discovery or add a construct to build your conceptual framework.";
      svg.appendChild(t);
      return;
    }

    const root = svgEl("g", {
      transform: `translate(${this.view.x}, ${this.view.y}) scale(${this.view.scale})`,
    });
    svg.appendChild(root);

    const cMap = new Map(this.framework.constructs.map((c) => [c.id, c]));
    const pathStatMap = new Map();
    const r2Map = new Map();
    const modStatMap = new Map();

    if (this.evaluation) {
      for (const p of this.evaluation.structural?.paths || []) {
        pathStatMap.set(p.edge_id, p);
      }
      for (const endo of this.evaluation.structural?.endogenous || []) {
        r2Map.set(endo.construct_id, endo.r2);
      }
      for (const m of this.evaluation.mediation_moderation?.moderations || []) {
        modStatMap.set(m.edge_id, m);
      }
    }

    // Check bidirectional edges to offset curves cleanly
    const edgePairCounts = new Map();
    for (const e of this.framework.edges) {
      const key = [e.source_id, e.target_id].sort().join("|");
      edgePairCounts.set(key, (edgePairCounts.get(key) || 0) + 1);
    }
    const edgePairSeen = new Map();

    // 1. Render Ghost Missing Links if Diag Overlay active
    if (this.diagOverlay && this.evaluation) {
      const violated = this.evaluation.causal_falsification?.violated_claims || [];
      for (const vc of violated.slice(0, 4)) {
        const u = cMap.get(vc.u_id);
        const v = cMap.get(vc.v_id);
        if (!u || !v) continue;
        const p1 = rectBorderPoint(u.x, u.y, NODE_W, NODE_H, v.x, v.y);
        const p2 = rectBorderPoint(v.x, v.y, NODE_W, NODE_H, u.x, u.y);
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 26;
        root.appendChild(
          svgEl("path", {
            d: `M ${p1.x} ${p1.y} Q ${mx} ${my} ${p2.x} ${p2.y}`,
            fill: "none",
            stroke: "#f43f5e",
            "stroke-width": 2,
            "stroke-dasharray": "6 5",
            opacity: "0.75",
          })
        );
        const lbl = svgEl("text", {
          x: mx,
          y: my - 4,
          "text-anchor": "middle",
          fill: "#fda4af",
          "font-size": "10",
          "font-weight": "600",
        });
        lbl.textContent = `Missing? r=${vc.partial_r > 0 ? "+" : ""}${Number(vc.partial_r).toFixed(2)}`;
        root.appendChild(lbl);
      }
    }

    // 2. Render Edges
    for (const edge of this.framework.edges) {
      const src = cMap.get(edge.source_id);
      const dst = cMap.get(edge.target_id);
      if (!src || !dst) continue;

      const pairKey = [edge.source_id, edge.target_id].sort().join("|");
      const totalSame = edgePairCounts.get(pairKey) || 1;
      const idxSame = edgePairSeen.get(pairKey) || 0;
      edgePairSeen.set(pairKey, idxSame + 1);

      const isSelected = this.selection?.type === "edge" && this.selection.id === edge.id;
      const pStat = pathStatMap.get(edge.id);
      const mStat = modStatMap.get(edge.id);

      let colorKey = edge.relation_type;
      let stroke = markerColors[edge.relation_type] || "#38bdf8";
      let strokeWidth = 2.2;

      if (this.diagOverlay && pStat) {
        if (pStat.support_status === "strong" || pStat.support_status === "moderate") {
          colorKey = "strong";
          stroke = "#10b981";
          strokeWidth = 1.8 + Math.min(2.6, Math.abs(pStat.beta) * 4.0);
        } else if (pStat.support_status === "weak") {
          colorKey = "weak";
          stroke = "#f59e0b";
        } else {
          colorKey = "unsupported";
          stroke = "#f43f5e";
        }
      } else if (this.diagOverlay && mStat) {
        colorKey = mStat.supported ? "strong" : "unsupported";
        stroke = mStat.supported ? "#10b981" : "#f43f5e";
      }

      if (isSelected) {
        colorKey = "selected";
        stroke = "#facc15";
        strokeWidth = Math.max(strokeWidth, 3.2);
      }

      let dash = "";
      if (edge.relation_type === "moderates") dash = "6 4";
      else if (edge.relation_type === "mediates") dash = "2 4";

      const p1 = rectBorderPoint(src.x, src.y, NODE_W, NODE_H, dst.x, dst.y);
      const p2 = rectBorderPoint(dst.x, dst.y, NODE_W, NODE_H, src.x, src.y);

      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.max(1, Math.hypot(dx, dy));
      const nx = -dy / dist;
      const ny = dx / dist;

      let curveOffset = edge.relation_type === "moderates" ? -28 : 0;
      if (totalSame > 1) {
        curveOffset += (idxSame - (totalSame - 1) / 2) * 34;
      }

      const cx = (p1.x + p2.x) / 2 + nx * curveOffset;
      const cy = (p1.y + p2.y) / 2 + ny * curveOffset;
      const dPath = `M ${p1.x} ${p1.y} Q ${cx} ${cy} ${p2.x} ${p2.y}`;

      const group = svgEl("g", { class: "svg-edge-hit" });
      // Invisible wider hit path for easy mobile/mouse clicking
      group.appendChild(
        svgEl("path", {
          d: dPath,
          fill: "none",
          stroke: "transparent",
          "stroke-width": 16,
        })
      );

      const visAttrs = {
        d: dPath,
        fill: "none",
        stroke,
        "stroke-width": strokeWidth,
        opacity: isSelected ? "1" : "0.88",
      };
      if (dash) visAttrs["stroke-dasharray"] = dash;
      if (edge.relation_type !== "correlates") {
        visAttrs["marker-end"] = `url(#arrow-${colorKey})`;
      }
      group.appendChild(svgEl("path", visAttrs));

      // Edge Label Pill at quadratic midpoint
      const lx = 0.25 * p1.x + 0.5 * cx + 0.25 * p2.x;
      const ly = 0.25 * p1.y + 0.5 * cy + 0.25 * p2.y;
      let labelText = "";
      if (pStat) {
        const sigStar = pStat.p_value < 0.001 ? "***" : pStat.p_value < 0.01 ? "**" : pStat.p_value < 0.05 ? "*" : " ns";
        labelText = `β=${pStat.beta >= 0 ? "+" : ""}${pStat.beta.toFixed(2)}${sigStar}`;
      } else if (mStat) {
        labelText = `× β=${mStat.beta_int >= 0 ? "+" : ""}${mStat.beta_int.toFixed(2)}`;
      } else if (edge.relation_type === "moderates") {
        labelText = "moderates";
      } else if (edge.relation_type === "mediates") {
        labelText = "mediates";
      } else if (edge.expected_sign === "positive") {
        labelText = "+";
      } else if (edge.expected_sign === "negative") {
        labelText = "−";
      } else if (edge.expected_sign === "nonlinear") {
        labelText = "NL";
      }

      if (labelText) {
        const pillW = Math.max(22, labelText.length * 6.5 + 10);
        group.appendChild(
          svgEl("rect", {
            x: lx - pillW / 2,
            y: ly - 10,
            width: pillW,
            height: 19,
            rx: 9,
            fill: "#0b1020",
            stroke: isSelected ? "#facc15" : "#2a395c",
            "stroke-width": 1,
          })
        );
        const txt = svgEl("text", {
          x: lx,
          y: ly + 3,
          "text-anchor": "middle",
          fill: isSelected ? "#fef08a" : "#cbd5e1",
          "font-size": "10.5",
          "font-weight": "600",
        });
        txt.textContent = labelText;
        group.appendChild(txt);
      }

      group.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        this.selection = { type: "edge", id: edge.id };
        this.render();
        this.callbacks.onSelect?.(this.selection);
      });

      root.appendChild(group);
    }

    // 3. Render Constructs
    for (const c of this.framework.constructs) {
      const isSelected = this.selection?.type === "construct" && this.selection.id === c.id;
      const isConnectSrc = this.connectSourceId === c.id;
      const accent = ROLE_COLORS[c.role] || "#38bdf8";
      const x0 = c.x - NODE_W / 2;
      const y0 = c.y - NODE_H / 2;

      const gNode = svgEl("g", {
        class: "svg-node",
        transform: `translate(${x0}, ${y0})`,
      });

      gNode.appendChild(
        svgEl("rect", {
          x: 0,
          y: 0,
          width: NODE_W,
          height: NODE_H,
          rx: 10,
          fill: isSelected || isConnectSrc ? "#1d2b4f" : "#151f37",
          stroke: isConnectSrc ? "#22d3ee" : isSelected ? "#facc15" : "#334770",
          "stroke-width": isSelected || isConnectSrc ? 2.4 : 1.3,
        })
      );

      // Left role accent strip
      gNode.appendChild(
        svgEl("rect", {
          x: 0,
          y: 0,
          width: 6,
          height: NODE_H,
          rx: 3,
          fill: accent,
        })
      );

      // Construct Name (truncate neatly)
      const displayName = c.name.length > 19 ? `${c.name.slice(0, 18)}…` : c.name;
      const titleEl = svgEl("text", {
        x: 14,
        y: 23,
        fill: "#f1f5f9",
        "font-size": "12.5",
        "font-weight": "700",
      });
      titleEl.textContent = displayName;
      gNode.appendChild(titleEl);

      // Subtext: kind + indicators + role
      const subEl = svgEl("text", {
        x: 14,
        y: 43,
        fill: "#94a3b8",
        "font-size": "10.5",
      });
      const indCount = c.indicators?.length || 0;
      subEl.textContent = `${c.role} · ${c.kind === "latent" ? `${indCount} items` : "observed"}`;
      gNode.appendChild(subEl);

      // R² badge if evaluation exists and diagOverlay enabled
      if (this.diagOverlay && r2Map.has(c.id)) {
        const r2 = r2Map.get(c.id);
        gNode.appendChild(
          svgEl("rect", {
            x: NODE_W - 56,
            y: -10,
            width: 52,
            height: 18,
            rx: 9,
            fill: "#059669",
            stroke: "#34d399",
            "stroke-width": 1,
          })
        );
        const r2Txt = svgEl("text", {
          x: NODE_W - 30,
          y: 2,
          "text-anchor": "middle",
          fill: "#ffffff",
          "font-size": "10",
          "font-weight": "700",
        });
        r2Txt.textContent = `R²=${Math.round(r2 * 100)}%`;
        gNode.appendChild(r2Txt);
      }

      gNode.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        if (this.mode === "connect") {
          if (!this.connectSourceId) {
            this.connectSourceId = c.id;
            this.render();
            this.callbacks.onConnectStep?.(c.id, null);
          } else if (this.connectSourceId !== c.id) {
            const srcId = this.connectSourceId;
            this.connectSourceId = null;
            this.render();
            this.callbacks.onConnectStep?.(srcId, c.id);
          } else {
            this.connectSourceId = null;
            this.render();
          }
          return;
        }

        this.selection = { type: "construct", id: c.id };
        this._dragState = {
          type: "node",
          nodeId: c.id,
          startX: ev.clientX,
          startY: ev.clientY,
          origNodeX: c.x,
          origNodeY: c.y,
          moved: false,
        };
        this.render();
        this.callbacks.onSelect?.(this.selection);
      });

      root.appendChild(gNode);
    }
  }
}
