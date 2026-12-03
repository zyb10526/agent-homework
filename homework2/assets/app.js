/* MLP 参数学习实验室 —— 浏览器端从零实现的 MLP 与可视化（无第三方库） */
(function () {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const fmt = (v, d = 3) => (v >= 0 ? "+" : "") + v.toFixed(d);

  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussian(rnd) {
    let u = 0, v = 0;
    while (u === 0) u = rnd();
    while (v === 0) v = rnd();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function makeData(kind, seed) {
    const rnd = mulberry32(seed);
    const X = [], y = [];
    if (kind === "xor") {
      const centers = [[0.3, 0.3], [0.7, 0.7], [0.3, 0.7], [0.7, 0.3]];
      const labels = [0, 0, 1, 1];
      for (let k = 0; k < 4; k++) {
        for (let i = 0; i < 40; i++) {
          X.push([centers[k][0] + gaussian(rnd) * 0.055,
                  centers[k][1] + gaussian(rnd) * 0.055]);
          y.push(labels[k]);
        }
      }
    } else if (kind === "moons") {
      for (let i = 0; i < 80; i++) {
        const t = Math.PI * i / 79;
        X.push([Math.cos(t) + gaussian(rnd) * 0.09, Math.sin(t) + gaussian(rnd) * 0.09]);
        y.push(0);
        X.push([1 - Math.cos(t) + gaussian(rnd) * 0.09,
                -0.35 - Math.sin(t) + gaussian(rnd) * 0.09]);
        y.push(1);
      }
    } else {
      for (let i = 0; i < 160; i++) {
        const inner = i < 80;
        const r = inner ? 0.32 + gaussian(rnd) * 0.05 : 0.85 + gaussian(rnd) * 0.06;
        const a = rnd() * 2 * Math.PI;
        X.push([r * Math.cos(a), r * Math.sin(a)]);
        y.push(inner ? 0 : 1);
      }
    }
    return { X, y, n: X.length };
  }

  class TinyMLP {
    constructor(h, activation, lr, data, seed) {
      this.H = h; this.activation = activation; this.lr = lr; this.data = data;
      const rnd = mulberry32(seed);
      const lim1 = Math.sqrt(6 / (2 + h)), lim2 = Math.sqrt(6 / (h + 1));
      this.W1 = Array.from({ length: h }, () => [(rnd() * 2 - 1) * lim1, (rnd() * 2 - 1) * lim1]);
      this.b1 = Array(h).fill(0);
      this.W2 = Array.from({ length: h }, () => (rnd() * 2 - 1) * lim2);
      this.b2 = 0;
      this.mW1 = this.W1.map((r) => r.slice()); this.vW1 = this.W1.map(() => [0, 0]);
      this.mb1 = Array(h).fill(0); this.vb1 = Array(h).fill(0);
      this.mW2 = this.W2.slice(); this.vW2 = Array(h).fill(0);
      this.mb2 = [0]; this.vb2 = [0];
      this.t = 0; this.epoch = 0; this.losses = []; this.accs = [];
      this.lastGrad = null; this.sampleIndex = 0;
      this.bounds = this.computeBounds();
    }

    computeBounds() {
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of this.data.X) {
        x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]);
        y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]);
      }
      const pad = Math.max(0.35, (x1 - x0) * 0.14);
      return { x0: x0 - pad, x1: x1 + pad, y0: y0 - pad, y1: y1 + pad };
    }

    sigmoid(z) { return 1 / (1 + Math.exp(-clamp(z, -30, 30))); }
    act(z) {
      if (this.activation === "sigmoid") return this.sigmoid(z);
      if (this.activation === "relu") return Math.max(0, z);
      return Math.tanh(z);
    }
    dact(z, a) {
      if (this.activation === "sigmoid") return a * (1 - a);
      if (this.activation === "relu") return z > 0 ? 1 : 0;
      return 1 - a * a;
    }

    forwardSample(x0, x1) {
      const hRaw = new Array(this.H), h = new Array(this.H);
      let z = this.b2;
      for (let j = 0; j < this.H; j++) {
        hRaw[j] = this.b1[j] + this.W1[j][0] * x0 + this.W1[j][1] * x1;
        h[j] = this.act(hRaw[j]);
        z += this.W2[j] * h[j];
      }
      return { hRaw, h, z, out: this.sigmoid(z) };
    }

    forwardAll() { return this.data.X.map((p) => this.forwardSample(p[0], p[1])); }

    adamStep(param, grad, m, v) {
      this.t += 1;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      for (let i = 0; i < grad.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * grad[i];
        v[i] = b2 * v[i] + (1 - b2) * grad[i] * grad[i];
        param[i] -= this.lr * (m[i] / (1 - Math.pow(b1, this.t))) /
          (Math.sqrt(v[i] / (1 - Math.pow(b2, this.t))) + eps);
      }
      return param;
    }

    trainEpoch() {
      const fw = this.forwardAll();
      const { X, y, n } = this.data;
      const dW2 = Array(this.H).fill(0), db1 = Array(this.H).fill(0);
      const dW1 = Array.from({ length: this.H }, () => [0, 0]);
      let db2 = 0;
      for (let i = 0; i < n; i++) {
        const e = fw[i].out - y[i];              // δ_out（BCE + sigmoid）
        db2 += e;
        for (let j = 0; j < this.H; j++) {
          dW2[j] += e * fw[i].h[j];
          const dh = e * this.W2[j] * this.dact(fw[i].hRaw[j], fw[i].h[j]);
          db1[j] += dh;
          dW1[j][0] += dh * X[i][0];
          dW1[j][1] += dh * X[i][1];
        }
      }
      for (let j = 0; j < this.H; j++) {
        dW2[j] /= n; db1[j] /= n; dW1[j][0] /= n; dW1[j][1] /= n;
      }
      db2 /= n;
      this.lastGrad = { dW1, dW2, db1, db2 };

      for (let j = 0; j < this.H; j++) {
        this.adamStep(this.W1[j], [dW1[j][0], dW1[j][1]], this.mW1[j], this.vW1[j]);
      }
      this.adamStep(this.b1, db1, this.mb1, this.vb1);
      this.adamStep(this.W2, dW2, this.mW2, this.vW2);
      this.b2 = this.adamStep([this.b2], [db2], this.mb2, this.vb2)[0];

      let loss = 0, correct = 0;
      const after = this.forwardAll();
      for (let i = 0; i < n; i++) {
        const p = clamp(after[i].out, 1e-9, 1 - 1e-9);
        loss -= y[i] * Math.log(p) + (1 - y[i]) * Math.log(1 - p);
        if ((p >= 0.5 ? 1 : 0) === y[i]) correct++;
      }
      this.losses.push(loss / n);
      this.accs.push(correct / n);
      this.epoch += 1;
    }

    stepInfo() {
      const i = clamp(this.sampleIndex, 0, this.data.n - 1);
      const x = this.data.X[i], target = this.data.y[i];
      const fw = this.forwardSample(x[0], x[1]);
      const e = fw.out - target;
      const rows = [];
      for (let j = 0; j < this.H; j++) {
        rows.push({
          j,
          z1: this.b1[j] + this.W1[j][0] * x[0] + this.W1[j][1] * x[1],
          a1: fw.h[j],
          d1: e * this.W2[j] * this.dact(fw.hRaw[j], fw.h[j]),
          dW1x0: e * this.W2[j] * this.dact(fw.hRaw[j], fw.h[j]) * x[0],
          dW2j: e * fw.h[j]
        });
      }
      return { x, target, fw, e, rows };
    }
  }

  // ---------------- 画布工具 ----------------
  function canvasCtx(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function weightColor(v, scale) {
    const t = clamp(v / scale, -1, 1);
    if (t >= 0) return `rgb(${Math.round(255 - 74 * t)},${Math.round(255 - 162 * t)},${Math.round(255 - 168 * t)})`;
    return `rgb(${Math.round(255 + 37 * t)},${Math.round(255 + 85 * t)},${Math.round(255 + 66 * t)})`;
  }

  let gridCanvas = null;
  function drawBoundary(model) {
    const { ctx, w, h } = canvasCtx($("#boundary"));
    const res = 110;
    if (!gridCanvas) { gridCanvas = document.createElement("canvas"); }
    gridCanvas.width = res; gridCanvas.height = res;
    const gctx = gridCanvas.getContext("2d");
    const img = gctx.createImageData(res, res);
    const b = model.bounds;
    for (let py = 0; py < res; py++) {
      const y = b.y1 - (py / (res - 1)) * (b.y1 - b.y0);
      for (let px = 0; px < res; px++) {
        const x = b.x0 + (px / (res - 1)) * (b.x1 - b.x0);
        const p = model.forwardSample(x, y).out;
        const idx = (py * res + px) * 4;
        let r, g, bl;
        if (Math.abs(p - 0.5) < 0.022) { r = 70; g = 78; bl = 95; }
        else if (p < 0.5) {
          const t = (0.5 - p) * 1.7;
          r = 245 - 43 * t; g = 249 - 49 * t; bl = 255 - 20 * t;
        } else {
          const t = (p - 0.5) * 1.7;
          r = 255 - 24 * t; g = 249 - 118 * t; bl = 245 - 123 * t;
        }
        img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = bl; img.data[idx + 3] = 255;
      }
    }
    gctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(gridCanvas, 0, 0, w, h);

    const sx = (x) => ((x - b.x0) / (b.x1 - b.x0)) * w;
    const sy = (y) => ((b.y1 - y) / (b.y1 - b.y0)) * h;
    model.data.X.forEach((p, i) => {
      const label = model.data.y[i];
      ctx.beginPath();
      ctx.arc(sx(p[0]), sy(p[1]), 3.3, 0, Math.PI * 2);
      ctx.fillStyle = label === 1 ? "#c03952" : "#2a6f97";
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1; ctx.stroke();
    });
    ctx.font = "11px system-ui"; ctx.fillStyle = "#64748b";
    ctx.fillText("x₁ →", w - 38, h - 10); ctx.fillText("↑ x₂", 10, 18);
  }

  function drawLoss(model) {
    const { ctx, w, h } = canvasCtx($("#lossChart"));
    const pad = { l: 42, r: 38, t: 16, b: 28 };
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    ctx.strokeStyle = "#e3e8ef"; ctx.lineWidth = 1;
    ctx.font = "11px system-ui"; ctx.fillStyle = "#64748b";
    for (let k = 0; k <= 4; k++) {
      const yy = pad.t + ih * k / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(w - pad.r, yy); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText((1 - k / 4).toFixed(2), pad.l - 6, yy + 4);
      ctx.textAlign = "left";
      ctx.fillText((1 - k / 4).toFixed(2), w - pad.r + 6, yy + 4);
    }
    const losses = model.losses, accs = model.accs;
    const maxEpoch = Math.max(20, model.epoch);
    const px = (i) => pad.l + (i / maxEpoch) * iw;
    const pyLoss = (v) => pad.t + clamp(1 - v / Math.max(0.7, losses[0] || 0.7), 0, 1) * ih;
    const pyAcc = (v) => pad.t + (1 - v) * ih;
    if (losses.length > 1) {
      ctx.lineWidth = 2.2; ctx.strokeStyle = "#c03952"; ctx.beginPath();
      losses.forEach((v, i) => i ? ctx.lineTo(px(i), pyLoss(v)) : ctx.moveTo(px(i), pyLoss(v)));
      ctx.stroke();
      ctx.lineWidth = 1.6; ctx.strokeStyle = "#2563eb"; ctx.beginPath();
      accs.forEach((v, i) => i ? ctx.lineTo(px(i), pyAcc(v)) : ctx.moveTo(px(i), pyAcc(v)));
      ctx.stroke();
    }
    ctx.fillStyle = "#64748b"; ctx.textAlign = "center";
    ctx.fillText("epoch", pad.l + iw / 2, h - 7);
    ctx.textAlign = "left";
    ctx.fillStyle = "#c03952"; ctx.fillText("— 损失", pad.l + 4, pad.t + 12);
    ctx.fillStyle = "#2563eb"; ctx.fillText("— 准确率", pad.l + 62, pad.t + 12);
  }

  function drawWeights(model) {
    const { ctx, w, h } = canvasCtx($("#weightChart"));
    const scale = Math.max(0.2, ...model.W1.flat().map(Math.abs), ...model.W2.map(Math.abs));
    const pad = 34, cellW = (w - pad - 16) / 4;
    const yTop = 48, cellH = Math.min(42, (h - 90) / Math.max(2, model.H));
    ctx.font = "12px system-ui"; ctx.fillStyle = "#334155";
    ctx.fillText("W₁：输入 → 隐藏（每行一个隐藏神经元）", 8, 18);
    ctx.fillText("W₂：隐藏 → 输出", 8, yTop + model.H * cellH + 26);
    ctx.fillStyle = "#64748b"; ctx.font = "11px system-ui";
    ctx.fillText("x₁", pad + cellW * 0.4, yTop - 8);
    ctx.fillText("x₂", pad + cellW * 1.4, yTop - 8);
    for (let j = 0; j < model.H; j++) {
      for (let k = 0; k < 2; k++) {
        const x = pad + cellW * k, y = yTop + j * cellH;
        ctx.fillStyle = weightColor(model.W1[j][k], scale);
        ctx.fillRect(x, y, cellW - 5, cellH - 5);
        ctx.strokeStyle = "#e3e8ef"; ctx.strokeRect(x, y, cellW - 5, cellH - 5);
        ctx.fillStyle = "#334155"; ctx.font = "11px system-ui";
        ctx.fillText(fmt(model.W1[j][k], 2), x + 5, y + cellH / 2 + 2);
      }
    }
    const y2 = yTop + model.H * cellH + 36;
    for (let j = 0; j < model.H; j++) {
      const x = pad + cellW * j;
      ctx.fillStyle = weightColor(model.W2[j], scale);
      ctx.fillRect(x, y2, cellW - 5, 30);
      ctx.strokeStyle = "#e3e8ef"; ctx.strokeRect(x, y2, cellW - 5, 30);
      ctx.fillStyle = "#334155"; ctx.font = "11px system-ui";
      ctx.fillText(fmt(model.W2[j], 2), x + 4, y2 + 20);
    }
  }

  let svgBuilt = false;
  function buildNetwork(model) {
    const svg = $("#network");
    const H = model.H;
    const hx = 235, ix = 78, ox = 410, midY = 150;
    const hy = (j) => 150 + (j - (H - 1) / 2) * Math.min(52, 240 / Math.max(1, H));
    const edges = [], nodes = [];
    [110, 190].forEach((y, k) => {
      for (let j = 0; j < H; j++) {
        edges.push(`<line data-e1="${j}" data-e1k="${k}" x1="${ix}" y1="${y}" x2="${hx}" y2="${hy(j)}" stroke="#94a3b8" stroke-width="1.2" opacity=".4"/>`);
      }
      nodes.push(`<circle cx="${ix}" cy="${y}" r="17" fill="#eaf1ff" stroke="#2563eb"/>`);
      nodes.push(`<text x="${ix}" y="${y + 4}" text-anchor="middle" font-size="12" fill="#1e3a8a">${k === 0 ? "x₁" : "x₂"}</text>`);
    });
    for (let j = 0; j < H; j++) {
      edges.push(`<line data-e2="${j}" x1="${hx}" y1="${hy(j)}" x2="${ox}" y2="${midY}" stroke="#94a3b8" stroke-width="1.2" opacity=".4"/>`);
      nodes.push(`<circle data-n="${j}" cx="${hx}" cy="${hy(j)}" r="17" fill="#f8fafc" stroke="#2563eb"/>`);
      nodes.push(`<text data-nt="${j}" x="${hx}" y="${hy(j) + 4}" text-anchor="middle" font-size="10" fill="#334155">h${j + 1}</text>`);
    }
    nodes.push(`<circle cx="${ox}" cy="${midY}" r="19" fill="#fdeef1" stroke="#c03952"/>`);
    nodes.push(`<text id="outText" x="${ox}" y="${midY + 4}" text-anchor="middle" font-size="12" fill="#9f1239">ŷ</text>`);
    svg.setAttribute("viewBox", "0 0 480 300");
    svg.innerHTML = `<g>${edges.join("")}</g><g>${nodes.join("")}</g>`;
    svgBuilt = true;
  }

  function drawNetwork(model) {
    if (!svgBuilt) buildNetwork(model);
    const svg = $("#network");
    const sample = model.data.X[model.sampleIndex];
    const fw = model.forwardSample(sample[0], sample[1]);
    const scale = Math.max(0.2, ...model.W1.flat().map(Math.abs), ...model.W2.map(Math.abs));
    svg.querySelectorAll("[data-e1]").forEach((el) => {
      const j = +el.dataset.e1, k = +el.dataset.e1k;
      const v = model.W1[j][k];
      el.setAttribute("stroke", v >= 0 ? "#c03952" : "#2563eb");
      el.setAttribute("stroke-width", (0.7 + 3.2 * Math.abs(v) / scale).toFixed(2));
      el.setAttribute("opacity", (0.25 + 0.7 * Math.abs(v) / scale).toFixed(2));
    });
    svg.querySelectorAll("[data-e2]").forEach((el) => {
      const v = model.W2[+el.dataset.e2];
      el.setAttribute("stroke", v >= 0 ? "#c03952" : "#2563eb");
      el.setAttribute("stroke-width", (0.7 + 3.2 * Math.abs(v) / scale).toFixed(2));
      el.setAttribute("opacity", (0.25 + 0.7 * Math.abs(v) / scale).toFixed(2));
    });
    svg.querySelectorAll("[data-n]").forEach((el) => {
      const j = +el.dataset.n, a = fw.h[j];
      el.setAttribute("fill", weightColor(a, 1));
      const t = svg.querySelector(`[data-nt="${j}"]`);
      if (t) t.textContent = a.toFixed(2);
    });
    const out = svg.querySelector("#outText");
    if (out) out.textContent = "ŷ=" + fw.out.toFixed(2);
  }

  function buildTable(model) {
    let html = "";
    for (let j = 0; j < model.H; j++) {
      html += `<tr><td>h${j + 1}</td><td id="w10_${j}"></td><td id="w11_${j}"></td><td id="b1_${j}"></td><td id="w2_${j}"></td><td id="g2_${j}"></td></tr>`;
    }
    html += `<tr><td>输出层 b₂</td><td>—</td><td>—</td><td>—</td><td id="b2v"></td><td id="gb2"></td></tr>`;
    $("#paramBody").innerHTML = html;
  }

  function updateTable(model) {
    const g = model.lastGrad;
    for (let j = 0; j < model.H; j++) {
      const set = (id, v) => { const el = document.getElementById(id); if (el) { el.textContent = fmt(v); el.className = v >= 0 ? "pos" : "neg"; } };
      set(`w10_${j}`, model.W1[j][0]); set(`w11_${j}`, model.W1[j][1]);
      set(`b1_${j}`, model.b1[j]); set(`w2_${j}`, model.W2[j]);
      if (g) set(`g2_${j}`, g.dW2[j]);
    }
    const b2 = document.getElementById("b2v"); if (b2) b2.textContent = fmt(model.b2);
    const gb2 = document.getElementById("gb2"); if (gb2 && g) gb2.textContent = fmt(g.db2);
  }

  function updateSteps(model) {
    const s = model.stepInfo();
    let html = `<tr><td>输入样本 (x₁, x₂)</td><td>(${s.x[0].toFixed(2)}, ${s.x[1].toFixed(2)})，真实标签 y=${s.target}</td></tr>`;
    s.rows.forEach((r) => {
      html += `<tr><td>隐藏神经元 h${r.j + 1}</td><td>z=${fmt(r.z1)} → a=${r.a1.toFixed(3)}；δ₁=${fmt(r.d1)}；∂L/∂w₁₀=${fmt(r.dW1x0)}；∂L/∂w₂=${fmt(r.dW2j)}</td></tr>`;
    });
    html += `<tr><td>输出层</td><td>z=${fmt(s.fw.z)} → ŷ=${s.fw.out.toFixed(3)}；δ₂=ŷ−y=${fmt(s.e)}；L=${(-(s.target * Math.log(s.fw.out + 1e-9) + (1 - s.target) * Math.log(1 - s.fw.out + 1e-9))).toFixed(4)}</td></tr>`;
    $("#stepBody").innerHTML = html;
  }

  function render() {
    if (!model) return;
    drawBoundary(model); drawLoss(model); drawWeights(model);
    drawNetwork(model); updateTable(model); updateSteps(model);
    $("#statEpoch").textContent = model.epoch;
    $("#statLoss").textContent = model.losses.length ? model.losses[model.losses.length - 1].toFixed(4) : "—";
    $("#statAcc").textContent = model.accs.length ? (model.accs[model.accs.length - 1] * 100).toFixed(1) + "%" : "—";
    $("#playBtn").textContent = running ? "暂停" : "开始训练";
  }

  let model = null, running = false;
  function reset() {
    running = false;
    const data = makeData($("#dataset").value, 2026);
    model = new TinyMLP(+$("#hidden").value, $("#activation").value,
      +$("#lr").value, data, 42);
    $("#hiddenVal").textContent = $("#hidden").value;
    $("#lrVal").textContent = (+$("#lr").value).toFixed(3);
    $("#speedVal").textContent = $("#speed").value;
    svgBuilt = false;
    buildNetwork(model); buildTable(model); render();
  }

  function loop() {
    if (running && model) {
      const n = +$("#speed").value;
      for (let k = 0; k < n; k++) {
        if (model.epoch >= 1200) { running = false; break; }
        model.trainEpoch();
      }
      render();
    }
    requestAnimationFrame(loop);
  }

  document.addEventListener("DOMContentLoaded", () => {
    ["dataset", "hidden", "activation", "lr"].forEach((id) => {
      $("#" + id).addEventListener("change", reset);
    });
    $("#hidden").addEventListener("input", () => { $("#hiddenVal").textContent = $("#hidden").value; });
    $("#lr").addEventListener("input", () => { $("#lrVal").textContent = (+$("#lr").value).toFixed(3); });
    $("#speed").addEventListener("input", () => { $("#speedVal").textContent = $("#speed").value; });
    $("#playBtn").addEventListener("click", () => { running = !running; render(); });
    $("#stepBtn").addEventListener("click", () => { running = false; if (model && model.epoch < 1200) model.trainEpoch(); render(); });
    $("#resetBtn").addEventListener("click", reset);
    $("#boundary").addEventListener("click", (ev) => {
      if (!model) return;
      const rect = ev.currentTarget.getBoundingClientRect();
      const b = model.bounds;
      const x = b.x0 + ((ev.clientX - rect.left) / rect.width) * (b.x1 - b.x0);
      const y = b.y1 - ((ev.clientY - rect.top) / rect.height) * (b.y1 - b.y0);
      let best = 0, dist = Infinity;
      model.data.X.forEach((p, i) => {
        const d = (p[0] - x) ** 2 + (p[1] - y) ** 2;
        if (d < dist) { dist = d; best = i; }
      });
      model.sampleIndex = best; render();
    });
    let resizeTimer;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 120);
    });
    reset();
    requestAnimationFrame(loop);
  });
})();
