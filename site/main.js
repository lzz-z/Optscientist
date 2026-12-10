"use strict";

const byId = id => document.getElementById(id);
const fmt = value => value.toFixed(6);
const descriptions = {
  si_anneal_sink: {
    kind: "HISTORICAL DISCOVERY",
    description: "Warm up the momentum coefficient, apply Nesterov lookahead and a polar transform, then normalize rows and columns while restoring the update norm.",
    context: "1.1B · 5 training seeds · matrix lr = 0.02"
  },
  muon: {
    kind: "BASELINE IMPLEMENTATION",
    description: "Accumulate plain momentum and apply a polar transform. This experiment uses polar(m), without Nesterov lookahead; the exact variant matters when comparing Muon results.",
    context: "1.1B · 5 training seeds · matrix lr = 0.02"
  },
  source8_generalist_s0053: {
    kind: "SOURCE-SEARCH WINNER",
    description: "Compress RMS-scaled Nesterov momentum with tanh, whiten row and column statistics, apply a polar transform, and restore the update norm. Best in the reported 201M search cohort.",
    context: "201M BPB: 0.819213 · lr = 0.024 · wd = 0.02"
  }
};

function renderProgram(program) {
  const detail = descriptions[program.id];
  byId("program-kind").textContent = detail.kind;
  byId("program-name").textContent = program.label;
  byId("program-description").textContent = detail.description;
  byId("program-context").textContent = detail.context;
  byId("code-filename").textContent = program.id + ".dsl";
  byId("download-dsl").href = "assets/" + program.id + ".dsl";
  byId("copy-status").textContent = "Exact experiment artifact";
  document.querySelectorAll("[data-program]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.program === program.id));
  });
  // Tokenize into text nodes: artifact content is never interpreted as HTML.
  const code = byId("dsl-code");
  code.replaceChildren();
  const tokens = program.dsl.split(/(\b(?:hparam|meta|state|update)\b|\b(?:sigmoid|nesterov|polar|rsqrt|row_mean|col_mean|square|sqrt|norm|rms|tanh)\b|\b\d+(?:\.\d+)?\b)/g);
  for (const token of tokens) {
    const span = document.createElement("span");
    span.textContent = token;
    if (/^(hparam|meta|state|update)$/.test(token)) span.className = "token-keyword";
    else if (/^(sigmoid|nesterov|polar|rsqrt|row_mean|col_mean|square|sqrt|norm|rms|tanh)$/.test(token)) span.className = "token-function";
    else if (/^\d/.test(token)) span.className = "token-number";
    code.append(span);
  }
}

function svgElement(name, attrs, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, String(value)));
  if (text !== undefined) element.textContent = text;
  return element;
}

function renderChart(data, metric) {
  const [muon, anneal] = data.target;
  const isBPB = metric === "bpb";
  const direction = isBPB ? "lower" : "higher";
  const values = data.target.flatMap(run => run.seeds.map(row => row[metric]));
  const min = Math.min(...values), max = Math.max(...values);
  const padding = (max - min) * 0.2;
  const bottom = min - padding, top = max + padding;
  const y = value => 20 + (top - value) / (top - bottom) * 190;
  const chart = svgElement("svg", {viewBox: "0 0 600 255", role: "img", "aria-labelledby": "plot-title plot-desc"});
  chart.append(svgElement("title", {id: "plot-title"}, `${metric.toUpperCase()} for five paired training seeds; ${direction} is better`));
  chart.append(svgElement("desc", {id: "plot-desc"}, "Orange circles show Muon; green circles show AnnealSink. Exact values are also in the individual seed results table below."));
  for (let i = 0; i < 5; i++) {
    const value = bottom + (top - bottom) * i / 4;
    chart.append(svgElement("line", {x1: 61, x2: 580, y1: y(value), y2: y(value), stroke: "#e4e7db", "stroke-dasharray": "3 5"}));
    chart.append(svgElement("text", {x: 48, y: y(value) + 4, "text-anchor": "end", fill: "#5f6f56", "font-size": 10}, value.toFixed(3)));
  }
  muon.seeds.forEach((row, index) => {
    const pair = anneal.seeds.find(other => other.seed === row.seed);
    const x = 109 + index * 103;
    chart.append(svgElement("line", {x1: x - 7, x2: x + 7, y1: y(row[metric]), y2: y(pair[metric]), stroke: "#acbba3", "stroke-width": 2}));
    [[row, x - 7, "#bb7754", "Muon"], [pair, x + 7, "#22735a", "AnnealSink"]].forEach(([point, cx, color, label]) => {
      const circle = svgElement("circle", {cx, cy: y(point[metric]), r: 5, fill: color, stroke: "#fffefa", "stroke-width": 1.6});
      circle.append(svgElement("title", {}, `${label}, seed ${point.seed}: ${fmt(point[metric])}`));
      chart.append(circle);
    });
    chart.append(svgElement("text", {x, y: 239, "text-anchor": "middle", fill: "#5f6f56", "font-size": 10}, "Seed " + row.seed));
  });
  byId("paired-chart").replaceChildren(chart);
  const wins = muon.seeds.filter(row => {
    const pair = anneal.seeds.find(other => other.seed === row.seed);
    return isBPB ? pair[metric] < row[metric] : pair[metric] > row[metric];
  }).length;
  byId("win-count").replaceChildren(document.createTextNode(String(wins)));
  const total = document.createElement("span");
  total.textContent = "/ 5";
  byId("win-count").append(total);
  byId("metric-description").textContent = isBPB ? "Validation bits per byte · lower is better" : "Centered downstream task score · higher is better";
  byId("summary-label").textContent = `${direction.toUpperCase()} ${metric.toUpperCase()}, PAIRED SEEDS`;
  byId("result-interpretation").textContent = isBPB ? "AnnealSink has lower validation BPB in every paired run under this recipe." : "AnnealSink has higher CORE in 4 of 5 paired runs. The mean gap is small relative to seed variation.";
  [muon, anneal].forEach((run, index) => {
    const prefix = index ? "anneal" : "muon";
    byId(prefix + "-mean").textContent = fmt(run.statistics[metric].mean);
    byId(prefix + "-sd").textContent = "± " + fmt(run.statistics[metric].sample_sd);
  });
  document.querySelectorAll("[data-metric]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.metric === metric));
  });
}

async function initialize() {
  try {
    const response = await fetch("data/research.json");
    if (!response.ok) throw new Error("Snapshot request failed");
    const data = await response.json();
    renderChart(data, "bpb");
    renderProgram(data.programs[0]);
    document.querySelectorAll("[data-metric]").forEach(button => {
      button.addEventListener("click", () => renderChart(data, button.dataset.metric));
    });
    document.querySelectorAll("[data-program]").forEach(button => {
      button.addEventListener("click", () => renderProgram(data.programs.find(program => program.id === button.dataset.program)));
    });
  } catch {
    byId("paired-chart").textContent = "The interactive snapshot could not be loaded. The seed results table below contains the reported values; reload to retry.";
    document.querySelectorAll("[data-metric], [data-program]").forEach(button => {button.disabled = true;});
  }
}

byId("copy-code").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(byId("dsl-code").textContent);
    byId("copy-status").textContent = "Copied to clipboard";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(byId("dsl-code"));
    selection.removeAllRanges();
    selection.addRange(range);
    byId("copy-status").textContent = "Code selected — copy with your keyboard or use Download";
  }
});
initialize();
