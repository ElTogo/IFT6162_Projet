const { metrics, traces } = window.projectResults;
const labels = { afap: "AFAP", mpc: "Online MPC", policy: "Learned policy" };
const colors = { afap: "#86500b", mpc: "#00776c", policy: "#6045ad", limit: "#516671", demand: "#142d37" };
const day = document.querySelector("#day");
const signal = document.querySelector("#signal");
const canvas = document.querySelector("#chart");
const average = (rows, key) => rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
const format = value => (value > 0 ? "+" : "") + value.toFixed(2);
for (const date of Object.keys(traces).sort()) day.add(new Option(date, date));
day.value = "2023-11-13";
document.querySelector("#headline").textContent =
  `Across four workdays, online MPC averaged ${format(average(metrics.mpc, "peak_reduction_kw"))} kW of peak reduction and the learned policy averaged ${format(average(metrics.policy, "peak_reduction_kw"))} kW.`;
for (const id of Object.keys(labels)) {
  const row = document.querySelector("#metrics").insertRow();
  for (const value of [labels[id], format(average(metrics[id], "peak_reduction_kw")),
    average(metrics[id], "net_energy_cost_eur").toFixed(2),
    average(metrics[id], "departure_target_met_pct").toFixed(1) + "%",
    average(metrics[id], "mean_decision_ms").toFixed(3)]) row.insertCell().textContent = value;
}
function draw() {
  const dataset = traces[day.value];
  const index = { site: 1, fleet: 3, province: 4 }[signal.value];
  const series = index === 4 ? [["demand", dataset.afap.map(row => row[index])]] :
    Object.keys(labels).map(id => [id, dataset[id].map(row => row[index])]);
  if (index === 1) series.push(["limit", dataset.mpc.map(row => row[2])]);
  const bounds = series.flatMap(([, values]) => values);
  if (index !== 4) bounds.push(0);
  const min = Math.min(...bounds), max = Math.max(...bounds);
  const padding = Math.max(1, (max - min) * .08);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const x = i => 61 + i * (w - 80) / (dataset.mpc.length - 1);
  const y = value => 12 + (max + padding - value) * (h - 46) / (max - min + padding * 2);
  ctx.font = "12px system-ui";
  for (let i = 0; i <= 4; i++) {
    const value = min + (max - min) * i / 4;
    ctx.strokeStyle = "#d5e2e3";
    ctx.beginPath(); ctx.moveTo(x(0), y(value)); ctx.lineTo(w - 19, y(value)); ctx.stroke();
    ctx.fillStyle = "#48616a"; ctx.textAlign = "right"; ctx.fillText(value.toFixed(0), 54, y(value) + 4);
  }
  for (let i = 0; i <= 4; i++) {
    const t = Math.round(i * (dataset.mpc.length - 1) / 4);
    ctx.textAlign = "center"; ctx.fillText(dataset.mpc[t][0], x(t), h - 8);
  }
  const lineNames = { ...labels, limit: "Import cap", demand: "Measured Québec demand" };
  for (const [id, values] of series) {
    ctx.strokeStyle = colors[id]; ctx.lineWidth = id === "limit" ? 1.5 : 2;
    ctx.setLineDash(id === "limit" ? [5, 4] : id === "policy" ? [3, 2] : []);
    ctx.beginPath(); values.forEach((v, i) => i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))); ctx.stroke();
  }
  document.querySelector("#legend").replaceChildren(...series.map(([id], i) => {
    const item = document.createElement("span");
    item.style.color = colors[id]; item.textContent = (i ? " · " : "") + lineNames[id]; return item;
  }));
  canvas.setAttribute("aria-label", signal.selectedOptions[0].textContent + " for " + day.value + ", Québec local time");
  document.querySelector("#day-result").textContent = "Daily peak reduction · " +
    Object.keys(labels).map(id => labels[id] + " " + format(metrics[id].find(row => row.scenario === day.value).peak_reduction_kw) + " kW").join(" · ");
}
day.addEventListener("change", draw);
signal.addEventListener("change", draw);
new ResizeObserver(draw).observe(canvas);
draw();
