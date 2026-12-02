(() => {
  const { rows, stations, days } = window.commuteWeek;
  const input = document.querySelector("#station-count");
  const demand = document.querySelector("#week-demand");
  const delta = document.querySelector("#week-delta");
  const summary = document.querySelector("#week-result");
  const archived = rows.map(row => row[1]);
  input.max = stations;
  input.value = stations;
  document.querySelector("#station-range").textContent = `Enter a whole number from 0 to ${stations}.`;
  document.querySelector("#week-period").textContent =
    `${rows[0][0].slice(0, 10)} to ${rows.at(-1)[0].slice(0, 10)} · ${days} days · Québec local time`;

  function plot(canvas, series, unit) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    let low = Infinity, high = -Infinity;
    for (const { values } of series) for (const value of values) {
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
    const margin = Math.max(1, (high - low) * .05);
    low -= margin;
    high += margin;
    const x = i => 60 + i * (w - 76) / Math.max(1, rows.length - 1);
    const y = value => 26 + (high - value) * (h - 57) / (high - low);
    ctx.font = "12px system-ui";
    ctx.fillStyle = "#48616a";
    ctx.fillText(unit, 12, 16);
    for (let i = 0; i <= 4; i++) {
      const value = low + (high - low) * i / 4;
      ctx.strokeStyle = "#d5e2e3";
      ctx.beginPath();
      ctx.moveTo(x(0), y(value));
      ctx.lineTo(w - 16, y(value));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(value.toFixed(0), 54, y(value) + 4);
    }
    const ticks = Math.min(days + 1, w < 530 ? 4 : 8);
    ctx.textAlign = "center";
    for (let tick = 0; tick < ticks; tick++) {
      const index = Math.round(tick * (rows.length - 1) / (ticks - 1));
      ctx.fillText(days === 1 ? rows[index][0].slice(11) : rows[index][0].slice(5, 10), x(index), h - 9);
    }
    for (const { values, color, dashed } of series) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.setLineDash(dashed ? [5, 3] : []);
      ctx.beginPath();
      values.forEach((value, index) => index ? ctx.lineTo(x(index), y(value)) : ctx.moveTo(x(0), y(value)));
      ctx.stroke();
    }
  }

  function draw() {
    if (!input.value || !input.validity.valid) {
      summary.textContent = `Enter a whole station count between 0 and ${stations}.`;
      return;
    }
    const count = input.valueAsNumber;
    const effect = rows.map(row => row[2].slice(0, count).reduce((total, power) => total + power, 0));
    const adjusted = archived.map((value, index) => value + effect[index] / 1000);
    plot(demand, [{ values: archived, color: "#617684" },
      { values: adjusted, color: "#00746e", dashed: true }], "Québec demand (MW)");
    plot(delta, [{ values: effect.map(() => 0), color: "#617684", dashed: true },
      { values: effect, color: "#00746e" }], "Fleet effect (kW) · negative means relief");
    const peakChange = (adjusted.reduce((peak, value) => Math.max(peak, value), -Infinity) -
      archived.reduce((peak, value) => Math.max(peak, value), -Infinity)) * 1000;
    summary.textContent = `Peak change across the replay with ${count} of ${stations} stations: ${peakChange > 0.005 ? "+" : ""}${peakChange.toFixed(2)} kW.`;
  }

  input.addEventListener("input", draw);
  new ResizeObserver(draw).observe(demand);
  draw();
})();
