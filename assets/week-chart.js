(() => {
  const { rows, stations, days } = window.commuteWeek;
  const input = document.querySelector("#station-count");
  const scale = document.querySelector("#grid-scale");
  const share = document.querySelector("#grid-share");
  const siteEquivalent = document.querySelector("#site-equivalent");
  const windowSize = document.querySelector("#week-window");
  const demand = document.querySelector("#week-demand");
  const delta = document.querySelector("#week-delta");
  const summary = document.querySelector("#week-result");
  const archived = rows.map(row => row[1]);
  const peak = values => values.reduce((high, value) => Math.max(high, value), -Infinity);
  const peakHour = rows[archived.indexOf(peak(archived))][0].slice(0, 13);
  const peakStart = rows.findIndex(row => row[0].startsWith(peakHour));
  const samplesInPeakHour = rows.filter(row => row[0].startsWith(peakHour)).length;
  input.max = stations;
  input.value = stations;
  document.querySelector("#station-range").textContent = `Enter a whole number from 0 to ${stations}.`;
  document.querySelector("#week-period").textContent =
    `${rows[0][0].slice(0, 10)} to ${rows.at(-1)[0].slice(0, 10)} · ${days} days · Québec local time`;

  function plot(canvas, series, unit, timeLabels, archivedMwPerUnit = null) {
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
    const margin = Math.max(1, (high - low) * .08);
    low -= margin;
    high += margin;
    const right = w - (archivedMwPerUnit === null ? 16 : 62);
    const x = i => 60 + i * (right - 60) / Math.max(1, timeLabels.length - 1);
    const y = value => 26 + (high - value) * (h - 57) / (high - low);
    ctx.font = "12px system-ui";
    ctx.fillStyle = "#48616a";
    ctx.fillText(unit, 12, 16);
    if (archivedMwPerUnit !== null) {
      ctx.textAlign = "right";
      ctx.fillText("Original (MW)", w - 7, 16);
    }
    for (let i = 0; i <= 4; i++) {
      const value = low + (high - low) * i / 4;
      ctx.strokeStyle = "#d5e2e3";
      ctx.beginPath();
      ctx.moveTo(x(0), y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(value.toFixed(0), 54, y(value) + 4);
      if (archivedMwPerUnit !== null) {
        ctx.textAlign = "left";
        ctx.fillText((value * archivedMwPerUnit).toFixed(0), right + 6, y(value) + 4);
      }
    }
    const ticks = Math.min(timeLabels.length, w < 530 ? 4 : 8);
    ctx.textAlign = "center";
    for (let tick = 0; tick < ticks; tick++) {
      const index = Math.round(tick * (timeLabels.length - 1) / Math.max(1, ticks - 1));
      ctx.fillText(timeLabels[index], x(index), h - 9);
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
    const sitePower = rows.map(row => row[2].slice(0, count).reduce((total, power) => total + power, 0));
    const province = scale.value === "province";
    const kwPerMw = 1000;
    const localShare = Number(share.value);
    siteEquivalent.textContent = Math.round(1 / localShare).toLocaleString("en-CA");
    const baseline = province ? archived : archived.map(value => value * localShare * kwPerMw);
    const effect = province ? sitePower.map(power => power / (localShare * kwPerMw)) : sitePower;
    const adjusted = baseline.map((value, index) => value + effect[index]);
    const zoom = windowSize.value === "peak";
    const visible = values => zoom ? values.slice(peakStart, peakStart + samplesInPeakHour) : values;
    const timeLabels = visible(rows).map(row => zoom || days === 1 ? row[0].slice(11) : row[0].slice(5, 10));
    const unit = province ? "MW" : "kW";
    plot(demand, [{ values: visible(baseline), color: "#617684" },
      { values: visible(adjusted), color: "#00746e", dashed: true }],
      province ? "Québec demand (MW)" : "Modeled local demand (kW)", timeLabels,
      province ? null : 1 / (localShare * kwPerMw));
    plot(delta, [{ values: visible(effect).map(() => 0), color: "#617684", dashed: true },
      { values: visible(effect), color: "#00746e" }],
      `Change in demand (${unit}) · negative means relief`, timeLabels);
    const peakChange = peak(adjusted) - peak(baseline);
    const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
    summary.textContent = `${zoom ? `Zoomed to the baseline peak hour, ${rows[peakStart][0]}. ` : ""}Peak change across the full replay with ${count} of ${stations} stations per site: ${signed(peakChange)} ${unit}.`;
    demand.setAttribute("aria-label", province ? "Archived and adjusted Québec demand in MW" :
      "Archived Hydro-Québec demand in MW on the right and local demand in kW on the left");
    delta.setAttribute("aria-label", `Demand change in ${unit}`);
  }

  input.addEventListener("input", draw);
  scale.addEventListener("change", draw);
  share.addEventListener("change", draw);
  windowSize.addEventListener("change", draw);
  new ResizeObserver(draw).observe(demand);
  draw();
})();
