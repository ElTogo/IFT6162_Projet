(() => {
  const { weeks, targetKw } = window.dailyTarget;
  const weekSelect = document.querySelector("#week-select");
  const seriesStyle = [
    { name: "Hedged MPC", color: "#00746e", dash: [6, 3] },
    { name: "Random forest", color: "#9b5510", dash: [8, 3, 2, 3] },
    { name: "Neural policy", color: "#6045ad", dash: [2, 3] }
  ];
  const scale = document.querySelector("#grid-scale");
  const share = document.querySelector("#grid-share");
  const siteEquivalent = document.querySelector("#site-equivalent");
  const demand = document.querySelector("#week-demand");
  const delta = document.querySelector("#week-delta");
  const summary = document.querySelector("#week-result");
  const interval = document.querySelector("#week-interval");
  const reading = document.querySelector("#week-reading");
  const peak = values => values.reduce((high, value) => Math.max(high, value), -Infinity);
  const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
  document.querySelector("#week-scenario-notes").textContent =
    "Home EVs start plugged in and fully charged. On weekdays, each has a 70% chance of leaving around 09:00 and returning around 17:00. The emergency reserve stays above 70% SoC.";
  const totalDays = weeks.reduce((total, week) => total + week.days.length, 0);
  const total = (index, key) => weeks.reduce((sum, week) => sum + week.metrics[index][key], 0);
  const dateRange = week => `${week.days[0][0]} to ${week.days.at(-1)[0]}`;
  for (const [i, week] of weeks.entries()) weekSelect.add(new Option(dateRange(week), i));
  document.querySelector("#headline").textContent =
    `Hedged MPC lowered the modeled daily peak by at least ${targetKw} kW on ${total(0, "days_target_met")} of ${totalDays} held-out days. The random forest lowered it on ${total(1, "days_shaved")} days and reached the ${targetKw} kW target on ${total(1, "days_target_met")}.`;
  const allChecks = weeks.flatMap(week => week.metrics);
  document.querySelector("#home-policy-checks").textContent =
    `Across the three weeks and all controllers, the lowest connected SoC was ${(100 * Math.min(...allChecks.map(row => row.min_soc))).toFixed(3)}%. Total departure shortfall was ${allChecks.reduce((sum, row) => sum + row.departure_shortfall_kwh, 0).toFixed(2)} kWh, and measured transformer violations were ${allChecks.reduce((sum, row) => sum + row.import_overload_kwh + row.export_overload_kwh, 0).toFixed(2)} kWh.`;
  for (const [index, trace] of seriesStyle.entries()) {
    const row = document.querySelector("#home-total-peaks").insertRow();
    [trace.name, "days_shaved", "days_target_met", "days_raised"].map(
      (value, i) => i ? `${total(index, value)}/${totalDays}` : value).forEach(value => {
      row.insertCell().textContent = value;
    });
  }

  function drawTable() {
    const week = weeks[Number(weekSelect.value)];
    interval.max = week.rows.length - 1;
    const baselinePeak = peak(week.rows.map(row => row[1]));
    interval.value = week.rows.findIndex(row => row[1] === baselinePeak);
    document.querySelector("#home-daily-caption").textContent = `Selected week · ${dateRange(week)}`;
    const table = document.querySelector("#home-daily-peaks");
    table.replaceChildren();
    for (const [date, ...reductions] of week.days) {
      const row = table.insertRow();
      [date, ...reductions.map(signed)].forEach(value => { row.insertCell().textContent = value; });
    }
  }

  function plot(canvas, series, unit, timestamps, archivedMwPerUnit = null) {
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
    const right = w - (scale.value === "province" ? 16 : 62);
    const x = i => 60 + i * (right - 60) / Math.max(1, timestamps.length - 1);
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
    ctx.textAlign = "center";
    const boundaries = timestamps.flatMap((stamp, i) => i === 0 ||
      stamp.slice(0, 10) !== timestamps[i - 1].slice(0, 10) ? [i] : []);
    boundaries.forEach((index, day) => {
      if (w >= 530 || day % 2 === 0) ctx.fillText(timestamps[index].slice(5, 10), x(index), h - 9);
    });
    for (const { values, color, dash = [] } of series) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.setLineDash(dash);
      ctx.beginPath();
      values.forEach((value, index) => index ? ctx.lineTo(x(index), y(value)) : ctx.moveTo(x(0), y(value)));
      ctx.stroke();
    }
    const selected = Number(interval.value);
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "#718694";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x(selected), 20);
    ctx.lineTo(x(selected), h - 28);
    ctx.stroke();
    for (const { values, color } of series) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x(selected), y(values[selected]), 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function draw() {
    const week = weeks[Number(weekSelect.value)];
    const { rows } = week;
    document.querySelector("#week-period").textContent = `${dateRange(week)} · Québec local time`;
    const archived = rows.map(row => row[1]);
    const timestamps = rows.map(row => row[0]);
    const province = scale.value === "province";
    const kwPerMw = 1000;
    const localShare = Number(share.value);
    siteEquivalent.textContent = Math.round(1 / localShare).toLocaleString("en-CA");
    const baseline = province ? archived : archived.map(value => value * localShare * kwPerMw);
    const multiplier = province ? 1 / (localShare * kwPerMw) : 1;
    const effects = seriesStyle.map((style, index) => ({
      ...style, values: rows.map(row => multiplier * row[2 + index])
    }));
    const adjusted = effects.map(trace => ({
      ...trace, values: baseline.map((value, i) => value + trace.values[i])
    }));
    const unit = province ? "MW" : "kW";
    plot(demand, [{ values: baseline, color: "#617684" }, ...adjusted],
      province ? "Québec demand (MW)" : "Modeled local demand (kW)", timestamps,
      province ? null : 1 / (localShare * kwPerMw));
    plot(delta, [{ values: rows.map(() => 0), color: "#617684" }, ...effects],
      `Change in demand (${unit})`, timestamps);
    const peakChange = adjusted.map(trace => signed(peak(trace.values) - peak(baseline)));
    summary.textContent = "Weekly peak change · " +
      seriesStyle.map((trace, i) => `${trace.name} ${peakChange[i]} ${unit}`).join(" · ") + ".";
    const selected = Number(interval.value);
    reading.textContent = `${timestamps[selected]} Québec time · archive ${archived[selected].toFixed(2)} MW · ` +
      effects.map(trace => `${trace.name} ${signed(trace.values[selected])} ${unit}`).join(" · ");
    demand.setAttribute("aria-label", province ? "Archived and adjusted Québec demand in MW" :
      "Archived Hydro-Québec demand in MW on the right and local demand in kW on the left");
    delta.setAttribute("aria-label", `Demand change in ${unit}`);
  }

  weekSelect.addEventListener("change", () => { drawTable(); draw(); });
  interval.addEventListener("input", draw);
  scale.addEventListener("change", draw);
  share.addEventListener("change", draw);
  new ResizeObserver(draw).observe(demand);
  drawTable();
  draw();
})();
