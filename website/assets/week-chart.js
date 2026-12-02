(() => {
  const { rows, stations, days, peaks, policy: checks } = window.homeWeek;
  const hasForest = Boolean(peaks.forest) && rows.every(row => Number.isFinite(row[4]));
  if (hasForest) document.querySelectorAll("[data-forest]").forEach(element => { element.hidden = false; });
  const input = document.querySelector("#station-count");
  const scale = document.querySelector("#grid-scale");
  const share = document.querySelector("#grid-share");
  const range = document.querySelector("#week-range");
  const siteEquivalent = document.querySelector("#site-equivalent");
  const demand = document.querySelector("#week-demand");
  const delta = document.querySelector("#week-delta");
  const summary = document.querySelector("#week-result");
  const peak = values => values.reduce((high, value) => Math.max(high, value), -Infinity);
  const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
  input.value = stations;
  input.max = stations;
  const firstDate = rows[0][0].slice(0, 10);
  const firstDay = rows.filter(row => row[0].startsWith(firstDate));
  document.querySelector("#station-range").textContent =
    `0–${stations}. ${hasForest ? "Both learned traces use" : "The neural trace uses"} all ${stations}.`;
  document.querySelector("#week-scenario-notes").textContent =
    "Home EVs start plugged in and fully charged. On weekdays, each has a 70% chance of leaving around 09:00 and returning around 17:00. Returning cars start at full charge minus a sampled trip, with a continuous emergency reserve above 70%.";
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  document.querySelector("#home-policy-checks").textContent =
    `Across ${rows.length} intervals, the policy's lowest connected SoC was ${(100 * checks.minSoc).toFixed(3)}%, with ${checks.shortfall.toFixed(2)} kWh departure shortfall and ${checks.overload.toFixed(2)} kWh import overload. Average peak reduction was ${signed(mean(Object.values(peaks.policy)))} kW for the policy and ${signed(mean(Object.values(peaks.mpc)))} kW for MPC.`;
  const tableView = document.querySelector("#home-results-view");
  const dailyBaseline = new Map();
  for (const [timestamp, reading] of rows) {
    const date = timestamp.slice(0, 10);
    dailyBaseline.set(date, Math.max(dailyBaseline.get(date) ?? -Infinity, reading));
  }
  const controllers = [["mpc", "Online MPC"], ["policy", "Neural policy"]];
  if (hasForest) controllers.push(["forest", "Random forest"]);
  const showMw = value => value.toLocaleString("en-CA", {
    minimumFractionDigits: 5, maximumFractionDigits: 5
  });

  function renderResults() {
    const compare = tableView.value === "comparison";
    const head = document.querySelector("#home-peaks-head");
    const body = document.querySelector("#home-daily-peaks");
    head.replaceChildren();
    body.replaceChildren();
    const columns = ["Date", ...(compare ? ["Original peak (MW)"] : []),
      ...controllers.map(([, label]) => compare ? label : `${label} (kW)`)];
    for (const label of columns) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      head.append(th);
    }
    for (const date of Object.keys(peaks.mpc)) {
      const row = body.insertRow();
      const baseline = dailyBaseline.get(date);
      row.insertCell().textContent = date;
      if (compare) row.insertCell().textContent = showMw(baseline);
      for (const [key] of controllers) {
        const reduction = peaks[key][date];
        const cell = row.insertCell();
        if (compare) {
          cell.textContent = `${showMw(baseline - reduction / 1000)} MW`;
          const difference = document.createElement("span");
          difference.className = "peak-difference";
          difference.textContent = `${signed(reduction)} kW`;
          cell.append(difference);
        } else {
          cell.textContent = signed(reduction);
        }
      }
    }
    document.querySelector("#home-results-units").textContent = compare
      ? "Each controller shows its adjusted peak in MW and the original peak minus that value in kW. Positive differences mean relief. Both views use all 20 stations."
      : "Positive values in kW mean the controller lowered the day's peak. Both views use all 20 stations.";
  }

  tableView.addEventListener("change", renderResults);
  renderResults();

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
    for (const { values, color, dash = [] } of series) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.setLineDash(dash);
      ctx.beginPath();
      values.forEach((value, index) => index ? ctx.lineTo(x(index), y(value)) : ctx.moveTo(x(0), y(value)));
      ctx.stroke();
    }
  }

  function draw() {
    const oneDay = range.value === "day" || days === 1;
    const shown = oneDay ? firstDay : rows;
    const archived = shown.map(row => row[1]);
    const timeLabels = shown.map(row => oneDay ? row[0].slice(11) : row[0].slice(5, 10));
    document.querySelector("#week-period").textContent = oneDay ?
      `${firstDate} · First day · Québec local time` :
      `${firstDate} to ${rows.at(-1)[0].slice(0, 10)} · ${days} days · Québec local time`;
    if (!input.value || !input.validity.valid) {
      summary.textContent = `Enter a whole station count between 0 and ${stations}.`;
      return;
    }
    const count = input.valueAsNumber;
    const province = scale.value === "province";
    const kwPerMw = 1000;
    const localShare = Number(share.value);
    siteEquivalent.textContent = Math.round(1 / localShare).toLocaleString("en-CA");
    const baseline = province ? archived : archived.map(value => value * localShare * kwPerMw);
    const multiplier = province ? 1 / (localShare * kwPerMw) : 1;
    const effects = [
      { values: shown.map(row => multiplier * row[2].slice(0, count).reduce((sum, power) => sum + power, 0)),
        color: "#00746e", dash: [6, 3] },
      { values: shown.map(row => multiplier * row[3]), color: "#6045ad", dash: [2, 3] }
    ];
    if (hasForest) effects.push({
      values: shown.map(row => multiplier * row[4]), color: "#9b5510", dash: [8, 3, 2, 3]
    });
    const adjusted = effects.map(trace => ({
      ...trace, values: baseline.map((value, i) => value + trace.values[i])
    }));
    const unit = province ? "MW" : "kW";
    plot(demand, [{ values: baseline, color: "#617684" }, ...adjusted],
      province ? "Québec demand (MW)" : "Modeled local demand (kW)", timeLabels,
      province ? null : 1 / (localShare * kwPerMw));
    plot(delta, [{ values: shown.map(() => 0), color: "#617684" }, ...effects],
      `Change in demand (${unit}) · negative means relief`, timeLabels);
    const peakChange = adjusted.map(trace => signed(peak(trace.values) - peak(baseline)));
    summary.textContent = `${oneDay ? "First-day" : "Weekly"} peak change · MPC (${count} stations) ${peakChange[0]} ${unit} · learned policy (${stations} stations) ${peakChange[1]} ${unit}.`;
    if (hasForest) {
      summary.textContent += ` Random forest (${stations} stations) ${peakChange[2]} ${unit}.`;
    }
    demand.setAttribute("aria-label", province ? "Archived and adjusted Québec demand in MW" :
      "Archived Hydro-Québec demand in MW on the right and local demand in kW on the left");
    delta.setAttribute("aria-label", `Demand change in ${unit}`);
  }

  input.addEventListener("input", draw);
  scale.addEventListener("change", draw);
  share.addEventListener("change", draw);
  range.addEventListener("change", draw);
  new ResizeObserver(draw).observe(demand);
  draw();
})();
