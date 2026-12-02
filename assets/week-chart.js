(() => {
  const datasets = { home: window.homeWeek, workplace: window.commuteWeek };
  const input = document.querySelector("#station-count");
  const scenario = document.querySelector("#week-scenario");
  const controller = document.querySelector("#week-controller");
  const scale = document.querySelector("#grid-scale");
  const share = document.querySelector("#grid-share");
  const siteEquivalent = document.querySelector("#site-equivalent");
  const windowSize = document.querySelector("#week-window");
  const demand = document.querySelector("#week-demand");
  const delta = document.querySelector("#week-delta");
  const summary = document.querySelector("#week-result");
  const peak = values => values.reduce((high, value) => Math.max(high, value), -Infinity);
  const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
  input.value = datasets.home.stations;
  const { peaks, policy: checks, rows: homeRows } = datasets.home;
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  document.querySelector("#home-policy-checks").textContent =
    `Across ${homeRows.length} intervals, the policy's lowest connected SoC was ${(100 * checks.minSoc).toFixed(3)}%, with ${checks.shortfall.toFixed(2)} kWh departure shortfall and ${checks.overload.toFixed(2)} kWh import overload. Average peak reduction was ${signed(mean(Object.values(peaks.policy)))} kW for the policy and ${signed(mean(Object.values(peaks.mpc)))} kW for MPC.`;
  for (const date of Object.keys(peaks.mpc)) {
    const row = document.querySelector("#home-daily-peaks").insertRow();
    [date, signed(peaks.mpc[date]), signed(peaks.policy[date])].forEach(value => {
      row.insertCell().textContent = value;
    });
  }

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
    const home = scenario.value === "home";
    const { rows, stations, days } = datasets[scenario.value];
    controller.options[1].disabled = !home;
    if (!home) controller.value = "mpc";
    const policy = controller.value === "policy";
    input.disabled = policy;
    input.max = stations;
    document.querySelector("#station-range").textContent = policy ?
      `Policy trace covers all ${stations} stations.` : `Enter a whole number from 0 to ${stations}.`;
    document.querySelector("#week-period").textContent =
      `${rows[0][0].slice(0, 10)} to ${rows.at(-1)[0].slice(0, 10)} · ${days} days · Québec local time`;
    document.querySelector("#week-scenario-notes").textContent = home ?
      "Home EVs start plugged in and fully charged. On weekdays, each has a 70% chance of leaving around 09:00 and returning around 17:00. Returning cars start at full charge minus a sampled trip, with a continuous emergency reserve above 70%." :
      "Workplace EVs arrive around 08:00 and leave around 17:00 on weekdays. The MPC replay includes recorded power at each station.";
    if (!policy && (!input.value || !input.validity.valid)) {
      summary.textContent = `Enter a whole station count between 0 and ${stations}.`;
      return;
    }
    const count = policy ? stations : input.valueAsNumber;
    const sitePower = rows.map(row => policy ? row[3] :
      row[2].slice(0, count).reduce((total, power) => total + power, 0));
    const archived = rows.map(row => row[1]);
    const peakHour = rows[archived.indexOf(peak(archived))][0].slice(0, 13);
    const peakStart = rows.findIndex(row => row[0].startsWith(peakHour));
    const samplesInPeakHour = rows.filter(row => row[0].startsWith(peakHour)).length;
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
    summary.textContent = `${zoom ? `Zoomed to the baseline peak hour, ${rows[peakStart][0]}. ` : ""}Peak change across the full replay with ${count} of ${stations} stations per site: ${signed(peakChange)} ${unit}.`;
    demand.setAttribute("aria-label", province ? "Archived and adjusted Québec demand in MW" :
      "Archived Hydro-Québec demand in MW on the right and local demand in kW on the left");
    delta.setAttribute("aria-label", `Demand change in ${unit}`);
  }

  input.addEventListener("input", draw);
  scenario.addEventListener("change", draw);
  controller.addEventListener("change", draw);
  scale.addEventListener("change", draw);
  share.addEventListener("change", draw);
  windowSize.addEventListener("change", draw);
  new ResizeObserver(draw).observe(demand);
  draw();
})();
