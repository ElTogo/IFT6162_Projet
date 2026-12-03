(() => {
  const controls = {
    reserve: document.querySelector("#chart-soc"), tableReserve: document.querySelector("#table-soc"),
    stations: document.querySelector("#station-count"),
    range: document.querySelector("#week-range"), scale: document.querySelector("#grid-scale"),
    share: document.querySelector("#grid-share"), metric: document.querySelector("#home-results-view"),
    day: document.querySelector("#day"), signal: document.querySelector("#signal")
  };
  const byId = id => document.getElementById(id);
  if (!window.peakSweep) {
    byId("week-result").textContent = "The replay data did not load. Reload the page to try again.";
    return;
  }
  const baselineStyle = {id: "base", name: "Base Hydro-Québec demand", color: "#646f7a"};
  const controllers = [
    {id: "mpc", name: "Online MPC", color: "#1d4e9e"},
    {id: "neural", name: "Neural net", color: "#d7263d", dash: [2, 3]},
    {id: "forest", name: "Random forest", color: "#2377b6", dash: [8, 3, 2, 3]}
  ];
  const cap = {id: "cap", name: "Transformer import cap", color: "#617684", dash: [5, 4]};
  const toggles = new Map([...document.querySelectorAll(".trace-controls input")].map(input => [input.value, input]));
  const money = new Intl.NumberFormat("en-CA", {style: "currency", currency: "CAD", currencyDisplay: "code"});
  const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
  const peak = values => Math.max(...values);
  const dataset = () => window.peakSweep[controls.reserve.value];
  const selectedWeek = () => dataset().weeks[0];
  const dateRange = week => `${week.days[0].date} to ${week.days.at(-1).date}`;
  controls.stations.max = 20;
  controls.stations.value = 20;
  byId("station-range").textContent = "0–20. Neural and forest traces always use all 20.";

  function weekBounds(siteScale) {
    const demand = [Infinity, -Infinity];
    const fleet = [0, 0];
    for (const reserve of Object.values(window.peakSweep)) {
      for (const day of reserve.weeks[0].days) {
        for (const [, archived, stations, neural, forest] of day.samples) {
          let mpc = 0;
          const effects = [0, neural, forest, ...stations.map(power => (mpc += power))];
          const low = Math.min(...effects);
          const high = Math.max(...effects);
          fleet[0] = Math.min(fleet[0], low);
          fleet[1] = Math.max(fleet[1], high);
          demand[0] = Math.min(demand[0], archived * siteScale + low);
          demand[1] = Math.max(demand[1], archived * siteScale + high);
        }
      }
    }
    return {demand, fleet};
  }

  function plot(canvas, series, unit, labels, {originalScale = null, peakStart = null, yBounds = null} = {}) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const bounds = series.flatMap(trace => trace.values);
    ctx.fillStyle = "#5f6b76";
    ctx.font = "12px system-ui";
    if (!bounds.length && !yBounds) {
      ctx.fillText("Choose a series to display.", 12, 24);
      return;
    }
    const [low, high] = yBounds ?? [Math.min(...bounds), Math.max(...bounds)];
    const margin = Math.max(0.01, (high - low) * .08);
    const right = w - (originalScale === null ? 16 : 62);
    const x = i => 60 + i * (right - 60) / Math.max(1, labels.length - 1);
    const y = value => 26 + (high + margin - value) * (h - 58) / (high - low + 2 * margin);
    if (peakStart !== null) {
      ctx.fillStyle = "#e9edf1";
      ctx.fillRect(x(peakStart), 26, x(Math.min(peakStart + 4, labels.length - 1)) - x(peakStart), h - 58);
      ctx.fillStyle = "#5f6b76";
    }
    ctx.fillText(unit, 12, 16);
    if (originalScale !== null) {
      ctx.textAlign = "right";
      ctx.fillText("Original (MW)", w - 7, 16);
    }
    for (let i = 0; i <= 4; i++) {
      const value = low + (high - low) * i / 4;
      ctx.strokeStyle = "#dce2e8";
      ctx.beginPath();
      ctx.moveTo(x(0), y(value));
      ctx.lineTo(right, y(value));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(value.toFixed(high - low < 20 ? 2 : 0), 54, y(value) + 4);
      if (originalScale !== null) {
        ctx.textAlign = "left";
        ctx.fillText((value * originalScale).toFixed(0), right + 6, y(value) + 4);
      }
    }
    const ticks = Math.min(labels.length, w < 530 ? 4 : 7);
    ctx.textAlign = "center";
    for (let i = 0; i < ticks; i++) {
      const index = Math.round(i * (labels.length - 1) / Math.max(1, ticks - 1));
      ctx.fillText(labels[index], x(index), h - 9);
    }
    for (const trace of series) {
      ctx.strokeStyle = trace.color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(trace.dash || []);
      ctx.beginPath();
      trace.values.forEach((value, index) => index ? ctx.lineTo(x(index), y(value)) : ctx.moveTo(x(0), y(value)));
      ctx.stroke();
    }
  }

  function legend(element, series) {
    element.replaceChildren(...series.map(trace => {
      const label = document.createElement("span");
      label.dataset.trace = trace.id;
      label.textContent = trace.name;
      return label;
    }));
  }

  function drawWeek() {
    const week = selectedWeek();
    const oneDay = controls.range.value === "day";
    const days = oneDay ? week.days.slice(0, 1) : week.days;
    const rows = days.flatMap(day => day.samples);
    const labels = days.flatMap(day => day.samples.map(row => oneDay ? row[0] : day.date.slice(5)));
    byId("week-period").textContent = `${oneDay ? days[0].date : dateRange(week)} · Québec local time`;
    const share = Number(controls.share.value);
    byId("site-equivalent").textContent = Math.round(1 / share).toLocaleString("en-CA");
    if (!controls.stations.value || !controls.stations.validity.valid) {
      byId("week-result").textContent = "Enter a whole MPC station count between 0 and 20.";
      return;
    }
    const count = controls.stations.valueAsNumber;
    const province = controls.scale.value === "province";
    const unit = province ? "MW" : "kW";
    const archived = rows.map(row => row[1] * (province ? 1 : 1000 * share));
    const multiplier = province ? 1 / (1000 * share) : 1;
    const bounds = weekBounds(1000 * share);
    const effects = controllers.map((trace, index) => ({
      ...trace, values: rows.map(row => multiplier * (index === 0
        ? row[2].slice(0, count).reduce((sum, value) => sum + value, 0) : row[2 + index]))
    })).filter(trace => toggles.get(trace.id).checked);
    const showBase = toggles.get("base").checked;
    const adjusted = effects.map(trace => ({...trace, values: archived.map((value, i) => value + trace.values[i])}));
    const original = showBase ? [{...baselineStyle, values: archived}] : [];
    const zero = showBase ? [{...baselineStyle, values: rows.map(() => 0)}] : [];
    plot(byId("week-demand"), [...original, ...adjusted], `Demand (${unit})`, labels,
      {originalScale: province ? null : 1 / (1000 * share), yBounds: bounds.demand.map(value => value * multiplier)});
    plot(byId("week-delta"), [...zero, ...effects], `Fleet effect (${unit}) · negative means relief`, labels,
      {yBounds: bounds.fleet.map(value => value * multiplier)});
    legend(byId("week-legend"), [...original, ...effects]);
    const change = adjusted.map(trace =>
      `${trace.name} ${signed(peak(trace.values) - peak(archived))} ${unit}`);
    byId("week-result").textContent = change.length ?
      `${oneDay ? "First-day" : "Weekly"} peak change · ${change.join(" · ")}.` :
      "Select a controller to see its change from the base demand.";
  }

  function addRow(table, values) {
    const row = table.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }

  function drawTables() {
    const cad = controls.metric.value === "cad";
    const head = byId("home-peaks-head"), body = byId("home-daily-peaks"), totals = byId("metrics");
    head.replaceChildren();
    body.replaceChildren();
    totals.replaceChildren();
    for (const label of ["Date", ...controllers.map(trace => `${trace.name} (${cad ? "CAD" : "kW"})`)]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = label;
      head.append(cell);
    }
    for (const day of selectedWeek().days) {
      addRow(body, [day.date, ...(cad ? day.costs.map(value => money.format(-value)) :
        day.reductions.map(signed))]);
    }
    byId("home-results-units").textContent = cad
      ? "Energy savings equal export revenue minus charging cost, relative to zero EV energy cost without the fleet. These figures use all 20 stations."
      : "Peak reduction equals the original daily peak minus adjusted daily peak. Positive values mean relief. These figures use all 20 stations.";
    const days = selectedWeek().days;
    const dayCount = days.length;
    byId("summary-scope").textContent = `${controls.reserve.value}% minimum battery reserve · ${dayCount} matched days.`;
    for (const [index, [lower, higher, cost]] of dataset().summary.entries()) {
      addRow(totals, [controllers[index].name, lower, higher, dayCount - lower - higher, money.format(-cost)]);
    }
  }

  function refreshDays() {
    const previous = controls.day.selectedIndex;
    controls.day.replaceChildren(...selectedWeek().days.map((day, i) => new Option(day.date, String(i))));
    controls.day.selectedIndex = Math.max(0, previous);
  }

  function drawReplay() {
    const day = selectedWeek().days[Number(controls.day.value)];
    const mode = controls.signal.value;
    const rows = day.samples;
    const highestDemand = peak(rows.map(row => row[1]));
    const peakStart = rows.findIndex(row => row[1] === highestDemand);
    let series;
    if (mode === "province") {
      series = [{...baselineStyle, values: rows.map(row => row[1])}];
    } else if (mode === "site") {
      series = controllers.map((trace, i) => ({...trace, values: rows.map(row => row[5 + i])}));
      series.push({...cap, values: rows.map(row => row[8])});
    } else {
      series = controllers.map((trace, i) => ({...trace, values: rows.map(row => i === 0
        ? row[2].reduce((sum, power) => sum + power, 0) : row[2 + i])}));
    }
    plot(byId("chart"), series, controls.signal.selectedOptions[0].textContent, rows.map(row => row[0]), {peakStart});
    legend(byId("legend"), series);
    byId("day-result").textContent =
      `${day.date} · Archived peak hour: ${rows[peakStart][0]} · Peak reduction · ${controllers.map((trace, i) =>
        `${trace.name} ${signed(day.reductions[i])} kW`).join(" · ")}.`;
  }

  function refresh() {
    refreshDays();
    drawWeek();
    drawTables();
    drawReplay();
  }

  controls.stations.addEventListener("input", drawWeek);
  for (const input of [controls.range, controls.scale, controls.share, ...toggles.values()]) {
    input.addEventListener("change", drawWeek);
  }
  if (!controls.tableReserve) {
    controls.reserve.addEventListener("change", drawWeek);
    new ResizeObserver(drawWeek).observe(byId("week-demand"));
    drawWeek();
    return;
  }

  for (const select of [controls.reserve, controls.tableReserve]) {
    select.addEventListener("change", () => {
      controls.reserve.value = controls.tableReserve.value = select.value;
      refresh();
    });
  }
  controls.metric.addEventListener("change", drawTables);
  controls.day.addEventListener("change", drawReplay);
  controls.signal.addEventListener("change", drawReplay);
  for (const link of document.querySelectorAll("[data-replay-date]")) {
    link.addEventListener("click", () => {
      controls.reserve.value = controls.tableReserve.value = "70";
      controls.signal.value = "fleet";
      refresh();
      controls.day.value = String(selectedWeek().days.findIndex(day => day.date === link.dataset.replayDate));
      drawReplay();
    });
  }
  for (const [reserve, data] of Object.entries(window.peakSweep)) {
    addRow(byId("reserve-earnings"), [`${reserve}%`, ...data.summary.map(([, , cost]) => money.format(-cost))]);
  }
  new ResizeObserver(() => { drawWeek(); drawReplay(); }).observe(byId("week-demand"));
  refresh();
  const requestedDay = new URLSearchParams(window.location.search).get("day");
  const dayIndex = selectedWeek().days.findIndex(day => day.date === requestedDay);
  if (dayIndex >= 0) {
    controls.day.value = String(dayIndex);
    controls.signal.value = "fleet";
    drawReplay();
  }
})();
