(() => {
  const controls = {
    reserve: document.querySelector("#chart-soc"), tableReserve: document.querySelector("#table-soc"),
    week: document.querySelector("#week-select"), stations: document.querySelector("#station-count"),
    range: document.querySelector("#week-range"), scale: document.querySelector("#grid-scale"),
    share: document.querySelector("#grid-share"), metric: document.querySelector("#home-results-view"),
    day: document.querySelector("#day"), signal: document.querySelector("#signal")
  };
  const byId = id => document.getElementById(id);
  if (!window.socSweep) {
    byId("week-result").textContent = "The replay data did not load. Reload the page to try again.";
    return;
  }
  const baselineStyle = {id: "base", name: "Base Hydro-Québec demand", color: "#617684"};
  const controllers = [
    {id: "mpc", name: "Online MPC", color: "#00746e", dash: [6, 3]},
    {id: "neural", name: "Neural policy", color: "#6045ad", dash: [2, 3]},
    {id: "forest", name: "Random forest", color: "#9b5510", dash: [8, 3, 2, 3]}
  ];
  const cap = {id: "cap", name: "Transformer import cap", color: "#617684", dash: [5, 4]};
  const toggles = new Map([...document.querySelectorAll(".trace-controls input")].map(input => [input.value, input]));
  const money = new Intl.NumberFormat("en-CA", {style: "currency", currency: "CAD", currencyDisplay: "code"});
  const signed = value => `${value > 0.005 ? "+" : ""}${(Math.abs(value) < 0.005 ? 0 : value).toFixed(2)}`;
  const peak = values => Math.max(...values);
  const dataset = () => window.socSweep[controls.reserve.value];
  const selectedWeek = () => dataset().weeks[Number(controls.week.value)];
  const dateRange = week => `${week.days[0].date} to ${week.days.at(-1).date}`;
  controls.stations.max = 20;
  controls.stations.value = 20;
  byId("station-range").textContent = "0–20. Neural and forest traces always use all 20.";

  for (const [index, week] of dataset().weeks.entries()) {
    controls.week.add(new Option(dateRange(week), String(index)));
  }

  function plot(canvas, series, unit, labels, originalScale = null) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const bounds = series.flatMap(trace => trace.values);
    ctx.fillStyle = "#48616a";
    ctx.font = "12px system-ui";
    if (!bounds.length) {
      ctx.fillText("Choose a series to display.", 12, 24);
      return;
    }
    const low = Math.min(...bounds), high = Math.max(...bounds);
    const margin = Math.max(0.01, (high - low) * .08);
    const right = w - (originalScale === null ? 16 : 62);
    const x = i => 60 + i * (right - 60) / Math.max(1, labels.length - 1);
    const y = value => 26 + (high + margin - value) * (h - 58) / (high - low + 2 * margin);
    ctx.fillText(unit, 12, 16);
    if (originalScale !== null) {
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
      label.style.color = trace.color;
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
    const effects = controllers.map((trace, index) => ({
      ...trace, values: rows.map(row => multiplier * (index === 0
        ? row[2].slice(0, count).reduce((sum, value) => sum + value, 0) : row[2 + index]))
    })).filter(trace => toggles.get(trace.id).checked);
    const showBase = toggles.get("base").checked;
    const adjusted = effects.map(trace => ({...trace, values: archived.map((value, i) => value + trace.values[i])}));
    const original = showBase ? [{...baselineStyle, values: archived}] : [];
    const zero = showBase ? [{...baselineStyle, values: rows.map(() => 0)}] : [];
    plot(byId("week-demand"), [...original, ...adjusted], `Demand (${unit})`, labels,
      province ? null : 1 / (1000 * share));
    plot(byId("week-delta"), [...zero, ...effects], `Fleet effect (${unit}) · negative means relief`, labels);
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
    byId("summary-scope").textContent = `${controls.reserve.value}% minimum SoC · 21 matched days. All controllers met the reserve with zero departure shortfall and measured transformer violations.`;
    for (const [index, values] of dataset().summary.entries()) {
      addRow(totals, [controllers[index].name, ...values.slice(0, 3).map(value => `${value}/21`),
        money.format(values[3])]);
    }
    const [mpc, neural, forest] = dataset().summary;
    byId("headline").textContent =
      `At a ${controls.reserve.value}% reserve, MPC met the 1 kW daily target on ${mpc[1]} of 21 held-out days, the random forest on ${forest[1]}, and the neural policy on ${neural[1]}.`;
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
    plot(byId("chart"), series, controls.signal.selectedOptions[0].textContent, rows.map(row => row[0]));
    legend(byId("legend"), series);
    byId("day-result").textContent =
      `${day.date} · Peak reduction · ${controllers.map((trace, i) =>
        `${trace.name} ${signed(day.reductions[i])} kW`).join(" · ")}.`;
  }

  function refresh() {
    refreshDays();
    drawWeek();
    drawTables();
    drawReplay();
  }

  controls.reserve.addEventListener("change", () => {
    controls.tableReserve.value = controls.reserve.value;
    refresh();
  });
  controls.tableReserve.addEventListener("change", () => {
    controls.reserve.value = controls.tableReserve.value;
    refresh();
  });
  controls.week.addEventListener("change", refresh);
  controls.metric.addEventListener("change", drawTables);
  controls.stations.addEventListener("input", drawWeek);
  for (const input of [controls.range, controls.scale, controls.share, ...toggles.values()]) {
    input.addEventListener("change", drawWeek);
  }
  controls.day.addEventListener("change", drawReplay);
  controls.signal.addEventListener("change", drawReplay);
  new ResizeObserver(() => { drawWeek(); drawReplay(); }).observe(byId("week-demand"));
  refresh();
})();
