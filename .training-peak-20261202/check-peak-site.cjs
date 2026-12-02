const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {pathToFileURL} = require('node:url');
const {chromium} = require('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1130-1169-0_26.1130.1169.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/playwright');
const ctx = {window: {}};
vm.runInNewContext(fs.readFileSync('website/assets/peak-sweep.js', 'utf8'), ctx);
const data = ctx.window.peakSweep;
const reserves = ['50', '60', '70', '80'];
assert.deepEqual(Object.keys(data), reserves);
for (const reserve of reserves) {
  const {summary, weeks: [week]} = data[reserve];
  assert.equal(week.seed, 123);
  assert.equal(week.days.length, 7);
  assert.equal(week.days[0].date, '2019-02-09');
  assert.equal(week.days[6].date, '2019-02-15');
  for (const day of week.days) {
    assert.equal(day.samples.length, 96);
    assert.equal(day.reductions.length, 3);
    assert.ok(day.reductions.every(Number.isFinite));
    const actual = Math.max(...day.samples.map(row => row[1]));
    for (let c = 0; c < 3; c++) {
      const adjusted = Math.max(...day.samples.map(row => row[1] +
        (c === 0 ? row[2].reduce((sum, value) => sum + value, 0) : row[c + 2]) / 1000));
      assert.ok(Math.abs(day.reductions[c] - 1000 * (actual - adjusted)) < 0.0002);
    }
  }
  assert.deepEqual(Array.from(summary, row => row[0]),
    [0,1,2].map(i => week.days.filter(day => day.reductions[i] > 1e-5).length));
}
(async () => {
  const browser = await chromium.launch({channel:'msedge'});
  try {
    for (const width of [390,1440]) {
      const page = await browser.newPage({viewport:{width,height:850}});
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      page.on('requestfailed', request => errors.push(request.url()));
      await page.goto(pathToFileURL(path.resolve('website/index.html')).href);
      assert.equal(await page.inputValue('#chart-soc'), '60');
      assert.equal(await page.locator('#dispatch-objective').count(), 0);
      assert.doesNotMatch(await page.locator('body').innerText(), /1\s*kW target|Days at ≥1/);
      for (const reserve of reserves) {
        await page.selectOption('#chart-soc', reserve);
        assert.equal(await page.inputValue('#table-soc'), reserve);
        assert.equal(await page.locator('#home-daily-peaks tr').count(), 7);
        const firstPeak = data[reserve].weeks[0].days[0].reductions[0];
        assert.equal(Number(await page.locator('#home-daily-peaks tr').first().locator('td').nth(1).innerText()),
          Number(firstPeak.toFixed(2)));
        assert.match(await page.locator('#summary-scope').innerText(), new RegExp(reserve + '%'));
        await page.selectOption('#day',{index:6});
        assert.match(await page.locator('#day-result').innerText(), /2019-02-15/);
      }
      await page.selectOption('#table-soc','50');
      assert.equal(await page.inputValue('#chart-soc'),'50');
      await page.selectOption('#week-range','day');
      assert.match(await page.locator('#week-period').innerText(), /^2019-02-09 ·/);
      await page.fill('#station-count','0');
      assert.match(await page.locator('#week-result').innerText(), /Online MPC 0.00/);
      await page.selectOption('#home-results-view','cad');
      assert.match(await page.locator('#home-daily-peaks').innerText(), /CAD/);
      await page.selectOption('#grid-share','0.001');
      assert.match(await page.locator('#site-equivalent').innerText(), /1,000/);
      await page.selectOption('#grid-share','0.0001');
      assert.match(await page.locator('#site-equivalent').innerText(), /10,000/);
      assert.deepEqual(errors, []);
      await page.close();
      console.log(width, 'passed');
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
