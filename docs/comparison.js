const actualKey = "actual";
const signedCurrency = new Intl.NumberFormat("en", {
  style: "currency", currency: "EUR", signDisplay: "exceptZero",
});
const percent = new Intl.NumberFormat("en", {
  style: "percent", maximumFractionDigits: 1, signDisplay: "exceptZero",
});
const decimal = new Intl.NumberFormat("en");

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function renderChart(chart, results, visible, showActual, actual) {
  const values = results.map(result => result.price);
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const roughStep = (max - min) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = [1, 2, 2.5, 5, 10].map(unit => unit * magnitude)
    .find(candidate => candidate >= roughStep);
  const start = Math.floor(min / step);
  const end = Math.ceil(max / step);
  const position = price => 100 * (price / step - start) / (end - start);
  const zero = position(0);

  const bars = visible.map(result => {
    const row = element("div", "bar-row");
    const track = element("div", "bar-track");
    const end = position(result.price);
    const bar = element("span", "price-bar " + result.direction);
    bar.style.insetInlineStart = Math.min(zero, end) + "%";
    bar.style.width = Math.abs(end - zero) + "%";
    track.append(bar);
    if (showActual) {
      const marker = element("span", "actual-marker");
      marker.style.insetInlineStart = position(actual) + "%";
      track.append(marker);
    }
    row.append(element("span", "bar-label", result.shortLabel), track);
    return row;
  });

  const axis = element("div", "bar-row");
  const ticks = element("div", "bar-ticks");
  for (let index = start; index <= end; index++) {
    const tick = element("span", "bar-tick", decimal.format(index * step));
    tick.style.insetInlineStart = position(index * step) + "%";
    ticks.append(tick);
  }
  axis.append(element("span", "bar-unit", "EUR"), ticks);
  chart.replaceChildren(...bars, axis);
}

export function makeComparison(groups, currency) {
  const get = id => document.getElementById(id);
  const chart = get("comparison-chart");
  const table = get("comparison-table");
  const choices = [];
  let sample;

  for (const { name, items } of groups) {
    const group = element("div", "choice-group");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", name);
    group.append(element("p", "choice-heading", name));
    for (const item of items) {
      const label = element("label", "result-option");
      const input = element("input");
      input.type = "checkbox";
      input.value = item.key;
      input.checked = true;
      input.addEventListener("change", render);
      label.append(input, document.createTextNode(item.shortLabel));
      group.append(label);
      choices.push({ ...item, input });
    }
    get("result-choices").append(group);
  }

  function render() {
    get("sample-results").hidden = !sample;
    if (!sample) return;

    const results = choices.map(choice => {
      const isActual = choice.key === actualKey;
      const price = isActual ? sample.actual : sample.predictions[choice.key];
      const error = price - sample.actual;
      const direction = isActual ? "actual" : error > 0 ? "high" : error < 0 ? "low" : "equal";
      return { ...choice, price, error, direction };
    });
    const visible = results.filter(result => result.input.checked);
    const showActual = results.find(result => result.key === actualKey).input.checked;
    get("selection-count").textContent = visible.length + "/" + results.length + " results";
    get("comparison-results").hidden = !visible.length;
    get("results-empty").hidden = Boolean(visible.length);
    get("reference-description").textContent = showActual
      ? "The vertical line marks the actual price."
      : "Bar colors show whether predictions are above or below the actual price.";
    get("actual-legend").hidden = !showActual;

    const rows = visible.map(({ label, price, error, direction }) => {
      const row = element("tr");
      const name = element("th", "", label);
      name.scope = "row";
      row.append(
        name,
        element("td", "", currency.format(price)),
        element("td", direction, signedCurrency.format(error)),
        element("td", direction, percent.format(error / sample.actual)),
      );
      return row;
    });
    table.replaceChildren(...rows);
    if (visible.length) renderChart(chart, results, visible, showActual, sample.actual);
    else chart.replaceChildren();
  }

  for (const [id, checked] of [["select-all", true], ["clear-all", false]]) {
    get(id).addEventListener("click", () => {
      for (const { input } of choices) input.checked = checked;
      render();
    });
  }

  return row => {
    sample = row;
    render();
  };
}
