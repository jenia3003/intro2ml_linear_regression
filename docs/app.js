import { makeChart } from "./charts.js";
import { makeComparison } from "./comparison.js";
import { makeWhatIf } from "./what-if.js";

const get = id => document.getElementById(id);
const model = get("model");
const city = get("city");
const day = get("day");
const listingOptions = get("listing-options");
const status = get("status");
const dashboard = get("dashboard");

const currency = new Intl.NumberFormat("en", { style: "currency", currency: "EUR" });
const decimal = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });

const labels = {
  M1: "M1 · Basic regression",
  M2: "M2 · Normalized accessibility",
  M3: "M3 · EUR prices, normalized accessibility",
  M4: "M4 · EUR prices, raw accessibility",
  M5: "M5 · Log-transformed prices",
  M6: "M6 · Ridge with splines",
  M7: "M7 · Huber",
  M8: "M8 · Regression with coordinates",
  M9: "M9 · City-specific location model",
};
const dayTypes = { weekdays: "Weekdays", weekends: "Weekends" };
const cityName = name => name[0].toUpperCase() + name.slice(1);

const charts = [
  makeChart(get("price-chart"), "price", selectSample),
  makeChart(get("error-chart"), "error", selectSample),
];

let rows = [];
let pendingRows = [];
let visibleRows = [];
let points = [];
let selectedRow;
let updateComparison;
let updateWhatIf;

function resultItem(key) {
  return {
    key,
    label: labels[key] ?? key,
    shortLabel: key.startsWith("M") ? key : labels[key] ?? key,
  };
}

function modelGroup(label, names) {
  const group = document.createElement("optgroup");
  group.label = label;
  group.append(...names.map(name => new Option(labels[name] ?? name, name)));
  return group;
}

function selectSample(id) {
  if (pendingRows === visibleRows && listingOptions.value === String(selectedRow?.id)) {
    listingOptions.value = String(id);
  }
  selectedRow = visibleRows.find(row => row.id === id);
  renderSample();
}

function updateListingOptions() {
  const previous = listingOptions.value;
  pendingRows = rows.filter(row => (!city.value || row.city === city.value)
    && (!day.value || row.day_type === day.value));
  const options = pendingRows.map(row => new Option(
    "#" + row.id + " · " + cityName(row.city) + " · " + dayTypes[row.day_type], String(row.id),
  ));
  listingOptions.replaceChildren(...(options.length ? options : [new Option("No listings", "")]));
  listingOptions.value = options.some(option => option.value === previous) ? previous : (options[0]?.value ?? "");
  listingOptions.disabled = !options.length;
}

function applyFilters() {
  visibleRows = pendingRows;
  selectedRow = visibleRows.find(row => String(row.id) === listingOptions.value);
  renderModel();
}

function renderModel() {
  points = visibleRows.map(row => {
    const predicted = row.predictions[model.value];
    return { id: row.id, actual: row.actual, predicted, error: predicted - row.actual };
  });
  renderMetrics();
  renderSample();
}

function renderSample() {
  const row = selectedRow;
  if (row) {
    get("sample-id").textContent = "#" + row.id + " · " + cityName(row.city);
    get("sample-details").textContent = [
      dayTypes[row.day_type], row.room_type,
      `${row.person_capacity} ${row.person_capacity === 1 ? "guest" : "guests"}`,
      `${row.bedrooms} ${row.bedrooms === 1 ? "bedroom" : "bedrooms"}`,
    ].join(" · ");
  } else {
    get("sample-id").textContent = "—";
    get("sample-details").textContent = "";
  }
  updateComparison(row);
  updateWhatIf(row);
  for (const chart of charts) chart.update(points, row?.id);
}

function pearson(points) {
  const first = points[0];
  if (points.length < 2
    || points.every(point => point.actual === first.actual)
    || points.every(point => point.predicted === first.predicted)) return null;

  const meanActual = points.reduce((sum, point) => sum + point.actual, 0) / points.length;
  const meanPredicted = points.reduce((sum, point) => sum + point.predicted, 0) / points.length;
  let covariance = 0;
  let actualVariation = 0;
  let predictedVariation = 0;
  for (const point of points) {
    const x = point.actual - meanActual;
    const y = point.predicted - meanPredicted;
    covariance += x * y;
    actualVariation += x * x;
    predictedVariation += y * y;
  }
  return Math.max(-1, Math.min(1, covariance / Math.sqrt(actualVariation * predictedVariation)));
}

function renderMetrics() {
  const correlation = pearson(points);
  const mae = points.reduce((sum, point) => sum + Math.abs(point.error), 0) / points.length;
  get("count").textContent = points.length;
  get("mae").textContent = points.length ? currency.format(mae) : "—";
  get("correlation").textContent = correlation === null ? "—" : decimal.format(correlation);
  get("correlation-details").textContent = correlation === null
    ? "Requires at least two listings and variation in both actual and predicted prices."
    : "Linear correlation";

  status.textContent = points.length ? "" : "No listings match the current filters.";
  status.hidden = Boolean(points.length);
}

model.addEventListener("change", renderModel);
city.addEventListener("change", updateListingOptions);
day.addEventListener("change", updateListingOptions);
get("filters").addEventListener("submit", event => {
  event.preventDefault();
  applyFilters();
});

async function loadDemo() {
  try {
    const response = await fetch("./assets/demo_predictions.json");
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    rows = data.rows;
    const groups = [
      ["Primary models", data.models],
      ["M5 variants", data.variants],
      ["Baselines", data.baselines],
    ];
    updateComparison = makeComparison([
      { name: "Reference", items: [{ key: "actual", label: "Actual price", shortLabel: "Actual price" }] },
      ...groups.map(([name, keys]) => ({ name, items: keys.map(resultItem) })),
    ], currency);
    updateWhatIf = makeWhatIf(groups.flatMap(([, keys]) => keys.map(resultItem)), currency);
    model.append(...groups.map(([name, keys]) => modelGroup(name, keys)));
    model.value = data.default_model;
    const cities = [...new Set(rows.map(row => row.city))].sort();
    city.append(...cities.map(name => new Option(cityName(name), name)));
    get("controls").disabled = false;
    dashboard.hidden = false;
    updateListingOptions();
    applyFilters();
  } catch (error) {
    console.error(error);
    get("controls").disabled = true;
    dashboard.hidden = true;
    status.hidden = false;
    status.classList.add("is-error");
    status.textContent = "Could not load the demo data. Reload the page to try again.";
  }
}

loadDemo();
