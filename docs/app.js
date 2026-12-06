import { makeChart } from "./charts.js";
import { makeComparison } from "./comparison.js";

const get = id => document.getElementById(id);
const model = get("model");
const city = get("city");
const day = get("day");
const listing = get("listing");
const status = get("status");
const dashboard = get("dashboard");

const currency = new Intl.NumberFormat("vi-VN", { style: "currency", currency: "EUR" });
const decimal = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 3 });

const labels = {
  M1: "M1 · Hồi quy cơ bản",
  M2: "M2 · Tiếp cận chuẩn hóa",
  M3: "M3 · Giá EUR, tiếp cận chuẩn hóa",
  M4: "M4 · Giá EUR, tiếp cận gốc",
  M5: "M5 · Giá log",
  M6: "M6 · Ridge với spline",
  M7: "M7 · Huber",
  "Training mean": "Trung bình tập huấn luyện",
  "Training median": "Trung vị tập huấn luyện",
  "City/day median": "Trung vị theo thành phố và loại ngày",
};
const roomTypes = {
  "Entire home/apt": "Toàn bộ căn",
  "Private room": "Phòng riêng",
  "Shared room": "Phòng chung",
};
const dayTypes = { weekdays: "Ngày thường", weekends: "Cuối tuần" };
const cityName = name => name[0].toUpperCase() + name.slice(1);

const charts = [
  makeChart(get("price-chart"), "price", selectSample),
  makeChart(get("error-chart"), "error", selectSample),
];

let rows = [];
let visibleRows = [];
let points = [];
let updateComparison;

function resultItem(key) {
  return {
    key,
    label: labels[key],
    shortLabel: key.startsWith("M") ? key : labels[key],
  };
}

function modelGroup(label, names) {
  const group = document.createElement("optgroup");
  group.label = label;
  group.append(...names.map(name => new Option(labels[name], name)));
  return group;
}

function selectSample(id) {
  listing.value = id;
  renderSample();
}

function filterRows() {
  const previous = listing.value;
  visibleRows = rows.filter(row => (!city.value || row.city === city.value)
    && (!day.value || row.day_type === day.value));
  const options = visibleRows.map(row => new Option(
    "#" + row.id + " · " + cityName(row.city) + " · " + dayTypes[row.day_type], row.id,
  ));
  listing.replaceChildren(...(options.length ? options : [new Option("Không có mẫu", "")]));
  if (visibleRows.some(row => String(row.id) === previous)) listing.value = previous;
  listing.disabled = !options.length;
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
  const row = visibleRows.find(entry => String(entry.id) === listing.value);
  if (row) {
    get("sample-id").textContent = "#" + row.id + " · " + cityName(row.city);
    get("sample-details").textContent = [
      dayTypes[row.day_type], roomTypes[row.room_type] ?? row.room_type,
      row.person_capacity + " khách", row.bedrooms + " phòng ngủ",
    ].join(" · ");
  } else {
    get("sample-id").textContent = "—";
    get("sample-details").textContent = "Không có mẫu phù hợp.";
  }
  updateComparison(row);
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
    ? "Cần ít nhất hai mẫu và cả hai dãy giá phải biến thiên"
    : "Tương quan tuyến tính";

  status.textContent = points.length ? "" : "Không có mẫu phù hợp với bộ lọc.";
  status.hidden = Boolean(points.length);
}

model.addEventListener("change", renderModel);
city.addEventListener("change", filterRows);
day.addEventListener("change", filterRows);
listing.addEventListener("change", renderSample);

async function loadDemo() {
  try {
    const response = await fetch("./assets/demo_predictions.json");
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    rows = data.rows;
    updateComparison = makeComparison([
      { name: "Tham chiếu", items: [{ key: "actual", label: "Giá thực tế", shortLabel: "Giá thực tế" }] },
      { name: "Mô hình chính", items: data.models.map(resultItem) },
      { name: "Baseline", items: data.baselines.map(resultItem) },
    ], currency);
    model.append(modelGroup("Mô hình chính", data.models), modelGroup("Baseline", data.baselines));
    model.value = "M7";
    const cities = [...new Set(rows.map(row => row.city))].sort();
    city.append(...cities.map(name => new Option(cityName(name), name)));
    get("controls").disabled = false;
    dashboard.hidden = false;
    filterRows();
  } catch (error) {
    console.error(error);
    get("controls").disabled = true;
    dashboard.hidden = true;
    status.hidden = false;
    status.classList.add("is-error");
    status.textContent = "Không tải được dữ liệu demo. Hãy tải lại trang.";
  }
}

loadDemo();
