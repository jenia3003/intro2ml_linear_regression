import { predictPrices } from "./predict.js";

const fields = [
  ["city", "City", "category"],
  ["day_type", "Day type", "category"],
  ["room_type", "Room type", "category"],
  ["lng", "Longitude (M8, M9)", "coordinate"],
  ["lat", "Latitude (M8, M9)", "coordinate"],
  ["person_capacity", "Guest capacity", "count"],
  ["bedrooms", "Bedrooms", "count"],
  ["dist", "Distance to center (km)", "distance"],
  ["metro_dist", "Distance to metro (km)", "distance"],
  ["cleanliness_rating", "Cleanliness rating", "score"],
  ["guest_satisfaction_overall", "Guest satisfaction", "score"],
  ["attr_index", "Attraction access (raw)", "raw"],
  ["attr_index_norm", "Attraction access (0–100)", "score"],
  ["rest_index", "Restaurant access (raw)", "raw"],
  ["rest_index_norm", "Restaurant access (0–100)", "score"],
  ["host_is_superhost", "Superhost", "flag"],
  ["multi", "Multiple listings", "flag"],
  ["biz", "Business listing", "flag"],
];
const scaleFields = ["attr_index", "rest_index"];
const coordinateFields = ["lng", "lat"];
const categoryLabels = { weekdays: "Weekdays", weekends: "Weekends" };

function createControl(field, label, type, asset) {
  const control = document.createElement(type === "category" ? "select" : "input");
  const wrapper = document.createElement("label");
  control.name = field;
  if (type === "category") {
    const options = asset.categories[field];
    control.append(...options.map(value => new Option(
      categoryLabels[value] ?? (field === "city" ? value[0].toUpperCase() + value.slice(1) : value), value,
    )));
  } else if (type === "flag") {
    control.type = "checkbox";
    wrapper.className = "scenario-flag";
  } else {
    control.type = "number";
    control.required = true;
    control.step = type === "count" ? "1" : "any";
    if (type !== "coordinate") {
      const [min, max] = asset.limits[field] ?? [0, 100];
      control.min = min;
      if (type !== "raw") control.max = max;
    }
  }
  if (type === "flag") wrapper.append(control, document.createTextNode(label));
  else wrapper.append(document.createTextNode(label), control);
  return { wrapper, control };
}

export function makeWhatIf(results, currency) {
  const get = id => document.getElementById(id);
  const panel = get("scenario");
  const form = get("scenario-form");
  const inputs = get("scenario-inputs");
  const output = get("scenario-results");
  const table = get("scenario-table");
  const status = get("scenario-status");
  const deltaCurrency = new Intl.NumberFormat(currency.resolvedOptions().locale, {
    style: "currency", currency: "EUR", signDisplay: "exceptZero",
  });
  const controls = {};
  let asset;
  let listing;

  function clearResult() {
    output.hidden = true;
    table.replaceChildren();
    status.textContent = "";
  }

  function syncAccessibility(changed = "") {
    const { scales } = asset.groups[controls.city.value][controls.day_type.value];
    for (const field of scaleFields) {
      const raw = controls[field];
      const normalized = controls[field + "_norm"];
      const scale = scales[field];
      raw.max = scale * 100;
      if (changed === field && raw.validity.valid) {
        normalized.valueAsNumber = Math.min(100, raw.valueAsNumber / scale);
      } else if ((changed === field + "_norm" || changed === "city" || changed === "day_type")
        && normalized.validity.valid) {
        raw.valueAsNumber = normalized.valueAsNumber * scale;
      }
    }
  }

  function syncCoordinates(reset) {
    const coordinates = asset.coordinates[controls.city.value];
    for (const field of coordinateFields) {
      const [min, max, median] = coordinates[field];
      controls[field].min = min;
      controls[field].max = max;
      if (reset) controls[field].valueAsNumber = median;
    }
  }

  function fillForm() {
    const compatible = asset.groups[listing.city]?.[listing.day_type] && fields.every(([field, , type]) => {
      const value = listing[field];
      if (type === "category") return asset.categories[field].includes(value);
      if (type === "flag") return typeof value === "boolean";
      return Number.isFinite(value);
    });
    form.hidden = !compatible;
    clearResult();
    if (!compatible) {
      status.textContent = "This listing is missing inputs. Reload the demo data to try again.";
      return;
    }
    for (const [field, , type] of fields) {
      if (type === "flag") controls[field].checked = listing[field];
      else controls[field].value = listing[field];
    }
    syncAccessibility();
    syncCoordinates(false);
    // A value at the raw upper bound can differ by a few floating-point ulps.
    for (const field of scaleFields) {
      const raw = controls[field];
      if (raw.valueAsNumber > Number(raw.max)) raw.value = raw.max;
    }
  }

  form.addEventListener("input", event => {
    syncAccessibility(event.target.name);
    if (event.target.name === "city") syncCoordinates(true);
    clearResult();
  });
  get("scenario-reset").addEventListener("click", fillForm);
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    const features = Object.fromEntries(fields.map(([field, , type]) => {
      const control = controls[field];
      const value = type === "category" ? control.value : type === "flag" ? control.checked : control.valueAsNumber;
      return [field, value];
    }));
    const predictions = predictPrices(features, asset);
    if (results.some(({ key }) => !Number.isFinite(predictions[key]))) {
      clearResult();
      status.textContent = "Could not calculate prices for these inputs.";
      return;
    }
    table.replaceChildren(...results.map(({ key, label }) => {
      const row = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = label;
      row.append(name);
      const delta = predictions[key] - listing.predictions[key];
      for (const text of [
        currency.format(listing.predictions[key]),
        currency.format(predictions[key]),
        deltaCurrency.format(Math.abs(delta) < 0.005 ? 0 : delta),
      ]) {
        const cell = document.createElement("td");
        cell.textContent = text;
        row.append(cell);
      }
      return row;
    }));
    output.hidden = false;
    status.textContent = `Updated ${results.length} predictions.`;
  });

  async function load() {
    try {
      const response = await fetch("./assets/models.json");
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (data.version !== 2 || !data.models || !data.m9_cities || !data.calibration || !data.categories
        || !data.coordinates || !data.limits || !data.groups || !data.constants) {
        throw new Error("Invalid model asset");
      }
      for (const [field, label, type] of fields) {
        const { wrapper, control } = createControl(field, label, type, data);
        inputs.append(wrapper);
        controls[field] = control;
      }
      asset = data;
      if (listing) fillForm();
    } catch (error) {
      console.error(error);
      form.hidden = true;
      status.textContent = "What-if predictions are unavailable. Reload the page to try again.";
    }
  }

  load();
  return row => {
    if (row === listing) return;
    listing = row;
    panel.hidden = !row;
    if (row && asset) fillForm();
  };
}
