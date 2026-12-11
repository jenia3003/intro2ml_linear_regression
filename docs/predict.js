function splineValue(value, { knots, coefficients }) {
  const x = Math.min(Math.max(value, knots[0]), knots.at(-1));
  const next = knots.findIndex(knot => x < knot);
  const interval = next < 0 ? coefficients.length - 1 : next - 1;
  const offset = x - knots[interval];
  return coefficients[interval].reduce((total, coefficient) => total * offset + coefficient, 0);
}

function predictRegression(input, model) {
  const design = { ...input };
  for (const [name, field] of Object.entries(model.log_features)) {
    design[name] = Math.log1p(input[field]);
  }
  for (const [name, conditions, field] of model.interactions) {
    const matches = Object.entries(conditions).every(([key, value]) => input[key] === value);
    design[name] = matches ? (field === null ? 1 : design[field]) : 0;
  }

  let price = model.intercept;
  for (const [field, levels] of Object.entries(model.categories)) {
    price += levels[input[field]] ?? 0;
  }
  for (const [field, coefficient] of Object.entries(model.linear)) {
    price += coefficient * design[field];
  }
  for (const [field, spline] of Object.entries(model.splines)) {
    price += splineValue(design[field], spline);
  }
  if (model.gaussians) {
    const { origin, scale, centers, widths, weights } = model.gaussians;
    const x = (input.lng - origin[0]) * scale[0];
    const y = (input.lat - origin[1]) * scale[1];
    for (const [i, [cx, cy]] of centers.entries()) {
      const distance = Math.hypot(x - cx, y - cy) / widths[i];
      price += weights[i] * Math.exp(-0.5 * distance ** 2);
    }
  }
  return model.log_target ? Math.expm1(price) : price;
}

function interpolate(x, centers, shifts) {
  if (x <= centers[0]) return shifts[0];
  const upper = centers.findIndex(center => x <= center);
  if (upper < 0) return shifts.at(-1);
  const fraction = (x - centers[upper - 1]) / (centers[upper] - centers[upper - 1]);
  return shifts[upper - 1] + fraction * (shifts[upper] - shifts[upper - 1]);
}

export function predictPrices(input, asset) {
  const group = asset.groups[input.city][input.day_type];
  const localInput = { ...input };
  for (const [field, maximum] of Object.entries(group.training_maxima)) {
    localInput[field + "_norm"] = 100 * input[field] / maximum;
  }
  const predictions = {
    ...asset.constants,
    "City/day median": group.median,
  };
  for (const [name, model] of Object.entries(asset.models)) {
    predictions[name] = predictRegression(name === "M8" ? localInput : input, model);
  }
  predictions.M9 = asset.m9_price_factor * predictRegression(localInput, asset.m9_cities[input.city]);

  const expanded = predictions["M5 expanded"];
  const { centers, shifts, cutoffs, multipliers, fallback } = asset.calibration;
  const logPrice = Math.log1p(expanded);
  predictions["M5 previous calibration"] = Math.expm1(logPrice + interpolate(logPrice, centers, shifts));
  const band = cutoffs.filter(cutoff => cutoff <= expanded).length;
  const multiplier = multipliers[input.city]?.[input.day_type]?.[input.room_type]?.[band] ?? fallback;
  predictions["M5 MAE calibration"] = expanded * multiplier;
  return predictions;
}
