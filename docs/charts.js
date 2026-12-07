const colors = {
  ink: "#18273e",
  text: "#4e5f74",
  grid: "#e0e7f0",
  reference: "#65758d",
  high: "rgba(189, 91, 37, .58)",
  low: "rgba(61, 104, 186, .55)",
  equal: "rgba(101, 117, 141, .65)",
};
const tickFormat = new Intl.NumberFormat("en", { maximumFractionDigits: 2 });

function domain(values, target = 4) {
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const rough = (max - min || 1) / target;
  const magnitude = 10 ** Math.floor(Math.log10(rough));
  const unit = [1, 2, 2.5, 5, 10].find(value => value * magnitude >= rough) * magnitude;
  return { min: Math.floor(min / unit) * unit, max: Math.ceil(max / unit) * unit || unit, unit };
}

export function makeChart(canvas, kind, onSelect) {
  const context = canvas.getContext("2d");
  let points = [];
  let selectedId;
  let positions = [];

  function draw() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || !context) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.font = "12px Segoe UI, system-ui, sans-serif";
    context.fillStyle = colors.text;
    positions = [];

    if (!points.length) {
      context.textAlign = "center";
      context.fillText("No listings", width / 2, height / 2);
      return;
    }

    const compare = kind === "price";
    const actual = points.map(point => point.actual);
    const predicted = points.map(point => point.predicted);
    const xDomain = domain(compare ? [...actual, ...predicted] : actual);
    const yDomain = compare ? xDomain : domain(points.map(point => point.error));
    const plotWidth = compare ? Math.min(width - 76, height - 58) : width - 76;
    const plotHeight = compare ? plotWidth : height - 58;
    const left = 62 + (width - 76 - plotWidth) / 2;
    const bottom = height - 44;
    const top = bottom - plotHeight;
    const x = value => left + plotWidth * (value - xDomain.min) / (xDomain.max - xDomain.min);
    const y = value => bottom - plotHeight * (value - yDomain.min) / (yDomain.max - yDomain.min);

    function line(x1, y1, x2, y2) {
      context.beginPath();
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
      context.stroke();
    }

    context.strokeStyle = colors.grid;
    context.textAlign = "center";
    context.textBaseline = "top";
    for (let tick = xDomain.min; tick <= xDomain.max + xDomain.unit / 100; tick += xDomain.unit) {
      line(x(tick), top, x(tick), bottom);
      context.fillText(tickFormat.format(tick), x(tick), bottom + 7);
    }
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let tick = yDomain.min; tick <= yDomain.max + yDomain.unit / 100; tick += yDomain.unit) {
      line(left, y(tick), left + plotWidth, y(tick));
      context.fillText(tickFormat.format(tick), left - 7, y(tick));
    }

    context.strokeStyle = colors.reference;
    context.setLineDash([5, 4]);
    if (compare) line(left, bottom, left + plotWidth, top);
    else line(left, y(0), left + plotWidth, y(0));
    context.setLineDash([]);

    context.textAlign = "center";
    context.fillText("Actual price (EUR)", left + plotWidth / 2, height - 10);
    context.save();
    context.translate(Math.max(9, left - 52), top + plotHeight / 2);
    context.rotate(-Math.PI / 2);
    context.fillText(compare ? "Predicted price (EUR)" : "Prediction error (EUR)", 0, 0);
    context.restore();

    positions = points.map(point => ({
      id: point.id,
      x: x(point.actual),
      y: y(compare ? point.predicted : point.error),
      error: point.error,
    }));
    for (const point of positions) {
      context.fillStyle = compare || point.error < 0 ? colors.low : point.error > 0 ? colors.high : colors.equal;
      context.beginPath();
      context.arc(point.x, point.y, 2.9, 0, 2 * Math.PI);
      context.fill();
    }
    const selected = positions.find(point => point.id === selectedId);
    if (selected) {
      context.beginPath();
      context.arc(selected.x, selected.y, 5.5, 0, 2 * Math.PI);
      context.fillStyle = colors.ink;
      context.fill();
      context.lineWidth = 1.5;
      context.strokeStyle = "#fff";
      context.stroke();
    }
  }

  function nearestPoint(event) {
    const bounds = canvas.getBoundingClientRect();
    let closest;
    let radius = 10;
    for (const point of positions) {
      const distance = Math.hypot(point.x - event.clientX + bounds.left, point.y - event.clientY + bounds.top);
      if (distance <= radius) {
        closest = point;
        radius = distance;
      }
    }
    return closest;
  }

  canvas.addEventListener("pointermove", event => {
    canvas.style.cursor = nearestPoint(event) ? "pointer" : "default";
  });
  canvas.addEventListener("click", event => {
    const point = nearestPoint(event);
    if (point) onSelect(point.id);
  });
  new ResizeObserver(draw).observe(canvas);

  return {
    update(nextPoints, nextSelectedId) {
      points = nextPoints;
      selectedId = nextSelectedId;
      draw();
    },
  };
}
