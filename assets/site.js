"use strict";

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const mobile = matchMedia("(max-width: 767px)");
const letters = "ABCD";
const svgNS = "http://www.w3.org/2000/svg";

function drawDecisionBoard() {
  const hero = document.querySelector(".hero");
  const canvas = document.querySelector("#board");
  const ctx = canvas.getContext("2d");
  const palette = ["#2CB3B3", "#C8942D", "#C5547C", "#8D75EB"];
  const tiles = [];
  const moving = new Set();
  const away = new Set();
  const near = new Set();
  let size, step, columns, rows, offsetX, offsetY, heroX, heroY;
  let pointerX = -1000, pointerY = -1000, pointerMoved = false;
  let frame = 0, visible = false, previousTime = 0, time = 0;

  function paint(tile) {
    const age = time - tile.start;
    const phase = Math.min(1, age / 260);
    const scale = Math.abs(1 - 2 * phase);
    const choice = phase < .5 ? tile.before : tile.after;
    // The new letter reaches peak brightness as the tile opens fully.
    const flash = age < 260 ? Math.max(0, (age - 130) / 130) : Math.max(0, 1 - (age - 260) / 600);
    const fill = .07 * tile.density + .09 * tile.heat;
    const ink = .28 * tile.density + .38 * tile.heat;
    ctx.clearRect(tile.x - 1, tile.y - 1, size + 2, size + 2);
    ctx.save();
    ctx.translate(tile.x + size / 2, tile.y + size / 2);
    ctx.scale(1, scale);
    ctx.fillStyle = palette[choice];
    ctx.globalAlpha = tile.fade * (fill + (.35 - fill) * flash);
    ctx.beginPath();
    ctx.roundRect(-size / 2, -size / 2, size, size, 7);
    ctx.fill();
    ctx.globalAlpha = tile.fade * (ink + (.95 - ink) * flash);
    ctx.fillText(letters[choice], 0, 0);
    ctx.restore();
  }

  function resize() {
    const bounds = hero.getBoundingClientRect();
    const copy = hero.querySelector(".hero-copy").getBoundingClientRect();
    const width = bounds.width, height = bounds.height;
    heroX = bounds.left + window.scrollX;
    heroY = bounds.top + window.scrollY;
    const ratio = window.devicePixelRatio;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    size = mobile.matches ? 20 : 26;
    step = size + 6;
    columns = Math.ceil(width / step) + 1;
    rows = Math.ceil(height / step) + 1;
    offsetX = (width - columns * step) / 2;
    offsetY = (height - rows * step) / 2;
    ctx.font = '500 ' + (mobile.matches ? 10 : 12) + 'px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const homes = tiles.map(tile => tile.home);
    tiles.length = 0;
    moving.clear();
    away.clear();
    near.clear();
    const centerX = copy.left - bounds.left + copy.width / 2;
    const centerY = copy.top - bounds.top + copy.height * .5;
    const bandTop = copy.top - bounds.top;
    const bandBottom = copy.bottom - bounds.top;
    for (let row = 0; row < rows; row++) {
      const y = offsetY + row * step;
      const tileY = y + size / 2;
      const bandEdge = Math.max(bandTop - tileY, tileY - bandBottom) / 48;
      for (let col = 0; col < columns; col++) {
        const x = offsetX + col * step;
        const maskEdge = mobile.matches ? bandEdge :
          (Math.hypot((x + size / 2 - centerX) / (width * .30), (tileY - centerY) / (height * .35)) - .9) / .55;
        const edge = Math.max(0, Math.min(1, maskEdge));
        const fade = .15 + .85 * edge * edge * (3 - 2 * edge);
        const density = .55 + .45 * Math.sin(.13 * col + .08 * row) * Math.cos(.09 * row - .045 * col);
        const home = homes[tiles.length] ?? Math.floor(Math.random() * 4);
        const tile = { x, y, home, before: home, after: home, fade, density, start: -1000, heat: 0, target: 0, returnAt: 0 };
        tiles.push(tile);
        paint(tile);
      }
    }
    pointerMoved = true;
  }

  function flip(tile, choice) {
    tile.before = tile.after;
    tile.after = choice;
    tile.start = time;
    moving.add(tile);
  }

  function drift(tile) {
    if (tile.after !== tile.home || time - tile.start < 860) return;
    flip(tile, (tile.home + 1 + Math.floor(Math.random() * 3)) % 4);
    tile.returnAt = time + 260 + 600 + Math.random() * 1400;
    away.add(tile);
  }

  function spreadHeat() {
    for (const tile of near) {
      tile.target = 0;
      moving.add(tile);
    }
    near.clear();
    const col = Math.floor((pointerX - offsetX) / step);
    const row = Math.floor((pointerY - offsetY) / step);
    const reach = Math.ceil(160 / step) + 1;
    for (let r = Math.max(0, row - reach); r < Math.min(rows, row + reach + 1); r++) {
      for (let c = Math.max(0, col - reach); c < Math.min(columns, col + reach + 1); c++) {
        const tile = tiles[r * columns + c];
        const distance = Math.hypot(tile.x + size / 2 - pointerX, tile.y + size / 2 - pointerY);
        if (distance >= 160) continue;
        tile.target = (1 - distance / 160) ** 1.4;
        near.add(tile);
        moving.add(tile);
      }
    }
    pointerMoved = false;
  }

  function animate(timestamp) {
    const dt = previousTime ? Math.min(timestamp - previousTime, 80) : 0;
    previousTime = timestamp;
    time += dt;
    if (pointerMoved) spreadHeat();
    const starts = Math.floor(tiles.length * .012 * dt / 1000 + Math.random());
    for (let i = 0; i < starts; i++) drift(tiles[Math.floor(Math.random() * tiles.length)]);
    for (const tile of near) {
      if (Math.random() < .012 * 11 * tile.target * dt / 1000) drift(tile);
    }
    for (const tile of away) {
      if (time >= tile.returnAt) {
        flip(tile, tile.home);
        away.delete(tile);
      }
    }
    for (const tile of moving) {
      tile.heat += (tile.target - tile.heat) * (1 - Math.exp(-dt / 65));
      const settled = Math.abs(tile.target - tile.heat) < .004;
      if (settled) tile.heat = tile.target;
      paint(tile);
      if (settled && time - tile.start >= 860) moving.delete(tile);
    }
    frame = requestAnimationFrame(animate);
  }

  function schedule() {
    cancelAnimationFrame(frame);
    previousTime = 0;
    if (visible && !document.hidden && !reducedMotion.matches) frame = requestAnimationFrame(animate);
  }

  function point(event) {
    pointerX = event.pageX - heroX;
    pointerY = event.pageY - heroY;
    pointerMoved = true;
  }
  function leave() {
    pointerX = pointerY = -1000;
    pointerMoved = true;
  }
  function motionPreference() {
    hero.removeEventListener("pointermove", point);
    hero.removeEventListener("pointerleave", leave);
    if (!reducedMotion.matches) {
      hero.addEventListener("pointermove", point);
      hero.addEventListener("pointerleave", leave);
    }
    leave();
    resize();
    schedule();
  }

  new ResizeObserver(resize).observe(hero);
  document.fonts.ready.then(resize);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    schedule();
  }).observe(hero);
  document.addEventListener("visibilitychange", schedule);
  reducedMotion.addEventListener("change", motionPreference);
  motionPreference();
}

function within(calls) {
  if (calls.length < 2) return null;
  let matching = 0;
  for (const letter of letters) {
    const count = calls.filter(call => call === letter).length;
    matching += count * (count - 1);
  }
  const pairs = calls.length * (calls.length - 1);
  return (pairs - matching) / pairs;
}

function measure(base, variant) {
  const validBase = base.filter(call => call !== "∅");
  const validVariant = variant.filter(call => call !== "∅");
  const w0 = within(validBase), wt = within(validVariant);
  const pairs = validBase.length * validVariant.length;
  let disagreements = 0;
  for (const left of validBase) {
    for (const right of validVariant) disagreements += Number(left !== right);
  }
  const cross = pairs ? disagreements / pairs : null;
  const baseline = w0 === null || wt === null ? null : (w0 + wt) / 2;
  // With at most three calls per side, every C and B is a multiple of 1/36.
  // Subtract in those units so equal fractions always produce an exact zero.
  const shift = baseline === null ? null : (Math.round(36 * cross) - Math.round(36 * baseline)) / 36;
  return { w0, wt, cross, baseline, shift, pairs, disagreements };
}

function r3Playground() {
  const widget = document.querySelector("#playground");
  const buttons = [...widget.querySelectorAll(".call")];
  const presets = [...widget.querySelectorAll("[data-preset]")];
  const crossGrid = widget.querySelector(".cross-grid");
  const readouts = [...widget.querySelectorAll(".results dd")];
  const baselineBar = widget.querySelector(".baseline");
  const shiftBar = widget.querySelector(".shift");
  const tick = widget.querySelector(".tick");
  const note = widget.querySelector(".bar-note");
  let choices = buttons.map(button => button.dataset.choice);
  let midpoint, autoplay;

  function render() {
    buttons.forEach((button, i) => {
      button.dataset.choice = choices[i];
      button.textContent = choices[i];
      button.setAttribute("aria-label", (i < 3 ? "Base" : "Variant") + " call " + (i % 3 + 1) + ", " + choices[i]);
    });
    const base = choices.slice(0, 3), variant = choices.slice(3);
    const { w0, wt, cross, baseline, shift, pairs, disagreements } = measure(base, variant);
    crossGrid.replaceChildren();
    for (const left of base) {
      for (const right of variant) {
        const cell = document.createElement("span");
        cell.className = "cell";
        cell.dataset.choice = left;
        const excluded = left === "∅" || right === "∅";
        if (excluded) {
          cell.classList.add("excluded");
          cell.textContent = left + "/" + right;
        } else if (left === right) {
          cell.textContent = left;
        } else {
          cell.classList.add("split");
          cell.style.setProperty("--other", "var(--" + right.toLowerCase() + ")");
          cell.innerHTML = "<span>" + left + "</span><span>" + right + "</span>";
        }
        cell.setAttribute("role", "img");
        cell.setAttribute("aria-label", "Base " + left + ", variant " + right + ", " + (excluded ? "excluded" : left === right ? "agree" : "disagree"));
        crossGrid.append(cell);
      }
    }
    [w0, wt, cross, baseline, shift].forEach((value, i) => {
      const result = readouts[i];
      if (value === null) {
        const reason = i === 2 ? "needs a valid call on each side" : i < 2 ? "needs 2 valid calls" : "needs both W values";
        result.innerHTML = "<small>" + reason + "</small>—";
      } else {
        const fraction = i === 2 ? "<small>" + disagreements + "/" + pairs + "</small>" : "";
        result.innerHTML = fraction + value.toFixed(2).replace("-", "−");
      }
    });
    baselineBar.style.transform = "translateX(" + 100 * ((baseline ?? 0) - 1) + "%)";
    shiftBar.style.transform = "translateX(" + 100 * (baseline ?? 0) + "%) scaleX(" + Math.max(0, shift ?? 0) + ")";
    tick.hidden = cross === null;
    tick.style.transform = "translateX(" + 100 * cross + "%)";
    note.textContent = shift === null ? "Decomposition needs both W values." :
      shift < 0 ? "S < 0: less than repetition predicts" : "Hatched B + solid S = C";
    presets.forEach(button => button.setAttribute("aria-pressed", button.dataset.preset === choices.join("")));
  }

  function change(next) {
    clearTimeout(midpoint);
    choices = [...next];
    for (const button of buttons) {
      button.getAnimations().forEach(animation => animation.cancel());
    }
    const changed = buttons.filter((button, i) => button.dataset.choice !== choices[i]);
    if (reducedMotion.matches || !changed.length) {
      render();
      return;
    }
    changed.forEach(button => button.animate([
      { transform: "scaleY(1)", opacity: 1 },
      { transform: "scaleY(0)", opacity: .65 },
      { transform: "scaleY(1)", opacity: 1 }
    ], { duration: 260 }));
    midpoint = setTimeout(render, 130);
  }

  const firstView = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    firstView.disconnect();
    let index = 3;
    autoplay = setInterval(() => {
      index = (index + 1) % presets.length;
      change(presets[index].dataset.preset);
    }, 4500);
  });
  function stopAutoplay() {
    clearInterval(autoplay);
    firstView.disconnect();
  }
  for (const event of ["pointerdown", "focusin", "keydown", "click"]) widget.addEventListener(event, stopAutoplay, { once: true });
  reducedMotion.addEventListener("change", stopAutoplay);
  buttons.forEach((button, i) => button.addEventListener("click", () => {
    const cycle = "ABCD∅";
    const next = choices.slice();
    next[i] = cycle[(cycle.indexOf(next[i]) + 1) % cycle.length];
    change(next);
  }));
  presets.forEach(button => button.addEventListener("click", () => change(button.dataset.preset)));
  render();
  if (!reducedMotion.matches) firstView.observe(widget);
}

function chartDemo() {
  const demo = document.querySelector(".demo");
  const chips = [...demo.querySelectorAll(".chips button")];
  const list = demo.querySelector(".options");
  const rows = [...list.children];
  const question = demo.querySelector("#station-question");
  const originalQuestion = question.textContent;
  const vertical = demo.querySelector(".vertical-bars");
  for (const effect of ["photo", "quality"]) {
    const layer = vertical.cloneNode(true);
    layer.setAttribute("class", "filtered-chart " + effect + "-chart");
    layer.setAttribute("aria-hidden", "true");
    if (effect === "photo") {
      const paper = document.createElementNS(svgNS, "rect");
      paper.setAttribute("width", "100%");
      paper.setAttribute("height", "100%");
      paper.setAttribute("fill", "var(--bg)");
      layer.prepend(paper);
    }
    vertical.after(layer);
  }
  function select(mode) {
    const reversed = mode === "choice-order";
    const reorder = reversed !== (demo.dataset.mode === "choice-order");
    const first = reorder ? rows.map(row => row.getBoundingClientRect().top) : [];
    demo.dataset.mode = mode;
    chips.forEach(button => button.setAttribute("aria-pressed", button.dataset.mode === mode));
    question.textContent = mode === "wording" ? "At which station is daily ridership highest?" : originalQuestion;
    demo.querySelector(".order-note").hidden = !reversed;
    if (!reorder) return;
    rows.forEach(row => row.getAnimations().forEach(animation => animation.cancel()));
    const order = reversed ? rows.slice().reverse() : rows;
    order.forEach((row, i) => {
      const tile = row.querySelector(".option-tile");
      tile.dataset.choice = tile.textContent = letters[i];
      list.append(row);
    });
    if (!reducedMotion.matches) {
      const last = rows.map(row => row.getBoundingClientRect().top);
      rows.forEach((row, i) => row.animate([
        { transform: "translateY(" + (first[i] - last[i]) + "px)" },
        { transform: "translateY(0)" }
      ], { duration: 300, easing: "cubic-bezier(.2,.7,.2,1)" }));
    }
  }
  chips.forEach(button => button.addEventListener("click", () => select(button.dataset.mode)));
}

function conditionMap() {
  const map = document.querySelector(".pair-map");
  const wires = map.querySelector(".connectors");
  const cards = [...map.querySelectorAll(".condition")];
  const paired = cards.filter(card => card.dataset.partner);
  for (const native of paired) {
    const control = document.getElementById(native.dataset.partner);
    const copy = control.cloneNode(true);
    copy.removeAttribute("id");
    copy.removeAttribute("tabindex");
    copy.classList.add("mobile-control");
    copy.querySelector("small").prepend("generative control · ");
    native.after(copy);
    native.setAttribute("aria-description", "Paired with " + control.querySelector("strong").textContent);
    const path = document.createElementNS(svgNS, "path");
    path.dataset.from = native.id;
    path.dataset.to = native.dataset.partner;
    wires.append(path);
  }
  const paths = [...wires.children];
  function connect() {
    if (mobile.matches) return;
    const origin = map.getBoundingClientRect();
    const boxes = new Map(cards.map(card => [card.id, card.getBoundingClientRect()]));
    for (const path of paths) {
      const start = boxes.get(path.dataset.from), end = boxes.get(path.dataset.to);
      const x = start.right - origin.left, endX = end.left - origin.left;
      const y = start.top - origin.top + start.height / 2, endY = end.top - origin.top + end.height / 2;
      const middle = (x + endX) / 2;
      path.setAttribute("d", "M" + x + " " + y + "C" + middle + " " + y + " " + middle + " " + endY + " " + endX + " " + endY);
    }
  }
  function highlight() {
    const selected = mobile.matches ? null : map.querySelector(".condition:focus-visible") || map.querySelector(".condition:hover");
    const linked = new Set([selected?.id]);
    for (const path of paths) {
      const active = selected && [path.dataset.from, path.dataset.to].includes(selected.id);
      path.classList.toggle("linked", Boolean(active));
      path.classList.toggle("dimmed", Boolean(selected && !active));
      if (active) {
        linked.add(path.dataset.from);
        linked.add(path.dataset.to);
      }
    }
    for (const card of cards) {
      card.classList.toggle("linked", linked.has(card.id));
      card.classList.toggle("dimmed", Boolean(selected && !linked.has(card.id)));
    }
  }
  for (const card of cards) {
    card.addEventListener("pointerenter", highlight);
    card.addEventListener("pointerleave", highlight);
    card.addEventListener("focus", highlight);
    card.addEventListener("blur", () => requestAnimationFrame(highlight));
  }
  mobile.addEventListener("change", highlight);
  new ResizeObserver(connect).observe(map);
  document.fonts.ready.then(connect);
}

function revealSections() {
  const reveal = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.remove("waiting");
      entry.target.classList.add("entering");
      reveal.unobserve(entry.target);
    }
  });
  const groups = document.querySelectorAll(".section-head, .definitions, .domains, .questions, .pipeline");
  for (const group of groups) {
    [...group.children].forEach((child, i) => {
      child.classList.add("waiting");
      child.style.setProperty("--delay", i * 60 + "ms");
      reveal.observe(child);
    });
  }
  for (const element of document.querySelectorAll(".widget, .counts, .demo, .pair-map, .footnote, .resources, #cite .code-block")) {
    element.classList.add("waiting");
    reveal.observe(element);
  }
  const counter = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    counter.disconnect();
    const numbers = [...entry.target.querySelectorAll("[data-count]")];
    const start = performance.now();
    function count(now) {
      const progress = reducedMotion.matches ? 1 : Math.min(1, (now - start) / 1100);
      const eased = 1 - (1 - progress) ** 3;
      for (const number of numbers) number.textContent = Math.round(eased * Number(number.dataset.count)).toLocaleString("en-US");
      if (progress < 1) requestAnimationFrame(count);
    }
    requestAnimationFrame(count);
  });
  counter.observe(document.querySelector(".counts"));
}

const nav = document.querySelector(".nav");
function updateNav() {
  nav.classList.toggle("scrolled", window.scrollY > 24);
}
window.addEventListener("scroll", updateNav, { passive: true });
updateNav();
drawDecisionBoard();
r3Playground();
chartDemo();
conditionMap();
if (!reducedMotion.matches) revealSections();

for (const button of document.querySelectorAll(".copy")) {
  let reset;
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.nextElementSibling.textContent);
    clearTimeout(reset);
    button.textContent = "Copied";
    reset = setTimeout(() => { button.textContent = "Copy"; }, 1500);
  });
}

for (const element of document.querySelectorAll("[data-tex]")) {
  katex.render(element.dataset.tex, element, { displayMode: element.parentElement.classList.contains("formula"), output: "htmlAndMathml" });
}
