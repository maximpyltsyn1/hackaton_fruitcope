(() => {
  const panel = document.getElementById("region-editor");
  if (!panel) return;
  const seed = JSON.parse(document.getElementById("region-seed").textContent);
  const [width, height] = seed.size;
  const originals = seed.detections.map((item, index) => ({
    index,
    fruit: item.class,
    prediction: item.appearance_prediction,
    confidence: item.confidence,
    appearance: item.appearance || "",
    box: item.box.map((value, dimension) => value / (dimension % 2 === 0 ? width : height))
  }));
  const copyOriginals = () => originals.map(item => ({ ...item, box: [...item.box] }));
  const overlay = document.getElementById("region-overlay");
  const stage = document.getElementById("region-stage");
  const preview = document.getElementById("result-preview");
  const fruit = document.getElementById("region-fruit");
  const remove = document.getElementById("region-remove");
  const add = document.getElementById("region-add");
  const input = document.getElementById("region-edits");
  const status = document.getElementById("region-status");
  const countEditor = document.querySelector(".count-edit");
  const appearancePanel = document.querySelector(".appearance-edit");
  const appearanceList = appearancePanel.querySelector(".appearance-list");
  const appearanceHelp = document.getElementById("appearance-help");
  const itemTemplate = document.getElementById("appearance-item");
  const form = panel.closest("form");
  const appearanceMode = document.createElement("input");
  appearanceMode.type = "hidden";
  appearanceMode.name = "appearance_order";
  appearanceMode.value = "current";
  form.append(appearanceMode);
  let items = copyOriginals();
  let selected = -1;
  let drawing = false;
  let start = null;

  function shape(box, element) {
    const [left, top, right, bottom] = box;
    Object.assign(element.style, {
      left: left * 100 + "%", top: top * 100 + "%",
      width: (right - left) * 100 + "%", height: (bottom - top) * 100 + "%"
    });
  }

  function select(index, fromList) {
    if (drawing) setDrawing(false);
    selected = index;
    fruit.value = items[index].fruit;
    updateSelection();
    const button = overlay.children[index];
    if (fromList) button.scrollIntoView({ block: "nearest", behavior: "instant" });
  }

  function updateSelection() {
    items.forEach((item, index) => {
      const active = selected === index;
      overlay.children[index].setAttribute("aria-pressed", String(active));
      const row = appearanceList.children[index];
      row.classList.toggle("fruit-active", active);
      row.querySelector(".fruit-link").setAttribute("aria-pressed", String(active));
    });
    remove.disabled = selected < 0;
  }

  function renderAppearances() {
    appearancePanel.hidden = items.length === 0;
    appearanceHelp.hidden = !items.some(item => item.prediction);
    const rows = items.map((item, index) => {
      const row = itemTemplate.content.firstElementChild.cloneNode(true);
      const name = seed.fruits[item.fruit][1];
      const number = row.querySelector(".fruit-number");
      number.textContent = index + 1;
      number.style.setProperty("--region-color", seed.fruits[item.fruit][2]);
      row.querySelector(".fruit-name").textContent = name;
      const link = row.querySelector(".fruit-link");
      link.onclick = () => select(index, true);
      row.querySelector(".fruit-confidence").textContent = item.confidence == null
        ? "Вручную"
        : (item.confidence * 100).toFixed(1).replace(".", ",") + "%";
      if (item.prediction) {
        row.querySelector(".appearance-indicator").hidden = false;
        const badge = row.querySelector(".appearance-status");
        badge.classList.add(item.prediction);
        badge.textContent = item.prediction === "visible_damage"
          ? "Возможные признаки порчи"
          : seed.appearanceLabels[item.prediction];
      }
      const dropdown = row.querySelector("select");
      dropdown.name = "appearance_" + (index + 1);
      dropdown.setAttribute("aria-label", "Состояние плода " + (index + 1) + " · " + name);
      dropdown.value = item.appearance;
      dropdown.onfocus = () => select(index, false);
      dropdown.onchange = () => { item.appearance = dropdown.value; };
      return row;
    });
    appearanceList.replaceChildren(...rows);
  }

  function render() {
    overlay.replaceChildren();
    for (const [index, item] of items.entries()) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "region-box";
      button.style.setProperty("--region-color", seed.fruits[item.fruit][2]);
      const number = document.createElement("span");
      number.className = "fruit-number";
      number.textContent = index + 1;
      button.append(number);
      button.setAttribute("aria-label", "Плод " + (index + 1) + " · " + seed.fruits[item.fruit][1]);
      button.onclick = () => {
        if (!drawing) select(index, false);
      };
      shape(item.box, button);
      overlay.append(button);
    }
    renderAppearances();
    updateSelection();
    for (const field of countEditor.querySelectorAll("input, button")) field.disabled = Boolean(input.value);
  }

  function record() {
    input.value = JSON.stringify(items.map(item => item.index === null
      ? { index: null, fruit: item.fruit, box: item.box }
      : { index: item.index, fruit: item.fruit }));
    status.textContent = "Рамок после правки: " + items.length;
    render();
  }

  function setDrawing(value) {
    drawing = value;
    overlay.classList.toggle("region-drawing", value);
    add.setAttribute("aria-pressed", String(value));
    if (value) status.textContent = "Протяните рамку вокруг пропущенного плода.";
    else if (!input.value) status.textContent = "";
  }

  add.onclick = () => {
    selected = -1;
    setDrawing(!drawing);
    render();
  };
  fruit.onchange = () => {
    if (selected < 0 || items[selected].fruit === fruit.value) return;
    const item = items[selected];
    const original = originals[item.index];
    item.fruit = fruit.value;
    item.appearance = "";
    item.prediction = original?.fruit === item.fruit ? original.prediction : null;
    item.confidence = original?.fruit === item.fruit ? original.confidence : null;
    record();
  };
  remove.onclick = () => {
    if (selected < 0) return;
    items.splice(selected, 1);
    selected = -1;
    record();
  };
  document.getElementById("region-reset").onclick = () => {
    items = copyOriginals();
    selected = -1;
    input.value = "";
    setDrawing(false);
    status.textContent = "";
    render();
  };

  function point(event) {
    const bounds = overlay.getBoundingClientRect();
    const clamp = value => Math.max(0, Math.min(1, value));
    return [clamp((event.clientX - bounds.left) / bounds.width),
            clamp((event.clientY - bounds.top) / bounds.height)];
  }
  function rectangle(first, last) {
    return [Math.min(first[0], last[0]), Math.min(first[1], last[1]),
            Math.max(first[0], last[0]), Math.max(first[1], last[1])];
  }
  overlay.onpointerdown = event => {
    if (!drawing || !event.isPrimary || event.button !== 0 || items.length >= 300) return;
    event.preventDefault();
    start = point(event);
    overlay.setPointerCapture(event.pointerId);
    const ghost = document.createElement("div");
    ghost.className = "region-box region-ghost";
    overlay.append(ghost);
    shape(rectangle(start, start), ghost);
  };
  overlay.onpointermove = event => {
    if (start) shape(rectangle(start, point(event)), overlay.lastElementChild);
  };
  overlay.onpointercancel = () => { start = null; render(); };
  overlay.onpointerup = event => {
    if (!start) return;
    const box = rectangle(start, point(event));
    start = null;
    if (box[2] - box[0] >= .005 && box[3] - box[1] >= .005) {
      items.push({ index: null, fruit: fruit.value, box, appearance: "" });
      selected = items.length - 1;
      setDrawing(false);
      record();
    } else {
      render();
    }
  };

  panel.ontoggle = () => {
    setDrawing(false);
  };
  render();
  stage.querySelector("img").addEventListener("load", () => {
    preview.hidden = true;
    stage.hidden = false;
  });
  const image = stage.querySelector("img");
  if (image.complete && image.naturalWidth) {
    preview.hidden = true;
    stage.hidden = false;
  }
})();
