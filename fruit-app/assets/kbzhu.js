(() => {
  const panel = document.getElementById("kbzhu-panel");
  if (!panel) return;
  const rows = [...panel.querySelectorAll("[data-kbzhu-row]")];
  const summaryKcal = document.getElementById("kbzhu-summary-kcal");
  const totalKcal = document.getElementById("kbzhu-total-kcal");
  const macros = document.getElementById("kbzhu-macros");

  function recalculate() {
    let kcal = 0;
    let protein = 0;
    let fat = 0;
    let carbs = 0;
    for (const row of rows) {
      const input = row.querySelector("input");
      const grams = Math.max(0, Number.parseFloat(input.value) || 0);
      const factor = grams / 100;
      const rowKcal = Number(row.dataset.kcal) * factor;
      kcal += rowKcal;
      protein += Number(row.dataset.protein) * factor;
      fat += Number(row.dataset.fat) * factor;
      carbs += Number(row.dataset.carbs) * factor;
      row.querySelector("[data-row-kcal]").textContent = Math.round(rowKcal) + " ккал";
    }
    const rounded = Math.round(kcal);
    summaryKcal.textContent = String(rounded);
    totalKcal.textContent = rounded + " ккал";
    macros.textContent = `Б ${protein.toFixed(1)} · Ж ${fat.toFixed(1)} · У ${carbs.toFixed(1)} г`;
  }

  for (const row of rows) {
    row.querySelector("input").addEventListener("input", recalculate);
  }
})();
