(() => {
  const canvas = document.getElementById("scan-chart");
  if (!canvas || !window.Chart) return;
  const records = JSON.parse(document.getElementById("chart-records").textContent);
  const fruits = JSON.parse(document.getElementById("chart-fruits").textContent);
  const muted = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim();
  const line = getComputedStyle(document.documentElement).getPropertyValue("--line").trim();
  const options = { responsive: true, maintainAspectRatio: false, animation: false };
  new window.Chart(canvas, {
    type: "bar",
    data: {
      labels: records.map(item => "#" + item.id),
      datasets: Object.entries(fruits).map(([fruit, entry]) => ({
        label: entry[0],
        data: records.map(item => item.counts[fruit] || 0),
        backgroundColor: entry[2], categoryPercentage: 0.72, maxBarThickness: 38
      }))
    },
    options: {
      ...options,
      interaction: { intersect: false, mode: "index" },
      scales: {
        x: { stacked: true, grid: { display: false }, ticks: { color: muted } },
        y: { stacked: true, beginAtZero: true, grid: { color: line }, ticks: { color: muted, precision: 0 } }
      },
      plugins: {
        legend: { position: "bottom", labels: { color: muted, usePointStyle: true, boxWidth: 8, padding: 18 } },
        tooltip: { callbacks: { title: items => records[items[0].dataIndex].date } }
      }
    }
  });
})();
