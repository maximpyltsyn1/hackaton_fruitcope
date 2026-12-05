const form = document.getElementById("upload-form");
const zone = document.getElementById("drop-zone");
const input = document.getElementById("photo");
const nameLabel = document.getElementById("file-text");
const statusText = document.getElementById("upload-status");

function showFilename() {
  const file = input.files[0];
  nameLabel.textContent = file ? file.name : "Выберите фото или перетащите его сюда";
}

input.addEventListener("change", showFilename);
zone.addEventListener("dragover", event => {
  event.preventDefault();
  zone.classList.add("dragging");
});
zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
zone.addEventListener("drop", event => {
  event.preventDefault();
  zone.classList.remove("dragging");
  if (event.dataTransfer.files.length) {
    input.files = event.dataTransfer.files;
    showFilename();
  }
});
form.addEventListener("submit", () => {
  statusText.hidden = false;
  statusText.textContent = "Распознаём фрукты…";
  form.querySelector("button").disabled = true;
});
