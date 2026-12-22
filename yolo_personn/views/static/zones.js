"use strict";
const editor = document.querySelector(".editor");
const svg = editor.querySelector("svg");
const button = (id) => document.getElementById(id);
const message = button("message");
const zones = JSON.parse(button("zones").textContent);
let points = [];
let dirty = false;

const kind = () => document.querySelector("[name=kind]:checked").value;

function shape(tag, list, name) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  node.setAttribute("points", list.map((p) => p.join(",")).join(" "));
  node.setAttribute("class", name);
  svg.append(node);
  return node;
}

function draw() {
  svg.replaceChildren();
  for (const name of ["include", "exclude"]) {
    zones[name].forEach((polygon, index) => {
      shape("polygon", polygon, name).addEventListener("click", (event) => {
        if (points.length) return;
        event.stopPropagation();
        zones[name].splice(index, 1);
        change();
      });
    });
  }
  // un point seul est doublé pour rester visible
  if (points.length) shape("polyline", points.length === 1 ? [points[0], points[0].map((v) => v + 0.004)] : points, kind());
  button("close").disabled = points.length < 3;
  button("undo").disabled = !points.length;
  button("save").disabled = !dirty || points.length > 0;
}

function change() {
  dirty = true;
  message.textContent = "Modifications non enregistrées";
  draw();
}

svg.addEventListener("click", (event) => {
  const box = svg.getBoundingClientRect();
  const clamp = (v) => Math.round(Math.min(1, Math.max(0, v)) * 1000) / 1000;
  points.push([clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)]);
  draw();
});
button("close").addEventListener("click", () => {
  zones[kind()].push(points);
  points = [];
  change();
});
button("undo").addEventListener("click", () => { points.pop(); draw(); });
button("clear").addEventListener("click", () => {
  points = [];
  zones.include = [];
  zones.exclude = [];
  change();
});
button("save").addEventListener("click", async () => {
  try {
    const response = await fetch(`/api/cameras/${editor.dataset.camera}/zones`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(zones),
    });
    if (!response.ok) throw new Error(response.status);
    dirty = false;
    message.textContent = "Enregistré, déjà appliqué";
  } catch {
    message.textContent = "Échec de l'enregistrement, réessayez";
  }
  draw();
});
document.querySelectorAll("[name=kind]").forEach((input) => input.addEventListener("change", draw));
window.addEventListener("beforeunload", (event) => { if (dirty || points.length) event.preventDefault(); });
draw();
