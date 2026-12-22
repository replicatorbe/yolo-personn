"use strict";
const cards = [...document.querySelectorAll("[data-camera]")];
const lost = document.getElementById("lost");

async function refresh() {
  if (document.hidden) return;
  let states;
  try {
    const response = await fetch("/api/live");
    if (!response.ok) throw new Error(response.status);
    states = await response.json();
    lost.hidden = true;
  } catch {
    lost.hidden = false;
    return;
  }
  for (const card of cards) {
    const { online, present, spots } = states[card.dataset.camera];
    const seen = Object.values(present);
    const parked = spots.map((s) => `${s.name} : ${s.occupied ? "sur place" : "pas là"}`);
    card.classList.toggle("offline", !online);
    card.classList.toggle("active", seen.length > 0);
    card.querySelector(".state").textContent = !online ? "hors ligne" : [...seen, ...parked].join(", ") || "rien";
    if (online) card.querySelector("img").src = `/cameras/${card.dataset.camera}/image.jpg?t=${Date.now()}`;
  }
}

async function loop() {
  await refresh();
  setTimeout(loop, 2000);
}
document.addEventListener("visibilitychange", refresh);
loop();
