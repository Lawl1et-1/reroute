// Reroute site: language switch, active nav section, figure lightbox. No dependencies.
(function () {
  "use strict";
  var root = document.documentElement;
  var titles = {
    en: "Reroute: Evolutionary Minimal-Intervention Repair of Damaged Neural Networks",
    fr: "Reroute : réparation évolutionnaire à intervention minimale de réseaux de neurones endommagés"
  };

  // ---------- language ----------
  var altEn = new WeakMap();
  function setLang(lang) {
    root.lang = lang;
    try { localStorage.setItem("reroute-lang", lang); } catch (e) {}
    document.title = titles[lang];
    document.querySelectorAll(".lang-switch button").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.lang === lang));
    });
    document.querySelectorAll("img[data-alt-fr]").forEach(function (img) {
      if (!altEn.has(img)) altEn.set(img, img.alt);
      img.alt = lang === "fr" ? img.dataset.altFr : altEn.get(img);
    });
  }
  document.querySelectorAll(".lang-switch button").forEach(function (b) {
    b.addEventListener("click", function () { setLang(b.dataset.lang); });
  });
  setLang(root.lang === "fr" ? "fr" : "en");

  // ---------- active section in the top nav ----------
  var links = Array.prototype.slice.call(document.querySelectorAll(".topnav a[href^='#']"));
  var sections = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
  function updateActive() {
    var y = window.scrollY + window.innerHeight * 0.3;
    var current = -1;
    sections.forEach(function (s, i) { if (s && s.offsetTop <= y) current = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) current = sections.length - 1;
    links.forEach(function (a, i) {
      var on = i === current;
      a.classList.toggle("active", on);
      if (on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
    var act = links[current];
    if (act && act.scrollIntoView && act.parentElement.scrollWidth > act.parentElement.clientWidth) {
      var nav = act.parentElement;
      var left = act.offsetLeft - nav.clientWidth / 2 + act.clientWidth / 2;
      nav.scrollTo({ left: left, behavior: "smooth" });
    }
  }
  var ticking = false;
  window.addEventListener("scroll", function () {
    if (!ticking) { ticking = true; requestAnimationFrame(function () { updateActive(); ticking = false; }); }
  }, { passive: true });
  window.addEventListener("resize", updateActive);
  updateActive();

  // ---------- lightbox ----------
  var dlg = document.getElementById("lightbox");
  var scroller = document.getElementById("lb-scroll");
  var titleEl = document.getElementById("lb-title");
  var pngLink = document.getElementById("lb-png");
  var actualBtn = document.getElementById("lb-actual");
  var img = document.createElement("img");
  scroller.appendChild(img);

  function toggleActual() { scroller.classList.toggle("actual"); }
  img.addEventListener("click", toggleActual);
  actualBtn.addEventListener("click", toggleActual);
  document.getElementById("lb-close").addEventListener("click", function () { dlg.close(); });
  dlg.addEventListener("click", function (e) { if (e.target === dlg || e.target === scroller) dlg.close(); });
  dlg.addEventListener("close", function () { scroller.classList.remove("actual"); img.removeAttribute("src"); });

  document.querySelectorAll(".zoom").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var thumb = btn.querySelector("img");
      var h = btn.parentElement.querySelector("figcaption h3");
      img.src = btn.dataset.full;
      img.alt = thumb.alt;
      titleEl.textContent = h ? h.innerText : "";
      pngLink.href = "https://github.com/Lawl1et-1/reroute/blob/master/results/figures/" + btn.dataset.png + ".png";
      if (typeof dlg.showModal === "function") dlg.showModal();
      else window.open(btn.dataset.full, "_blank");
    });
  });
})();
