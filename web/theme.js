// Set the theme before the first paint (kept out of the page so the CSP needs no inline script).
try {
  var savedTheme = localStorage.getItem("lr-theme");
  var prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  document.documentElement.dataset.theme = savedTheme || (prefersLight ? "light" : "dark");
} catch (e) {}
