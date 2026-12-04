/* Open in the white theme once, even if the browser remembers the earlier dark one.
   After that, the theme switch in the header is respected. */
(() => {
  const done = "smartdesk-orange-theme";
  if (localStorage.getItem(done)) return;
  localStorage.setItem(done, "1");
  if (localStorage.getItem("vite-ui-theme") !== "light") {
    localStorage.setItem("vite-ui-theme", "light");
    location.reload();
  }
})();
