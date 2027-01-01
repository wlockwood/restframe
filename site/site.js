// Show repository links only when config.js names a repository.
(function () {
  var url = (window.RESTFRAME_REPO_URL || "").trim().replace(/\/+$/, "");
  if (!/^https:\/\//.test(url)) return;
  document.querySelectorAll("[data-repo]").forEach(function (box) {
    box.querySelectorAll("a").forEach(function (a) {
      a.href = url + (a.getAttribute("data-path") || "");
    });
    box.querySelectorAll("[data-repo-url]").forEach(function (el) { el.textContent = url; });
    box.hidden = false;
  });
})();
