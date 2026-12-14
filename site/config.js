/* Optional configurable URLs for FORTHBrain static hosting (progressive enhancement).
 * Leave empty until the owner confirms the public repository URL and domain.
 * Do not add analytics, trackers, or external scripts here.
 */
window.FORTHBRAIN_SITE_CONFIG = {
  BASE_URL: "",
  REPO_URL: ""
};

(function applyConfiguredLinks() {
  var cfg = window.FORTHBRAIN_SITE_CONFIG || {};
  if (!cfg.REPO_URL) return;
  var repoBase = cfg.REPO_URL.replace(/\/+$/, "");
  document.querySelectorAll("[data-repo-path]").forEach(function (el) {
    var rel = el.getAttribute("data-repo-path").replace(/^\/+/, "");
    el.setAttribute("href", repoBase + (rel ? "/blob/main/" + rel : ""));
  });
})();
