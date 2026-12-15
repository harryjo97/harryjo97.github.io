(() => {
  const controls = document.querySelector(".publication-filters");
  const list = document.getElementById("publication-list");
  const buttons = controls.querySelectorAll("button");

  function showView(view) {
    list.classList.toggle("selected-only", view === "selected");
    buttons.forEach(button => {
      button.setAttribute("aria-pressed", String(button.id === view));
    });
  }

  function showLinkedView() {
    showView(location.hash === "#full" ? "full" : "selected");
  }

  buttons.forEach(button => {
    button.addEventListener("click", () => {
      showView(button.id);
      history.replaceState(null, "", "#" + button.id);
    });
  });

  // The theme handles in-page links with pushState, which skips hashchange.
  document.querySelectorAll('a[href="#selected"], a[href="#full"]').forEach(link => {
    link.addEventListener("click", () => showView(link.hash.slice(1)));
  });
  window.addEventListener("hashchange", showLinkedView);
  showLinkedView();
  controls.hidden = false;
})();
