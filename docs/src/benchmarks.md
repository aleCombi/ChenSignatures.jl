# Benchmarks

ChenSignatures.jl against pySigLib, iisignature, sigkernel and its own Python
wrapper, run every week and on each release against their latest versions. The
page below is the latest run, whichever version of these docs you are reading.
It opens on its own at [/benchmarks/](https://aleCombi.github.io/ChenSignatures.jl/benchmarks/).

```@raw html
<style>
#benchmarks { width: 100%; min-height: 80vh; border: 0; }
/* Wider than the text column, up to the window's right edge: the plots sit
   beside their tables. Below 1056px Documenter hides the sidebar. */
@media (min-width: 1056px) {
  #benchmarks { width: min(calc(100vw - 20rem - 2rem), 1500px); }
}
</style>
<p id="benchmarks-missing" hidden><em>No benchmark run has been published yet.</em></p>
<iframe id="benchmarks" title="Benchmarks" hidden></iframe>
<script>
(() => {
  // The page is published by .github/workflows/Benchmarks.yml, separately
  // from these docs: it may not exist yet.
  const src = "/ChenSignatures.jl/benchmarks/";
  const f = document.getElementById("benchmarks");
  fetch(src, { method: "HEAD" }).then(r => {
    if (!r.ok) throw r.status;
    f.src = src;
    f.hidden = false;
  }).catch(() => { document.getElementById("benchmarks-missing").hidden = false; });
  const fit = () => {
    const d = f.contentDocument;
    if (d && d.body) f.style.height = d.body.scrollHeight + 40 + "px";
  };
  f.addEventListener("load", () => {
    fit();
    new ResizeObserver(fit).observe(f.contentDocument.body);
  });
  // Left and right move between its slides also when the focus is out here.
  document.addEventListener("keydown", e => {
    const move = f.contentWindow && f.contentWindow.benchmarksMove;
    if (!move || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (e.target.closest("input, textarea, select, [contenteditable]")) return;
    if (e.key === "ArrowRight") move(1);
    else if (e.key === "ArrowLeft") move(-1);
    else return;
    e.preventDefault();
  });
})();
</script>
```
