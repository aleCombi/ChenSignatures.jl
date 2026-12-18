# Benchmarks

ChenSignatures.jl against pySigLib, iisignature, sigkernel and its own Python
wrapper, run every week and on each release against their latest versions. The
page below is the latest run, whichever version of these docs you are reading.
Its GPU slides, the signature-kernel Gram matrix on CUDA, come from the latest
run on a laptop GPU, as GitHub's runners have none.
It opens on its own at [/benchmarks/](https://aleCombi.github.io/ChenSignatures.jl/benchmarks/).

The libraries compared, each with the paper it asks to be cited:

- [**pySigLib**](https://github.com/daniil-shmelev/pySigLib): D. Shmelev, C. Salvi,
  "pySigLib -- Fast Signature-Based Computations on CPU and GPU", 2025.
  [arXiv:2509.10613](https://arxiv.org/abs/2509.10613)
- [**iisignature**](https://github.com/bottler/iisignature): J. Reizenstein,
  B. Graham, "Algorithm 1004: The iisignature Library: Efficient Calculation of
  Iterated-Integral Signatures and Log Signatures", *ACM Transactions on
  Mathematical Software* 46(1), 2020. [doi:10.1145/3371237](https://doi.org/10.1145/3371237)
- [**sigkernel**](https://github.com/crispitagorico/sigkernel): C. Salvi, T. Cass,
  J. Foster, T. Lyons, W. Yang, "The Signature Kernel Is the Solution of a Goursat
  PDE", *SIAM Journal on Mathematics of Data Science* 3(3), 2021.
  [doi:10.1137/20M1366794](https://doi.org/10.1137/20M1366794)
- [**chen-signatures**](https://pypi.org/project/chen-signatures/): this package's
  own Python wrapper.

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
