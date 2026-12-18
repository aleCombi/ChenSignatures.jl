#!/usr/bin/env bash
# Runs the GPU suite on this machine and publishes its ratios to the /benchmarks/
# page on gh-pages, as the latest GPU run. scripts/release.sh runs it on each
# release; run it alone to refresh the GPU slides.
#
#   benchmark/publish-gpu.sh             run and publish
#   benchmark/publish-gpu.sh --no-push   run and build the page, publish nothing
set -euo pipefail

push=1
[[ "${1:-}" == "--no-push" ]] && push=0

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
harness="$repo/benchmark/harness"
die() { echo "publish-gpu: $*" >&2; exit 1; }

nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU here"
# On battery the GPU and CPU are throttled, and the ratios move.
# Plugged in: a mains or USB-C supply online (a machine with a battery only).
plugged() {
  local f found=0
  for f in /sys/class/power_supply/*; do
    case "$(cat "$f/type" 2>/dev/null)" in
      Battery) found=1 ;;
      Mains|USB) [[ "$(cat "$f/online" 2>/dev/null)" == 1 ]] && return 0 ;;
    esac
  done
  (( ! found ))  # no battery: a desktop, always plugged in
}
plugged || die "on battery: plug in first"
# The run records our version as `git describe`: a dirty tree is not a version.
[[ -z "$(git -C "$repo" status --porcelain)" ]] || die "uncommitted changes in $repo"

stamp="$(date -u +%Y-%m-%dT%H%M)"
out="$repo/benchmark/results/$stamp-gpu"
cd "$harness"
uv sync --quiet --project adapters/python/pysiglib --extra gpu
uv sync --quiet --project adapters/python/sigkernel --extra gpu
uv run sigbench run ../suites/gpu.toml --libraries ChenSignatures.jl,pySigLib,sigkernel \
  --memory-limit 6G --total-memory-limit 12G --out "$out"

pages="$(mktemp -d)/pages"
cleanup() { git -C "$repo" worktree remove --force "$pages" 2>/dev/null || true; }
trap cleanup EXIT
git -C "$repo" fetch -q origin gh-pages
git -C "$repo" worktree add -q --detach "$pages" origin/gh-pages

# The page is rebuilt from the history on gh-pages, which the weekly job may push
# to meanwhile: on a rejected push, start again from its latest state.
for attempt in 1 2 3 4 5; do
  uv run sigbench report "$out" --public "$pages/benchmarks/data/$stamp-gpu" \
    --html "$pages/benchmarks/index.html" --history "$pages/benchmarks/data" \
    --markdown "$out/summary.md" || die "problems in the run, not published: see $out/summary.md"
  if (( ! push )); then
    echo "built, not pushed: $pages/benchmarks/index.html (removed on exit; summary in $out)"
    exit 0
  fi
  git -C "$pages" add benchmarks
  git -C "$pages" commit -q -m "Benchmarks: GPU run $stamp"
  if git -C "$pages" push -q origin HEAD:gh-pages; then
    echo "published: GPU run $stamp"
    exit 0
  fi
  sleep $((attempt * 10))
  git -C "$pages" fetch -q origin gh-pages
  git -C "$pages" reset -q --hard origin/gh-pages
done
die "could not push to gh-pages"
