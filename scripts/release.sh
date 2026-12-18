#!/usr/bin/env bash
# Releases ChenSignatures.jl from this machine: bumps the version, asks the Julia
# registry to register it, and publishes the GPU benchmarks of the release.
#
#   scripts/release.sh VERSION NOTES.md            release
#   scripts/release.sh VERSION NOTES.md --dry-run  the checks only
#
# NOTES.md is the release notes, with a "## Breaking changes" section even when
# there are none: General's AutoMerge blocks a 0.x minor bump without one.
# After the registry merges, TagBot tags the release, and the tag publishes the
# Python package and runs the CPU benchmarks.
set -euo pipefail

die() { echo "release: $*" >&2; exit 1; }
[[ $# -ge 2 ]] || die "usage: scripts/release.sh VERSION NOTES.md [--dry-run]"
version="$1"; notes="$2"; dry=0
[[ "${3:-}" == "--dry-run" ]] && dry=1

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$repo"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "VERSION must be X.Y.Z, got $version"
[[ -f "$notes" ]] || die "no release notes at $notes"
grep -q "^## Breaking changes" "$notes" || die "$notes needs a '## Breaking changes' section"

current="$(sed -n 's/^version = "\(.*\)"/\1/p' Project.toml)"
[[ "$(printf '%s\n%s\n' "$current" "$version" | sort -V | tail -1)" == "$version" && "$current" != "$version" ]] \
  || die "$version is not above the current $current"

[[ "$(git branch --show-current)" == master ]] || die "not on master"
[[ -z "$(git status --porcelain)" ]] || die "uncommitted changes"
git fetch -q origin master
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/master)" ]] || die "master differs from origin/master"

sha="$(git rev-parse HEAD)"
ci="$(gh run list --commit "$sha" --workflow CI.yml --json status,conclusion \
      -q '.[0] | if .status == "completed" then .conclusion else .status end')"
[[ "$ci" == success ]] || die "CI on $(git rev-parse --short HEAD) is '${ci:-not run}', not success"

# The GPU publish runs after the registration request: check what it needs first.
nvidia-smi -L >/dev/null 2>&1 || die "no NVIDIA GPU here, needed for the GPU benchmarks"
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

echo "release $current -> $version from $(git rev-parse --short HEAD); checks passed"
if (( dry )); then
  echo "dry run: nothing changed"
  exit 0
fi

sed -i "s/^version = \"$current\"/version = \"$version\"/" Project.toml
git commit -q -m "Version $version" Project.toml
git push -q origin master
sha="$(git rev-parse HEAD)"

slug="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
body="$(printf '@JuliaRegistrator register\n\nRelease notes:\n\n%s\n' "$(cat "$notes")")"
gh api "repos/$slug/commits/$sha/comments" -f body="$body" --jq .html_url >/dev/null
# The registry bot replies on the commit within a minute or so, with its General PR.
reply=""
for _ in $(seq 18); do
  reply="$(gh api "repos/$slug/commits/$sha/comments" \
           --jq '[.[] | select(.user.login == "JuliaRegistrator") | .body] | last // empty')"
  [[ -n "$reply" ]] && break
  sleep 10
done
echo "registry: ${reply:-no reply yet, see https://github.com/$slug/commit/$sha}" | head -1

benchmark/publish-gpu.sh

cat <<EOF

Version $version: committed, pushed, registration requested, GPU benchmarks published.
Still to check:
  - the General PR above (AutoMerge takes about 15 to 25 minutes)
  - the tag v$version once it merges; if TagBot does not fire: gh workflow run TagBot.yml
  - the PyPI publish of that tag: gh run list --workflow PublishPython.yml
EOF
