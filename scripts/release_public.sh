#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${HOME}/logos-adk-public"
BRANCH="main"
REMOTE="origin"
GITHUB_REPO=""
COMMIT_MESSAGE=""
RELEASE_TITLE=""
SKIP_BUILD=0
SKIP_PUSH=0
SKIP_RELEASE=0
DRY_RUN=0
WATCH_PYPI=0

usage() {
  cat <<'EOF'
Usage: scripts/release_public.sh [options]

Sync the current private workspace into the public repo, commit it, push it,
create a git tag, and create a GitHub Release. PyPI publication is expected
to happen via .github/workflows/publish-pypi.yml through Trusted Publishing.

Options:
  --target DIR           Public repo path. Default: $HOME/logos-adk-public
  --branch NAME          Branch to push. Default: main
  --remote NAME          Git remote name. Default: origin
  --github-repo OWNER/REPO
                         Create the GitHub repo with gh if REMOTE is missing.
  --commit-message MSG   Commit message. Default: "Release v<version>"
  --release-title TITLE  GitHub release title. Default: "v<version>"
  --skip-build           Skip python -m build validation in public repo
  --skip-push            Do not push branch or tag
  --skip-release         Do not create git tag or GitHub release
  --watch-pypi           After creating the release, watch publish-pypi workflow
  --dry-run              Print actions without changing anything
  -h, --help             Show this help

Examples:
  scripts/release_public.sh --github-repo your-user/logos-adk
  scripts/release_public.sh --target /home/anonim/logos-adk-public --watch-pypi
EOF
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "Missing required command: $1" >&2
    exit 1
  }
}

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '+'
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf '\n'
    return 0
  fi
  "$@"
}

run_in_target() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '+ (cd %q &&' "$TARGET_DIR"
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf ' )\n'
    return 0
  fi
  (
    cd "$TARGET_DIR"
    "$@"
  )
}

parse_repo_from_remote() {
  local url
  url="$(git -C "$TARGET_DIR" remote get-url "$REMOTE" 2>/dev/null || true)"
  if [[ -z "$url" ]]; then
    return 1
  fi
  url="${url%.git}"
  case "$url" in
    git@github.com:*)
      printf '%s\n' "${url#git@github.com:}"
      return 0
      ;;
    https://github.com/*)
      printf '%s\n' "${url#https://github.com/}"
      return 0
      ;;
    ssh://git@github.com/*)
      printf '%s\n' "${url#ssh://git@github.com/}"
      return 0
      ;;
  esac
  return 1
}

version_from_pyproject() {
  python3 - <<'PY'
import tomllib
from pathlib import Path
print(tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"])
PY
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      TARGET_DIR="$2"
      shift 2
      ;;
    --branch)
      BRANCH="$2"
      shift 2
      ;;
    --remote)
      REMOTE="$2"
      shift 2
      ;;
    --github-repo)
      GITHUB_REPO="$2"
      shift 2
      ;;
    --commit-message)
      COMMIT_MESSAGE="$2"
      shift 2
      ;;
    --release-title)
      RELEASE_TITLE="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --skip-push)
      SKIP_PUSH=1
      shift
      ;;
    --skip-release)
      SKIP_RELEASE=1
      shift
      ;;
    --watch-pypi)
      WATCH_PYPI=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

require_cmd git
require_cmd rsync
require_cmd python3

if [[ "$SKIP_RELEASE" -eq 0 || -n "$GITHUB_REPO" || "$WATCH_PYPI" -eq 1 ]]; then
  require_cmd gh
fi

if [[ ! -f "$SOURCE_DIR/pyproject.toml" ]]; then
  echo "Source pyproject.toml not found: $SOURCE_DIR" >&2
  exit 1
fi

if [[ ! -d "$TARGET_DIR" ]]; then
  echo "Target directory does not exist: $TARGET_DIR" >&2
  exit 1
fi

if [[ ! -d "$TARGET_DIR/.git" ]]; then
  echo "Target is not a git repository: $TARGET_DIR" >&2
  exit 1
fi

VERSION="$(cd "$SOURCE_DIR" && version_from_pyproject)"
TAG="v${VERSION}"

if [[ -z "$COMMIT_MESSAGE" ]]; then
  COMMIT_MESSAGE="Release ${TAG}"
fi

if [[ -z "$RELEASE_TITLE" ]]; then
  RELEASE_TITLE="${TAG}"
fi

if [[ "$SKIP_RELEASE" -eq 0 ]]; then
  if git -C "$TARGET_DIR" rev-parse -q --verify "refs/tags/${TAG}" >/dev/null 2>&1; then
    echo "Tag already exists in target repo: ${TAG}" >&2
    exit 1
  fi
fi

RSYNC_ARGS=(
  -a
  --delete
  --exclude=.git/
  --exclude=.venv/
  --exclude=.mypy_cache/
  --exclude=.pytest_cache/
  --exclude=.ruff_cache/
  --exclude=.pre-commit-cache/
  --exclude=.logos_adk/
  --exclude=build/
  --exclude=dist/
  --exclude=web-dashboard/
  --exclude=__pycache__/
  --exclude=.coverage
  --exclude=.coverage.*
  --exclude=coverage.xml
  --exclude=.claude/
  --exclude=.worktrees/
)

echo "Syncing source to public repo: $SOURCE_DIR -> $TARGET_DIR"
run rsync "${RSYNC_ARGS[@]}" "$SOURCE_DIR/" "$TARGET_DIR/"

echo "Removing files that must never ship in the public repo"
run rm -rf \
  "$TARGET_DIR/web-dashboard" \
  "$TARGET_DIR/build" \
  "$TARGET_DIR/dist" \
  "$TARGET_DIR/.logos_adk" \
  "$TARGET_DIR/.venv" \
  "$TARGET_DIR/.mypy_cache" \
  "$TARGET_DIR/.pytest_cache" \
  "$TARGET_DIR/.ruff_cache" \
  "$TARGET_DIR/.pre-commit-cache" \
  "$TARGET_DIR/.claude" \
  "$TARGET_DIR/.worktrees" \
  "$TARGET_DIR/__pycache__" \
  "$TARGET_DIR/.coverage" \
  "$TARGET_DIR/coverage.xml"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  require_cmd python3
  echo "Building package in public repo"
  run_in_target python3 -m build --sdist --wheel --no-isolation
fi

echo "Staging public repo changes"
run_in_target git add -A

if git -C "$TARGET_DIR" diff --cached --quiet; then
  echo "No staged content changes after sync"
else
  echo "Creating commit: $COMMIT_MESSAGE"
  run_in_target git commit -m "$COMMIT_MESSAGE"
fi

if git -C "$TARGET_DIR" remote get-url "$REMOTE" >/dev/null 2>&1; then
  :
elif [[ -n "$GITHUB_REPO" ]]; then
  echo "Creating GitHub repo and remote: $GITHUB_REPO"
  run_in_target gh repo create "$GITHUB_REPO" --public --source=. --remote="$REMOTE" --push
else
  echo "Remote '$REMOTE' is not configured in $TARGET_DIR" >&2
  echo "Pass --github-repo OWNER/REPO to create it automatically, or add the remote first." >&2
  exit 1
fi

REPO_SLUG="$GITHUB_REPO"
if [[ -z "$REPO_SLUG" ]]; then
  REPO_SLUG="$(parse_repo_from_remote || true)"
fi

if [[ "$SKIP_PUSH" -eq 0 ]]; then
  echo "Pushing branch to ${REMOTE}/${BRANCH}"
  run_in_target git push "$REMOTE" "$BRANCH"
fi

if [[ "$SKIP_RELEASE" -eq 0 ]]; then
  if [[ "$SKIP_PUSH" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
    if git -C "$TARGET_DIR" ls-remote --tags "$REMOTE" "refs/tags/${TAG}" | grep -q .; then
      echo "Remote tag already exists: ${TAG}" >&2
      exit 1
    fi
  fi

  echo "Creating annotated tag: $TAG"
  run_in_target git tag -a "$TAG" -m "$TAG"

  if [[ "$SKIP_PUSH" -eq 0 ]]; then
    echo "Pushing tag: $TAG"
    run_in_target git push "$REMOTE" "$TAG"
  fi

  if [[ -z "$REPO_SLUG" ]]; then
    echo "Could not determine GitHub repo slug from remote '$REMOTE'" >&2
    echo "Pass --github-repo OWNER/REPO or configure a GitHub remote URL." >&2
    exit 1
  fi

  echo "Creating GitHub Release: $TAG"
  run_in_target gh release create "$TAG" \
    --repo "$REPO_SLUG" \
    --title "$RELEASE_TITLE" \
    --generate-notes \
    --verify-tag

  if [[ "$WATCH_PYPI" -eq 1 ]]; then
    echo "Waiting for publish-pypi workflow to appear"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "+ gh run list --repo $REPO_SLUG --workflow publish-pypi.yml --limit 1"
    else
      for _ in $(seq 1 30); do
        RUN_ID="$(gh run list --repo "$REPO_SLUG" --workflow publish-pypi.yml --limit 1 --json databaseId --jq '.[0].databaseId' 2>/dev/null || true)"
        if [[ -n "$RUN_ID" && "$RUN_ID" != "null" ]]; then
          gh run watch "$RUN_ID" --repo "$REPO_SLUG"
          break
        fi
        sleep 2
      done
    fi
  fi
fi

echo "Done."
echo "Version: $VERSION"
echo "Public repo: $TARGET_DIR"
if [[ -n "$REPO_SLUG" ]]; then
  echo "GitHub repo: $REPO_SLUG"
fi
