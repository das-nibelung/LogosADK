#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${HOME}/logos-adk-public"
BRANCH="main"
REMOTE="origin"
GITHUB_REPO=""
COMMIT_MESSAGE=""
SKIP_BUILD=0
SKIP_PUSH=0
DRY_RUN=0
DRAFT_RELEASE_TAG=""
DRAFT_RELEASE_TITLE=""

usage() {
  cat <<'EOF'
Usage: scripts/release_github_only.sh [options]

Sync the current workspace into the public repo, validate the package build,
commit changes there, and push the branch to GitHub. By default this script
does not create a GitHub Release and does not touch PyPI.

Options:
  --target DIR             Public repo path. Default: $HOME/logos-adk-public
  --branch NAME            Branch to push. Default: main
  --remote NAME            Git remote name. Default: origin
  --github-repo OWNER/REPO Create the GitHub repo with gh if REMOTE is missing
  --commit-message MSG     Commit message. Default: "Update public GitHub snapshot"
  --skip-build             Skip python -m build validation in public repo
  --skip-push              Do not push the branch
  --draft-release TAG      Create a draft GitHub Release for TAG after push
  --release-title TITLE    Draft release title. Default: TAG
  --dry-run                Print actions without changing anything
  -h, --help               Show this help

Examples:
  scripts/release_github_only.sh
  scripts/release_github_only.sh --draft-release v0.3.1-docs
  scripts/release_github_only.sh --github-repo das-nibelung/LogosADK --dry-run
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
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --skip-push)
      SKIP_PUSH=1
      shift
      ;;
    --draft-release)
      DRAFT_RELEASE_TAG="$2"
      shift 2
      ;;
    --release-title)
      DRAFT_RELEASE_TITLE="$2"
      shift 2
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

if [[ -n "$GITHUB_REPO" || -n "$DRAFT_RELEASE_TAG" ]]; then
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

if [[ -z "$COMMIT_MESSAGE" ]]; then
  COMMIT_MESSAGE="Update public GitHub snapshot"
fi

if [[ -n "$DRAFT_RELEASE_TAG" && -z "$DRAFT_RELEASE_TITLE" ]]; then
  DRAFT_RELEASE_TITLE="$DRAFT_RELEASE_TAG"
fi

if [[ -n "$DRAFT_RELEASE_TAG" ]]; then
  if git -C "$TARGET_DIR" rev-parse -q --verify "refs/tags/${DRAFT_RELEASE_TAG}" >/dev/null 2>&1; then
    echo "Tag already exists in target repo: ${DRAFT_RELEASE_TAG}" >&2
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

if [[ -n "$DRAFT_RELEASE_TAG" ]]; then
  if [[ "$SKIP_PUSH" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
    if git -C "$TARGET_DIR" ls-remote --tags "$REMOTE" "refs/tags/${DRAFT_RELEASE_TAG}" | grep -q .; then
      echo "Remote tag already exists: ${DRAFT_RELEASE_TAG}" >&2
      exit 1
    fi
  fi

  echo "Creating annotated tag: $DRAFT_RELEASE_TAG"
  run_in_target git tag -a "$DRAFT_RELEASE_TAG" -m "$DRAFT_RELEASE_TAG"

  if [[ "$SKIP_PUSH" -eq 0 ]]; then
    echo "Pushing tag: $DRAFT_RELEASE_TAG"
    run_in_target git push "$REMOTE" "$DRAFT_RELEASE_TAG"
  fi

  if [[ -z "$REPO_SLUG" ]]; then
    echo "Could not determine GitHub repo slug from remote '$REMOTE'" >&2
    echo "Pass --github-repo OWNER/REPO or configure a GitHub remote URL." >&2
    exit 1
  fi

  echo "Creating draft GitHub Release: $DRAFT_RELEASE_TAG"
  run_in_target gh release create "$DRAFT_RELEASE_TAG" \
    --repo "$REPO_SLUG" \
    --title "$DRAFT_RELEASE_TITLE" \
    --generate-notes \
    --verify-tag \
    --draft
fi

echo "Done."
echo "Public repo: $TARGET_DIR"
if [[ -n "$REPO_SLUG" ]]; then
  echo "GitHub repo: $REPO_SLUG"
fi
