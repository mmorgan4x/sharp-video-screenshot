#!/bin/sh
# Publish web/ to GitHub Pages (gh-pages branch = contents of web/).
set -e
cd "$(dirname "$0")"
git subtree split --prefix web -b gh-pages-tmp >/dev/null
git push -f origin gh-pages-tmp:gh-pages
git branch -D gh-pages-tmp >/dev/null
gh api -X POST repos/mmorgan4x/sharp-video-screenshot/pages/builds --jq .status >/dev/null 2>&1 || true   # legacy Pages may not rebuild on force-push
echo "deployed: https://mmorgan4x.github.io/sharp-video-screenshot/"
