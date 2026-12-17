#!/bin/sh
# Publish web/ to GitHub Pages (gh-pages branch = contents of web/).
set -e
cd "$(dirname "$0")"
git subtree split --prefix web -b gh-pages-tmp >/dev/null
git push -f origin gh-pages-tmp:gh-pages
git branch -D gh-pages-tmp >/dev/null
echo "deployed: https://mmorgan4x.github.io/sharp-video-screenshot/"
