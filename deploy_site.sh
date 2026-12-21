#!/usr/bin/env bash
# Publish app/ to the public site repo (Saiprakash3-ai/carefund). Source stays in the private carefund-src repo.
# Usage: bash deploy_site.sh "commit message"
set -euo pipefail
cd "$(dirname "$0")"
node tests/parity.test.js                       # never ship a model the browser can't reproduce
rsync -a --delete --exclude .git --exclude .github --exclude README.md app/ site_repo/ 2>/dev/null || {
  find site_repo -mindepth 1 -maxdepth 1 ! -name .git ! -name .github ! -name README.md -exec rm -rf {} +
  cp -r app/. site_repo/
}
cd site_repo
git add -A
git diff --cached --quiet && { echo "site unchanged"; exit 0; }
git commit -q -m "${1:-Update CareFund site}"
git push -q origin main
echo "site pushed"
