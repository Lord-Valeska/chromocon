#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GH_DEBUG
HERE=$(cd "$(dirname "$0")" && pwd -P)
MAIN=95682e82ab669b35b3ce7dcbc0f92258bb8667b1
ROOT=/data/projects/VirtualGenome/chromocon
URL=https://github.com/Lord-Valeska/chromocon.git
if [[ "$HERE" == "$ROOT/"* ]]; then echo "Use a separate transport checkout" >&2; exit 2; fi
[[ $# == 1 && ( $1 == push || $1 == pull ) ]]
BRANCH=migration/brev-m1
cd "$HERE"
[[ $(git branch --show-current) == "$BRANCH" && $(git remote get-url origin) == "$URL" ]]
[[ -z $(git status --porcelain) ]]
TOP=$(git rev-parse --show-toplevel)
[[ "$TOP/transfer/M1" == "$HERE" && "$TOP" != "$ROOT" ]]
if [[ $1 == push ]]; then
  [[ ! -e READY.json ]]
else
  [[ -f READY.json ]]
fi
PY=/data/envs/r6ga/bin/python
if [[ ! -x "$PY" ]]; then PY=$(command -v python3); fi
"$PY" -I -c 'import sys;assert sys.version_info >= (3,11)'
gh api --hostname github.com repos/Lord-Valeska/chromocon --jq '.permissions.push' | grep -qx true
cd "$HERE"
sha256sum --quiet -c SHA256SUMS.txt
W="${TOP}.m1-work"
if [[ ! -e "$W" ]]; then mkdir -m 700 "$W"; fi
[[ -O "$W" && ! -L "$W" && $(stat -c %a "$W") == 700 ]]
echo "M1_WORK=$W"
cd "$W"
REV=156f7ab840db666a00699471e07c082f1f3e5cb0
for k in Execution Return; do
  f=H6E_Coding_${k}_R3.zip
  if [[ ! -f "$f" ]]; then
    tmp=$(mktemp "$W/incoming.XXXXXXXX")
    gh api --hostname github.com -H 'Accept: application/vnd.github.raw+json' "repos/Lord-Valeska/chromocon/contents/transfer/H6E/$f?ref=$REV" > "$tmp"
    if [[ $k == Execution ]]; then h=234026d84de4511f85581d9c4cb59e8bc95c2ea5eb04ccf68cd3f29dab16e8a3; else h=06c1e5390ab3b2d2229760143570a4d70de05d9dc52e732c9be41f20a3666283; fi
    echo "$h  $tmp" | sha256sum -c -
    mv -n "$tmp" "$f"
  fi
done
if [[ $1 == pull && ! -e "$ROOT/.git" ]]; then
  if [[ ! -e "$ROOT" ]]; then
    git clone -q --branch main --single-branch "$URL" "$ROOT"
  else
    [[ -d "$ROOT" && ! -L "$ROOT" ]]
    [[ -z "$(find "$ROOT" -mindepth 1 -maxdepth 1 ! -name data ! -name prepared -print -quit)" ]]
    git clone -q --branch main --single-branch "$URL" "$W/fresh-main"
    [[ $(git -C "$W/fresh-main" rev-parse HEAD) == "$MAIN" ]]
    [[ ! -e "$W/fresh-main/data" && ! -e "$W/fresh-main/prepared" ]]
    cp -a -n "$W/fresh-main/." "$ROOT/"
  fi
fi
[[ $(git -C "$ROOT" rev-parse HEAD) == "$MAIN" ]]
unset PYTHONPATH PYTHONHOME
exec 9>"$W/m1.lock"
flock -n 9
if [[ $1 == push ]]; then
  "$PY" -B -s "$HERE/transfer.py" push
  cd "$HERE"
  [[ -z $(git status --porcelain) ]]
  cp -n "$W/verified.json" READY.json
  cmp READY.json "$W/verified.json"
  git add -f -- READY.json
  git commit -m 'Record M1 remote restore verification for Brev handoff' --only -- READY.json
  git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin "HEAD:refs/heads/$BRANCH"
  git fetch -q origin "$BRANCH"
  [[ $(git rev-parse FETCH_HEAD) == $(git rev-parse HEAD) ]]
  git show FETCH_HEAD:transfer/M1/READY.json | cmp - "$W/verified.json"
  echo "M1_REMOTE_VERIFIED $(git rev-parse HEAD) $(sha256sum READY.json | cut -d' ' -f1)"
else
  read -r rid digest < <("$PY" -I -c 'import json,sys; x=json.load(open(sys.argv[1]));print(int(x["release"]),x["ready_sha256"])' "$HERE/READY.json")
  "$PY" -B -s "$HERE/transfer.py" pull "$rid" "$digest"
fi
