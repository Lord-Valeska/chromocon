#!/usr/bin/env bash
set -euo pipefail
umask 077
unset GH_DEBUG PYTHONPATH PYTHONHOME GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE GIT_COMMON_DIR
export GIT_OPTIONAL_LOCKS=0
HERE=$(cd "$(dirname "$0")" && pwd -P)
MAIN=95682e82ab669b35b3ce7dcbc0f92258bb8667b1
ROOT=/data/projects/VirtualGenome/chromocon
URL=https://github.com/Lord-Valeska/chromocon.git
SSH=git@github.com:Lord-Valeska/chromocon.git
BRANCH=migration/brev-m1
[[ $# == 1 && ( $1 == inspect || $1 == push || $1 == pull ) ]]
cd "$HERE"
TOP=$(git rev-parse --show-toplevel)
[[ "$TOP/transfer/M1" == "$HERE" && "$TOP" != "$ROOT" && "$TOP" != "$ROOT/"* ]]
[[ $(git branch --show-current) == "$BRANCH" ]]
[[ $(git remote get-url origin) == "$URL" || $(git remote get-url origin) == "$SSH" ]]
[[ -z $(git status --porcelain) ]]
if [[ $1 == pull ]]; then [[ -f READY.json ]]; else [[ ! -e READY.json ]]; fi
PY=/data/envs/r6ga/bin/python
if [[ ! -x "$PY" ]]; then PY=$(command -v python3); fi
"$PY" -I -c 'import sys;assert sys.version_info >= (3,11)'
sha256sum --quiet -c SHA256SUMS.txt
W="${TOP}.m1-work"
if [[ ! -e "$W" ]]; then mkdir -m 700 "$W"; fi
[[ -O "$W" && ! -L "$W" && $(stat -c %a "$W") == 700 ]]
echo "M1_WORK=$W"
cd "$W"
exec 9>"$W/m1.lock"
flock -n 9
REV=156f7ab840db666a00699471e07c082f1f3e5cb0
if [[ ! -f H6E_Coding_Execution_R3.zip || ! -f H6E_Coding_Return_R3.zip ]]; then
  if ! git -C "$TOP" cat-file -e "$REV^{commit}" 2>/dev/null; then
    git -C "$TOP" fetch -q --no-tags --depth=1 "$URL" "$REV" ||
      git -C "$TOP" fetch -q --no-tags "$SSH" refs/heads/transfer/research-state
  fi
  for k in Execution Return; do
    f=H6E_Coding_${k}_R3.zip
    if [[ ! -f "$f" ]]; then
      tmp=$(mktemp "$W/incoming.XXXXXXXX")
      git -C "$TOP" show "$REV:transfer/H6E/$f" > "$tmp"
      if [[ $k == Execution ]]; then h=234026d84de4511f85581d9c4cb59e8bc95c2ea5eb04ccf68cd3f29dab16e8a3; else h=06c1e5390ab3b2d2229760143570a4d70de05d9dc52e732c9be41f20a3666283; fi
      echo "$h  $tmp" | sha256sum -c -
      mv -n "$tmp" "$f"
    fi
  done
fi
if [[ $1 != pull ]]; then
  [[ $(git -C "$ROOT" rev-parse HEAD) == "$MAIN" ]]
  "$PY" -B -s "$HERE/transfer.py" inspect
  if [[ $1 == inspect ]]; then exit 0; fi
fi
if ! gh api --hostname github.com repos/Lord-Valeska/chromocon --jq '.permissions.push' | grep -qx true; then
  echo 'M1_DRAFT_AUTH_REQUIRED (authorized operator only, no secrets in chat)' >&2
  exit 3
fi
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
if [[ $1 == push ]]; then
  "$PY" -B -s "$HERE/transfer.py" push
  cd "$HERE"
  [[ -z $(git status --porcelain) ]]
  cp -n "$W/verified.json" READY.json
  cmp READY.json "$W/verified.json"
  git add -f -- READY.json
  git commit -m 'Record M1 remote restore verification for Brev handoff' --only -- READY.json
  git push "$SSH" "HEAD:refs/heads/$BRANCH"
  git fetch -q "$SSH" "refs/heads/$BRANCH"
  [[ $(git rev-parse FETCH_HEAD) == $(git rev-parse HEAD) ]]
  git show FETCH_HEAD:transfer/M1/READY.json | cmp - "$W/verified.json"
  echo "M1_REMOTE_VERIFIED $(git rev-parse HEAD) $(sha256sum READY.json | cut -d' ' -f1)"
else
  read -r rid digest < <("$PY" -I -c 'import json,sys; x=json.load(open(sys.argv[1]));print(int(x["release"]),x["ready_sha256"])' "$HERE/READY.json")
  "$PY" -B -s "$HERE/transfer.py" pull "$rid" "$digest"
fi
