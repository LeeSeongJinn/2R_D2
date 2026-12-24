#!/usr/bin/env bash
# 팀 데이터를 DB PC의 MinIO(버킷 datasets)에 올리고 받는다. 규칙은 docs/DATA.md
#   tools/data_put.sh put <폴더나 파일> <저장 위치>     예: put data/vla/20261223_192018 act/tissue_pull/raw
#   tools/data_put.sh get <저장 위치/파일> [받을 폴더]
#   tools/data_put.sh ls [앞부분]
# 비밀번호: 환경변수 MINIO_ROOT_PASSWORD 또는 저장소 .env (관리자 계정 하나를 같이 쓴다). 폴더는 <이름>.tar 하나로 묶는다.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
val() { [ -f "$root/.env" ] && sed -n "s/^$1=//p" "$root/.env" | tail -1 || true; }
url="${MINIO_URL:-http://192.168.1.5:9000}"
user="${MINIO_ROOT_USER:-$(val MINIO_ROOT_USER)}"; user="${user:-bedside}"
pass="${MINIO_ROOT_PASSWORD:-$(val MINIO_ROOT_PASSWORD)}"
die() { echo "$*" >&2; exit 1; }
[ -n "$pass" ] || die ".env에 MINIO_ROOT_PASSWORD=... 를 적으세요 (담당자에게 받기)"
# 비밀번호가 프로세스 목록에 보이지 않게 표준입력으로 넘긴다
s3() { printf 'user = "%s:%s"\n' "$user" "$pass" | curl -sS -K - --aws-sigv4 "aws:amz:us-east-1:s3" "$@"; }
check() { [[ "$1" =~ ^[A-Za-z0-9._/-]+$ && "$1" != *..* ]] || die "이름은 영문, 숫자, . _ - / 만 쓰세요: $1"; }

case "${1:-}" in
  put)
    [ $# -eq 3 ] || die "사용: put <폴더나 파일> <저장 위치>"
    src="${2%/}"; dest="${3%/}"; [ -e "$src" ] || die "없음: $src"
    name="$(basename "$src")"; tmp=""
    if [ -d "$src" ]; then
      tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
      tar -C "$(dirname "$src")" -cf "$tmp/$name.tar" "$name"; src="$tmp/$name.tar"; name="$name.tar"
    fi
    key="$dest/$name"; check "$key"
    code="$(s3 -o /dev/null -w '%{http_code}' -I "$url/datasets/$key")"
    [ "$code" = 404 ] || { [ "$code" = 200 ] && die "이미 있어요. 다른 버전 폴더에 올리세요: $key"; die "확인 실패 (HTTP $code)"; }
    code="$(s3 -o /dev/null -w '%{http_code}' -T "$src" "$url/datasets/$key")"
    [ "$code" = 200 ] || die "올리기 실패 (HTTP $code)"
    echo "올림: datasets/$key ($(du -h "$src" | cut -f1))" ;;
  get)
    [ $# -ge 2 ] || die "사용: get <저장 위치/파일> [받을 폴더]"
    check "$2"; out="${3:-.}"; mkdir -p "$out"; file="$out/$(basename "$2")"
    [ ! -e "$file" ] || die "이미 있어요: $file"
    code="$(s3 -o "$file.part" -w '%{http_code}' "$url/datasets/$2")"
    [ "$code" = 200 ] || { rm -f "$file.part"; die "받기 실패 (HTTP $code)"; }
    mv "$file.part" "$file"; echo "받음: $file" ;;
  ls)
    [ -z "${2:-}" ] || check "$2"
    s3 -f "$url/datasets?list-type=2&prefix=${2:-}" | grep -o '<Key>[^<]*</Key>' | sed 's/<[^>]*>//g' || true ;;
  *) die "사용: put | get | ls" ;;
esac
