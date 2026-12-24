# MinIO 공개판은 이미지와 실행 파일 배포가 끝났다 (2026-12-24 확인: dl.min.io 410, 이미지 받기 불가).
# 공식 저장소의 마지막 배포 태그를 소스로 만든다. 저장소는 보관 처리되어 보안 수정이 더 나오지 않는다. 유선망에만 연다.
FROM golang:1.24.8 AS build
RUN git clone --depth 1 --branch RELEASE.2025-10-15T17-29-55Z https://github.com/minio/minio /src
WORKDIR /src
RUN CGO_ENABLED=0 go build -trimpath -tags kqueue \
    -ldflags "$(MINIO_RELEASE=RELEASE go run buildscripts/gen-ldflags.go)" -o /minio .

FROM debian:12.12-slim
COPY --from=build /minio /usr/local/bin/minio
ENTRYPOINT ["minio"]
