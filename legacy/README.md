> **없앨 예정인 코드입니다. 여기에 새 작업을 하지 마세요.** 새 작업은 새 구조에서 합니다 (../CLAUDE.md "legacy 규칙", ../docs/INTEGRATION.md). 안전 문제 수정만 예외입니다.

# legacy — 이전 구조의 코드

새 구조로 옮기기 전까지 둔다. 실행은 이 폴더 안에서 한다.

    cd legacy
    env -u PYTHONPATH ../venvs/bedside/bin/python -m pytest -q tests
    ../venvs/bedside/bin/python -m leash_arm.run --mock --scenario all
