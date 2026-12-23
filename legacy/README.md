# legacy — 이전 구조의 코드

새 구조로 옮기기 전까지 둔다. 실행은 이 폴더 안에서 한다.

    cd legacy
    env -u PYTHONPATH ../venvs/bedside/bin/python -m pytest -q tests
    ../venvs/bedside/bin/python -m leash_arm.run --mock --scenario all
