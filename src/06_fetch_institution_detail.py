"""장비 보유 기관 상세정보 받기 (공공데이터포털 API) → pdata/기관상세_응급실_진료시간.csv

API: 건강보험심사평가원_의료기관별상세정보서비스 (MadmDtlInfoService2.8 / getDtlInfo2.8)
대상: CT·MRI·유방촬영 중 하나라도 보유한 기관 (심평원 의료장비 상세 현황의 암호화된 요양기호)
인증키: 프로젝트 폴더의 .env 파일 (DATA_GO_KR_KEY=본인 인증키). .env는 git에 올라가지 않음.

- 기관별 응답을 pdata/api_cache/ 에 저장 → 중간에 끊겨도 다시 실행하면 이어서 받음
- 서버 일시 오류(resultCode 99, 시간 초과)는 자동 재시도. 그래도 실패한 기관은 다음 실행 때 다시 시도
실행: .venv\\Scripts\\python.exe src/06_fetch_institution_detail.py
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "pdata", "건강보험심사평가원_의료장비 상세 현황_20251231.zip")
CACHE = os.path.join(ROOT, "pdata", "api_cache", "getDtlInfo2.8")
OUT = os.path.join(ROOT, "pdata", "기관상세_응급실_진료시간.csv")
URL = "https://apis.data.go.kr/B551182/MadmDtlInfoService2.8/getDtlInfo2.8"
EQUIP_CODES = ["B108", "B301", "B105"]   # CT, MRI, 유방촬영
WORKERS = 4
RETRIES = 4


def load_key():
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        sys.exit(".env 파일이 없습니다. .env.example을 복사해 .env를 만들고 DATA_GO_KR_KEY=인증키 를 넣으세요.")
    m = re.search(r"^\s*DATA_GO_KR_KEY\s*=\s*(.*?)\s*$", open(path, encoding="utf-8-sig").read(), re.M)
    key = m.group(1).strip("\"'") if m else ""
    if not key or "여기에" in key:
        sys.exit(".env 의 DATA_GO_KR_KEY 에 인증키를 넣어 주세요.")
    return key


def targets():
    with zipfile.ZipFile(ZIP) as z:
        name = [i.filename for i in z.infolist() if i.filename.lower().endswith(".csv")][0]
        d = pd.read_csv(z.open(name), encoding="cp949", dtype=str,
                        usecols=["암호화된 요양기호", "요양기관명", "요양종별", "장비대분류코드"])
    d = d[d["장비대분류코드"].isin(EQUIP_CODES)]
    d = d.drop_duplicates("암호화된 요양기호")[["암호화된 요양기호", "요양기관명", "요양종별"]]
    # 응급실이 있을 가능성이 큰 병원급을 먼저 받고 의원은 나중에 (서버가 느릴 때 쓸모 있는 정보부터)
    return d.assign(o=(d["요양종별"] == "의원").astype(int)).sort_values("o", kind="stable").drop(columns="o")


def cache_path(ykiho):
    return os.path.join(CACHE, hashlib.md5(ykiho.encode()).hexdigest() + ".json")


def fetch(key, ykiho):
    """성공하면 item(dict, 정보 없으면 {}) 반환, 실패하면 None."""
    url = URL + "?" + urllib.parse.urlencode({"serviceKey": key, "ykiho": ykiho, "_type": "json"})
    for i in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                j = json.loads(r.read().decode("utf-8"))
            code = str(j["response"]["header"]["resultCode"])
            if code == "00":
                body = j["response"].get("body") or {}
                items = (body.get("items") or {})
                item = items.get("item", {}) if isinstance(items, dict) else {}
                return item[0] if isinstance(item, list) else (item or {})
            if code in ("30", "31", "32", "33"):   # 키 오류: 재시도 의미 없음
                raise RuntimeError(f"인증키 오류(resultCode {code}): {j['response']['header'].get('resultMsg')}")
            if code == "22":
                raise RuntimeError("일일 요청 한도를 초과했습니다. 내일 다시 실행하면 이어서 받습니다.")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(2 * (i + 1))
    return None


def hhmm(v):
    s = str(v or "").strip()
    if not s or s == "None":
        return ""
    s = s.zfill(4)
    return f"{s[:2]}:{s[2:]}"


def summarize(item):
    def hours(day):
        a, b = hhmm(item.get(f"trmt{day}Start")), hhmm(item.get(f"trmt{day}End"))
        return f"{a}~{b}" if a and b else ""
    ends = [str(item.get(f"trmt{d}End") or "") for d in ["Mon", "Tue", "Wed", "Thu", "Fri"]]
    late = any(e.isdigit() and int(e) >= 2000 for e in ends)
    return {
        "응급실_주간": item.get("emyDayYn", ""), "응급실_야간": item.get("emyNgtYn", ""),
        "진료시간_평일": hours("Mon"), "진료시간_토요일": hours("Sat"),
        "평일야간진료": "Y" if late else "N",
        "일요일휴진": item.get("noTrmtSun", ""), "공휴일휴진": item.get("noTrmtHoli", ""),
        "응급실_주간전화": item.get("emyDayTelNo1", ""),
    }


def main():
    key = load_key()
    os.makedirs(CACHE, exist_ok=True)
    t = targets()
    todo = [y for y in t["암호화된 요양기호"] if not os.path.exists(cache_path(y))]
    print(f"대상 {len(t)}곳 · 이미 받음 {len(t) - len(todo)}곳 · 이번에 받을 곳 {len(todo)}곳")

    ok = fail = 0
    start = time.time()
    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(fetch, key, y): y for y in todo}
            for n, f in enumerate(as_completed(futs), 1):
                y = futs[f]
                item = f.result()
                if item is None:
                    fail += 1
                else:
                    ok += 1
                    with open(cache_path(y), "w", encoding="utf-8") as fp:
                        json.dump(item, fp, ensure_ascii=False)
                if n % 200 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} (성공 {ok}, 실패 {fail}, {time.time() - start:.0f}초)", flush=True)
    except RuntimeError as e:
        print("중단:", e)

    rows = []
    for _, r in t.iterrows():
        p = cache_path(r["암호화된 요양기호"])
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fp:
                rows.append({"암호화된 요양기호": r["암호화된 요양기호"], "요양기관명": r["요양기관명"],
                             "요양종별": r["요양종별"], **summarize(json.load(fp))})
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장 → {OUT} ({len(rows)}/{len(t)}곳). 실패 {fail}곳은 다시 실행하면 이어서 받습니다.")


if __name__ == "__main__":
    main()
