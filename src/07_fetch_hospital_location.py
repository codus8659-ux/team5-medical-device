"""장비 보유 기관의 위치(좌표)·주소·전화번호 받기 (공공데이터포털 API) → pdata/기관위치_주소.csv

API: 건강보험심사평가원_병원정보서비스 (hospInfoServicev2 / getHospBasisList)
방법: 기관 하나씩 조회하지 않고, 종별(의원·병원 등)로 전체 목록을 페이지 단위로 받은 뒤
      '암호화된 요양기호'로 장비 보유 기관(CT·MRI·유방촬영)과 연결. 호출 수가 훨씬 적음.
인증키: 프로젝트 폴더의 .env (DATA_GO_KR_KEY=본인 인증키). .env는 git에 올라가지 않음.

- 페이지별 응답을 pdata/api_cache/getHospBasisList/ 에 저장 → 끊겨도 다시 실행하면 이어서 받음
- 서버 일시 오류(resultCode 99, 시간 초과)는 자동 재시도
실행: .venv\\Scripts\\python.exe src/07_fetch_hospital_location.py
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "pdata", "건강보험심사평가원_의료장비 상세 현황_20251231.zip")
CACHE = os.path.join(ROOT, "pdata", "api_cache", "getHospBasisList")
OUT = os.path.join(ROOT, "pdata", "기관위치_주소.csv")
URL = "https://apis.data.go.kr/B551182/hospInfoServicev2/getHospBasisList"
EQUIP_CODES = ["B108", "B301", "B105"]
# 종별코드: 상급종합·종합병원·병원·요양병원·정신병원·의원·치과병원·보건의료원·한방병원
# (치과의원·한의원·보건소 등은 CT·MRI·유방촬영 보유 기관이 없어 제외)
CL_CODES = ["01", "11", "21", "28", "29", "31", "41", "75", "92"]
ROWS = 500
RETRIES = 8


def load_key():
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        sys.exit(".env 파일이 없습니다. .env.example을 복사해 .env를 만들고 DATA_GO_KR_KEY=인증키 를 넣으세요.")
    m = re.search(r"^\s*DATA_GO_KR_KEY\s*=\s*(.*?)\s*$", open(path, encoding="utf-8-sig").read(), re.M)
    key = m.group(1).strip("\"'") if m else ""
    if not key or "여기에" in key:
        sys.exit(".env 의 DATA_GO_KR_KEY 에 인증키를 넣어 주세요.")
    return key


def get_page(key, cl, page):
    """(items, totalCount) 반환. 캐시 있으면 그대로 사용. 실패 시 None."""
    path = os.path.join(CACHE, f"cl{cl}_p{page:04d}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        return c["items"], c["total"]
    url = URL + "?" + urllib.parse.urlencode({"serviceKey": key, "_type": "json", "clCd": cl,
                                              "numOfRows": ROWS, "pageNo": page})
    for i in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                j = json.loads(r.read().decode("utf-8"))
            h = j["response"]["header"]
            code = str(h["resultCode"]).zfill(2)
            if code == "00":
                body = j["response"]["body"]
                items = (body.get("items") or {})
                items = items.get("item", []) if isinstance(items, dict) else []
                items = items if isinstance(items, list) else [items]
                total = int(body.get("totalCount") or 0)
                keep = [{k: it.get(k) for k in ["ykiho", "yadmNm", "clCdNm", "addr", "telno", "XPos", "YPos"]}
                        for it in items]
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"items": keep, "total": total}, f, ensure_ascii=False)
                return keep, total
            if code in ("30", "31", "32", "33"):
                raise RuntimeError(f"인증키 오류(resultCode {code}): {h.get('resultMsg')}")
            if code == "22":
                raise RuntimeError("일일 요청 한도를 초과했습니다. 내일 다시 실행하면 이어서 받습니다.")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(min(60, 5 * (i + 1)))
    return None


def targets():
    with zipfile.ZipFile(ZIP) as z:
        name = [i.filename for i in z.infolist() if i.filename.lower().endswith(".csv")][0]
        d = pd.read_csv(z.open(name), encoding="cp949", dtype=str,
                        usecols=["암호화된 요양기호", "요양기관명", "요양종별", "장비대분류코드"])
    d = d[d["장비대분류코드"].isin(EQUIP_CODES)]
    return d.drop_duplicates("암호화된 요양기호")[["암호화된 요양기호", "요양기관명", "요양종별"]]


def main():
    key = load_key()
    os.makedirs(CACHE, exist_ok=True)
    allrows, failed = [], []
    try:
        for cl in CL_CODES:
            first = get_page(key, cl, 1)
            if first is None:
                failed.append(f"{cl}-1")
                print(f"  종별 {cl}: 첫 페이지 실패 (다시 실행하면 이어서 받음)", flush=True)
                continue
            items, total = first
            pages = max(1, -(-total // ROWS))
            allrows += items
            for p in range(2, pages + 1):
                res = get_page(key, cl, p)
                if res is None:
                    failed.append(f"{cl}-{p}")
                else:
                    allrows += res[0]
            print(f"  종별 {cl}: {total}곳 · {pages}페이지 (누적 실패 {len(failed)})", flush=True)
    except RuntimeError as e:
        print("중단:", e)

    t = targets()
    loc = pd.DataFrame(allrows).drop_duplicates("ykiho") if allrows else pd.DataFrame(columns=["ykiho"])
    out = t.merge(loc.rename(columns={"ykiho": "암호화된 요양기호"}), how="inner", on="암호화된 요양기호")
    out = out.rename(columns={"addr": "주소", "telno": "전화번호", "XPos": "경도", "YPos": "위도"})
    out = out[["암호화된 요양기호", "요양기관명", "요양종별", "주소", "전화번호", "경도", "위도"]]
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장 → {OUT}: 장비 보유 기관 {len(t)}곳 중 {len(out)}곳 위치 확인"
          + (f". 실패 페이지 {len(failed)}개는 다시 실행하면 이어서 받습니다." if failed else ""))


if __name__ == "__main__":
    main()
