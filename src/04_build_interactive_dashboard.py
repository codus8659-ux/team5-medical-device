"""인터랙티브 대시보드 → outputs/expected_model/dashboard_interactive.html

입력 (02 모델 결과를 그대로 사용, 모델을 다시 돌리지 않음)
- outputs/expected_model/residuals_<장비>.csv
- outputs/expected_model/model_comparison.csv, coefficients.csv
- pdata/geo/sigungu_226.geojson (src/01b_build_boundary.py 결과)
- src/templates/interactive_dashboard.html (화면 틀)

틀의 /*__DATA__*/ 자리에 위 파일 내용을 그대로 넣어 파일 하나짜리 HTML을 만든다.
외부 스크립트·지도 타일이 없어 인터넷 없이도 열린다 (더블클릭으로 바로 열기 가능).
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "outputs", "expected_model")
TEMPLATE = os.path.join(ROOT, "src", "templates", "interactive_dashboard.html")
GEO_FILE = os.path.join(ROOT, "pdata", "geo", "sigungu_226.geojson")
TARGETS = ["CT", "MRI", "유방촬영"]  # 02_expected_equipment_model.py 의 TARGETS 순서
OUT = os.path.join(OUT_DIR, "dashboard_interactive.html")


def read(path):
    with open(path, encoding="utf-8-sig") as fh:
        return fh.read()


def js(text):
    # </script> 로 스크립트가 끊기지 않도록 이스케이프
    return json.dumps(text, ensure_ascii=False).replace("</", "<\\/")


def main():
    res = ",".join(
        f"{js(t)}:{js(read(os.path.join(OUT_DIR, f'residuals_{t}.csv')))}"
        for t in TARGETS if os.path.exists(os.path.join(OUT_DIR, f"residuals_{t}.csv"))
    )
    geo = read(GEO_FILE).replace("</", "<\\/")
    data = (
        "const RAW = {"
        f"res:{{{res}}},"
        f"comp:{js(read(os.path.join(OUT_DIR, 'model_comparison.csv')))},"
        f"coef:{js(read(os.path.join(OUT_DIR, 'coefficients.csv')))},"
        f"geo:{geo}"
        "};"
    )
    html = read(TEMPLATE)
    assert "/*__DATA__*/" in html, "템플릿에 /*__DATA__*/ 자리가 없습니다"
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html.replace("/*__DATA__*/", data, 1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
