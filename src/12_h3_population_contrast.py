"""H3 전체 상호작용 모형에서 인구 규모(log) 효과의 유형 간 차이를 직접 검정 (Wald).
사용: python src/12_h3_population_contrast.py [repo_root]  — 결과는 표준출력만, 저장 파일 없음."""
import sys, os, importlib.util
import numpy as np, pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("ht", os.path.join(root, "src", "04_hypothesis_tests.py"))
ht = importlib.util.module_from_spec(spec); spec.loader.exec_module(ht)

df, _ = ht.em.load_data()
base, inter = ht.h3_design(df)
X = pd.concat([base, inter], axis=1)
a, b = "log_인구×지방중소도시형", "log_인구×초고령농어촌형"
rows = []
for label, col in ht.TARGETS.items():
    r = ht.fit_nb(X, df[col].astype(float))
    names = list(r.params.index)
    for name, vec in [("지방중소 vs 대도시", {a: 1}), ("초고령농어촌 vs 대도시", {b: 1}),
                      ("지방중소 vs 초고령농어촌", {a: 1, b: -1})]:
        R = np.zeros(len(names))
        for k, w in vec.items():
            R[names.index(k)] = w
        t = r.t_test(R)
        est = float(np.squeeze(t.effect)); se = float(np.squeeze(t.sd)); p = float(np.squeeze(t.pvalue))
        rows.append([label, ht.family(r), name, round(np.exp(est), 3),
                     round(np.exp(est - 1.96 * se), 3), round(np.exp(est + 1.96 * se), 3), round(p, 4)])
out = pd.DataFrame(rows, columns=["장비", "모형", "비교", "IRR비", "CI하한", "CI상한", "p"])
print(out.to_string(index=False))
