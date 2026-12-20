"""거리 기준 재판정 민감도: 생활권 정의를 바꿔도 분류가 유지되는가 → outputs/catchment/sensitivity_<장비>.csv

03_catchment_check.py 와 같은 자료·기대치(M1_수요)·검정으로, 공급 쪽 생활권만 세 가지로 바꿔 비교
- 기본(30km)            : 03과 같음 (30km 안 동일 가중)
- 거리감쇠(가우시안 30km) : 가까울수록 가중치 큼 (E2SFCA) → 멀리 있는 인구에 몫이 덜 나뉨
- 등급별(상급종합 100km)  : 상급종합병원 장비는 100km 광역 생활권, 나머지는 30km
(세 방식 모두 비연륙 섬 규칙 적용: src/islands.py)
실행: python src/03b_catchment_sensitivity.py   (03 실행 후)
"""
import importlib.util, numpy as np, pandas as pd, zipfile, geopandas as gpd, warnings
from scipy.spatial import cKDTree
warnings.filterwarnings('ignore')
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
spec=importlib.util.spec_from_file_location('c3','src/03_catchment_check.py'); c3=importlib.util.module_from_spec(spec); spec.loader.exec_module(c3)
bm=c3.load_master_module(); base=bm.load_fiscal(); names=base.groupby('시도')['시군구'].apply(set).to_dict()
rep=[]; g=c3.load_dong_population(rep); g['시도']=g['sidonm'].map(bm.SIDO_SHORT)
def match(s,n):
    c=names.get(s,set())
    if n in c: return n
    for x in c:
        if x.endswith('시') and n.startswith(x) and n!=x: return x
g['시군구']=[match(s,n) for s,n in zip(g['시도'],g['sggnm'])]; g['지역명']=(g['시도']+' '+g['시군구']).where(g['시군구'].notna())
h=pd.read_excel(c3.F_HOSP,dtype=str,usecols=['암호화요양기호','종별코드명','좌표(X)','좌표(Y)'])
sup=c3.load_supply(rep)
parts,ic=c3.islands.landmass(g)
gc=c3.islands.comp_of_points(parts,g['mx'],g['my']); g['mass']=np.where(np.isin(gc,list(ic)),gc,-1)
for _s in sup.values():
    sc=c3.islands.comp_of_points(parts,_s['mx'],_s['my']); _s['mass']=np.where(np.isin(sc,list(ic)),sc,-1)
pk=g['mass'].to_numpy()
coef=pd.read_csv('outputs/expected_model/coefficients.csv',encoding='utf-8-sig')
pop_xy=np.c_[g['mx'],g['my']]; pop=g['인구'].to_numpy(); tp=cKDTree(pop_xy)
def gauss(d,d0): w=(np.exp(-0.5*(d/d0)**2)-np.exp(-0.5))/(1-np.exp(-0.5)); return np.where(d<=d0,w,0)
def e2sfca(s, d0_arr, decay):
    sx=np.c_[s['mx'],s['my']]; acc=np.zeros(len(g)); sk=s['mass'].to_numpy()
    for j in range(len(s)):
        d0=d0_arr[j]; ix=[i for i in tp.query_ball_point(sx[j], d0*1000) if pk[i]==sk[j]]  # 비연륙 섬 규칙
        if not ix: continue
        d=np.hypot(*(pop_xy[ix]-sx[j]).T)/1000
        w=gauss(d,d0) if decay else np.ones(len(ix))
        dem=(pop[ix]*w).sum()
        if dem<=0: continue
        acc[ix]+= s['장비'].iloc[j]/dem*w
    return acc
out={}
for label in ['CT','MRI','유방촬영']:
    s=sup[label].merge(h[['암호화요양기호','종별코드명']],on='암호화요양기호',how='left').reset_index(drop=True)
    res=pd.read_csv(f'outputs/catchment/catchment_{label}.csv',encoding='utf-8-sig')
    alpha=float(coef[(coef['장비']==label)&(coef['사양']=='M1_수요')&(coef['변수']=='[alpha]')]['계수'].iloc[0])
    variants={'기본(30km)':(np.full(len(s),30.0),False),
              '거리감쇠(가우시안 30km)':(np.full(len(s),30.0),True),
              '등급별(상급종합 100km)':(np.where(s['종별코드명']=='상급종합',100.0,30.0),False)}
    for v,(d0,dec) in variants.items():
        acc=e2sfca(s,d0,dec); val=g.assign(v=pop*acc).groupby('지역명')['v'].sum()
        x=res['지역명'].map(val).fillna(0).values
        pl,ph=c3.nb_tail_probs(np.round(x),res['기대'].values,alpha)
        res[f'판정|{v}']=c3.classify(pl,ph); res[f'대수|{v}']=x.round(1)
        res[f'분류|{v}']=[c3.categorize(a,b) for a,b in zip(res['행정_판정'],res[f'판정|{v}'])]
    out[label]=res
    print('=====',label, '상급종합 장비', s.loc[s['종별코드명']=='상급종합','장비'].sum(), '/', s['장비'].sum())
    for v in variants: print(v, res[f'분류|{v}'].value_counts().to_dict())
    keep=res[[f'분류|{v}' for v in variants]].nunique(axis=1)
    show=res[(res['분류']!='변화 없음 (적정)')|(res[[f'분류|{v}' for v in variants]]!='변화 없음 (적정)').any(axis=1)]
    print(show[['지역명','행정_판정']+[f'분류|{v}' for v in variants]].sort_values(f'분류|기본(30km)').to_string(index=False))
    res.to_csv(f'outputs/catchment/sensitivity_{label}.csv',index=False,encoding='utf-8-sig')
