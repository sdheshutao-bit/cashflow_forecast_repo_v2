# -*- coding: utf-8 -*-
"""C8 终核：四家严格PIT发布可得性（不训练、不bootstrap）。
标签剔除数直接汇总自已归档 pit_walkforward_all.json（与 pit_fixedh A一致）。"""
import sys, json
import numpy as np, pandas as pd
BASE="${CASHFLOW_ROOT}"
sys.path.insert(0,BASE+"/work_r22"); sys.path.insert(0,BASE+"/work_r19"); sys.path.insert(0,BASE+"/work_r21")
import r22_pit_fixedh as M
import r19_infer as R

out={}
for code in M.FIRMS:
    df,X,groups=M.load_firm(code)
    cuts=[o for o in R.ORIG8 if o+3<=int(df["月度序号"].max())]
    asofs={c:M.month_end(df,c) for c in cuts}
    pub=pd.to_datetime(df["_pub"])
    diag=M.firm_diag(df,cuts,asofs,pub)
    fc=[d["frac_cut_label_published"] for d in diag]
    fm=[d["frac_cutminus1_published"] for d in diag]
    lag=[d["latest_visible_month_lag_median"] for d in diag]
    out[code]={"label":M.FIRMS[code]["label"],"cuts":cuts,
        "frac_cut_pub":fc,"frac_cutminus1_pub":fm,"lag_median":lag,
        "cutminus1_mean":round(float(np.mean(fm)),4),
        "cutminus1_range":[min(fm),max(fm)],
        "cut_pub_max":max(fc),"lag_set":sorted(set(lag))}
    print(code,M.FIRMS[code]["label"],
          "cut当月",fc,"cut-1",fm,"lag",lag,
          "mean-1=%.3f"%np.mean(fm),"range",min(fm),max(fm))

# 标签剔除（已归档结果）
w=json.load(open(BASE+"/work_r22/pit_walkforward_all.json"))
drops={}
for code,fv in w["firms"].items():
    dd=fv["h"]["h1"]["pit_locf_k0"]["n_label_drop"]
    nt=fv["h"]["h1"]["pit_locf_k0"]["n_train"]
    before=[a+b for a,b in zip(nt,dd)]
    pct=[round(100*b/a,2) for a,b in zip(before,dd)]
    drops[code]={"drop":dd,"drop_range":[min(dd),max(dd)],
                 "drop_pct_of_pretrain":pct,
                 "pct_range":[min(pct),max(pct)]}
    print("DROP",code,min(dd),max(dd),"占过滤前%",min(pct),max(pct))
out["label_drop"]=drops
json.dump(out,open(BASE+"/work_r28_verify/c8_pub_counts.json","w"),ensure_ascii=False,indent=1)
print("SAVED work_r28_verify/c8_pub_counts.json")
