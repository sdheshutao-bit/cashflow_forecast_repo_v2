# -*- coding: utf-8 -*-
"""第十一轮 P1：LSTM/GRU 同口径探索（CPU、小样本、固定种子）。
输入仅为与论文一致的近6个月 R/C 月度面板（6×120），输出64节点；
训练 t6:78、校准78:90、测试90:108；z-score、预测非负截断、稳定调和。
短面板深网预期过拟合，结果（含可能的差结果）如实写入 JSON。
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "3")
import sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch, torch.nn as nn

BASE = "."
sys.path.insert(0, BASE + "/work_r10")
import p1_experiments as E  # noqa
from p1_lib import node_wape_by_level  # noqa

torch.manual_seed(42)
T0 = time.time()
OUT = BASE + "/work_r11/p1_r11_dl.json"
R, C, Y, S = E.R, E.C, E.Y, E.S
L = 6
TE_A = Y[:, 90:108].T

def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

def seq(t):
    return np.concatenate([R[:, t-L:t], C[:, t-L:t]], axis=0).T  # 6×120

def build(ts):
    return np.stack([seq(t) for t in ts])

tr_t = np.arange(L, 78)
Xtr = build(tr_t); ytr = Y[:, tr_t].T
xmu, xsd = Xtr.mean((0, 1)), Xtr.std((0, 1)); xsd[xsd == 0] = 1
ymu, ysd = ytr.mean(0), ytr.std(0); ysd[ysd == 0] = 1
Xn = (Xtr - xmu) / xsd
yn = (ytr - ymu) / ysd

class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "LSTM":
            self.rnn = nn.LSTM(120, 32, num_layers=1, batch_first=True)
        else:
            self.rnn = nn.GRU(120, 32, num_layers=1, batch_first=True)
        self.fc = nn.Linear(32, 64)
    def forward(self, x):
        o, _ = self.rnn(x)
        return self.fc(o[:, -1, :])

def fit_predict(kind, ts, seeds=(42, 43, 44), epochs=400):
    Xq = torch.tensor((build(ts) - xmu) / xsd, dtype=torch.float32)
    preds = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        net = Net(kind)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt = torch.tensor(Xn, dtype=torch.float32)
        yt = torch.tensor(yn, dtype=torch.float32)
        lossf = nn.MSELoss()
        for ep in range(epochs):
            net.train(); opt.zero_grad()
            loss = lossf(net(Xt), yt); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            out = net(Xq).numpy() * ysd + ymu
        preds.append(np.maximum(out, 0))
    return np.mean(preds, 0)

res = {}
# 训练残差权重（用训练段拟合值）
for kind in ("LSTM", "GRU"):
    Btr = fit_predict(kind, tr_t)
    Bte = fit_predict(kind, np.arange(90, 108))
    resid = Y[:, tr_t].T - Btr
    Ws = E.weights_from_resid(resid)
    te_m = E.apply_recon(Bte, S, Ws)
    row = {}
    for meth, P in te_m.items():
        e, g, p = node_wape_by_level(TE_A, P)
        row[meth] = {"ent": round(e, 3), "grp": round(g, 3), "proj": round(p, 3)}
    pm = float(Bte[:, 0].mean()); am = float(TE_A[:, 0].mean())
    row["_collapse"] = {"pred_mean": round(pm, 1), "actual_mean": round(am, 1),
                        "ratio": round(pm / am, 3)}
    res[kind] = row
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    log(kind, row)
log("DONE", OUT)
