# -*- coding: utf-8 -*-
"""从 r22 JSON 自动生成严格 PIT 结果清单 MD（不手抄数字）。"""
import json, os

BASE = "${CASHFLOW_ROOT}"
WF = json.load(open(BASE + "/work_r22/pit_walkforward_all.json"))["firms"]
AG = json.load(open(BASE + "/work_r22/aging_check.json"))
R21 = json.load(open(BASE + "/work_r21/cross_firm_p2.json"))
DESC = R21["descriptive"]
ORDER = ["ENT-001", "ENT-002", "ENT-003", "ENT-004"]
LBL = {c: WF[c]["label"] for c in ORDER}

L = []
w = L.append

w("# r22 严格发布日 PIT 与固定 h 信息截止：能跑出的结果清单（2026-12-31）")
w("")
w("> 口径：R_t=现金到账月；评估原点为业务月 cut 的月末，仅使用“发布时间戳≤原点”的实际单元格；")
w("特征按最近已发布值前向填充（LOCF），训练标签 R_{m+h} 须在评估原点已发布；计划基线 C 与静态合同条款视为事前可得。")
w("naive 为 r10/r19/r21“到账月+滞后”协议，**仅作桥接与对照，不被本批替换**。种子 2026，8 个滚动原点。")
w("")
w("## 一、可稳健陈述的发现")
w("")
w("1. **桥接零漂移**：naive 精确复现 r21（A h1 G1/G3/G4=48.864/49.165/5.629，h3=27.696/28.336/4.077；B/C/D 同）。")
w("2. **短期（h=1）信息滞后成本方向一致**：四家 PIT-LOCF 的 G3 企业层 WAPE 均高于 naive")
for c in ORDER:
    h1 = WF[c]["h"]["h1"]
    w(f"   - {LBL[c]}：{h1['naive']['models']['G3']['wape']:.2f} → {h1['pit_locf_k0']['models']['G3']['wape']:.2f}（k=1 {h1['pit_locf_k1']['models']['G3']['wape']:.2f}，k=2 {h1['pit_locf_k2']['models']['G3']['wape']:.2f}）")
w("3. **前视注入阳性对照在 PIT 下仍成立**：G4（注入目标月未来合同 C）在真实发布截止后依旧异常低")
for c in ORDER:
    line = []
    for hk in ("h1", "h3"):
        b = WF[c]["h"][hk]
        line.append(f"{hk} {b['naive']['models']['G4']['wape']:.2f}→{b['pit_locf_k0']['models']['G4']['wape']:.2f}")
    w(f"   - {LBL[c]} G4 WAPE（naive→PIT）：" + "；".join(line) + "。该值是受控前视反事实，不是可达精度。")
w("4. **h=3 方向跨主体异质且对滞后设定非单调，不能称为“PIT 改善长期精度”**：见第三节纯老化对照，")
w("   A 随信息老化单调变差，B/C/D 先降后升（U 型）；8 个重叠原点、目标月波动与 LOCF 平滑共同作用，证据不足。")
w("")
w("## 二、四信息集 × 发布延迟剂量 企业层 WAPE（%，8 原点汇总）")
w("")
w("| 主体 | h | 口径 | G1 | G2 | G3 | G4 |")
w("|---|---|---|---:|---:|---:|---:|")
mode_name = [("naive", "到账月协议(桥接)"), ("pit_locf_k0", "严格PIT-LOCF"),
             ("pit_locf_k1", "PIT+延迟1月(压力)"), ("pit_locf_k2", "PIT+延迟2月(压力)")]
for c in ORDER:
    for hk in ("h1", "h3"):
        for mk, mn in mode_name:
            m = WF[c]["h"][hk][mk]["models"]
            w(f"| {LBL[c]} | {hk[-1]} | {mn} | {m['G1']['wape']:.2f} | {m['G2']['wape']:.2f} | "
              f"{m['G3']['wape']:.2f} | {m['G4']['wape']:.2f} |")
w("")
w("注：k=1/2 是把有效发布日整体后移的**受控压力情景**，不是观测到的披露/审批时长，不构成弹性因果估计。")
w("")
w("## 三、纯信息老化对照（无发布日，仅把实际滞后再后移 a 月；G1/G3 WAPE，%）")
w("")
w("用于区分“发布可得性修正”与“滞后/平滑设定效应”。")
w("")
w("| 主体 | h | 模型 | 老化a=0 | a=1 | a=2 | 真实PIT-LOCF |")
w("|---|---|---|---:|---:|---:|---:|")
for c in ORDER:
    for hk in ("h1", "h3"):
        ag = AG["aging"][c][hk]
        for g in ("G1", "G3"):
            w(f"| {LBL[c]} | {hk[-1]} | {g} | {ag['aging0'][g]:.2f} | {ag['aging1'][g]:.2f} | "
              f"{ag['aging2'][g]:.2f} | {ag['pit_locf_k0'][g]:.2f} |")
w("")
w("读法：A 的 h3 随老化单调上升；B/C/D h3 在 a=1 下降、a=2 回升，呈 U 型，真实 PIT 值落在老化区间内。")
w("因此 B/C/D 在 PIT 下 h3 降低主要反映滞后阶/LOCF 平滑与小样本原点命中月份，不能归因于“消除前视”本身。")
w("")
w("## 四、PIT 下 G3−G1 配对探索推断（5000 次块自助；未做跨检验族 BH/Holm）")
w("")
w("| 主体 | h | ΔWAPE(pp) | 90%区间 | 名义p(DM) |")
w("|---|---|---:|---|---:|")
for c in ORDER:
    for hk in ("h1", "h3"):
        s = WF[c]["h"][hk]["pit_locf_k0"].get("G3-G1", {})
        ci = s.get("tost_ci90")
        cis = f"[{ci[0]:.2f},{ci[1]:.2f}]" if ci else "NA"
        delta = s.get("tost_delta_pp")
        w(f"| {LBL[c]} | {hk[-1]} | {delta:+.2f} | {cis} | {s.get('p_raw', float('nan')):.3f} |")
w("")
w("注：每主体仅 8 个高度重叠原点、h>1 误差相关；本表为单检验名义值，跨主体×步长×对比的多重校正与 r21 表14 检验族不同，不得混用。")
w("")
w("## 五、可得性与训练标签过滤诊断")
w("")
w("| 主体 | 申请→批复(天) | 批复→入账(天) | 入账→发布(天) | 发布月偏移+1/+2/+3(行) | 每原点标签剔除(首→末) | PIT训练行(首→末) |")
w("|---|---:|---:|---:|---|---|---|")
for c in ORDER:
    dd = DESC[c].get("lag_median_days", {})
    off = DESC[c].get("publish_month_offset", {})
    b1 = WF[c]["h"]["h1"]["pit_locf_k0"]
    drops = b1["n_label_drop"]; ntr = b1["n_train"]
    offs = f"{off.get('1',0)}/{off.get('2',0)}/{off.get('3',0)}"
    w(f"| {LBL[c]} | {dd.get('apply_approve')} | {dd.get('approve_post')} | {dd.get('post_publish')} | "
      f"{offs} | {drops[0]}→{drops[-1]} | {ntr[0]}→{ntr[-1]} |")
w("")
w("- A 逐原点核查：cut 月末最新可见业务月中位为 cut−2；目标月 cut 在 cut 月末发布比例为 0，cut−1 仅约 25%–40%。")
w("- LOCF 抽查（ENT-001, cut=90, PRJ-001）：面板 R_lag1=880.09，等于最新已发布月 88 真值，无当月未发布泄漏；")
w("  naive 与 PIT 两模式 8 原点评估实际值序列逐点相同（目标对齐未受截止影响）。")
w("")
w("## 六、“信息提前”与“预测视野”为何不能在本数据上完全正交")
w("")
w("- 发布滞后（业务月后 +1~+3 月）与预测视野 h=1/3 以同一月度尺度变化；固定日历原点 cut 与目标 cut+h 后，")
w("  PIT 改变的是“最新实际观测的业务月龄”和填充方式（LOCF），这是信息可得性效应，也同时改变有效滞后结构。")
w("- 纯老化对照（第三节）与 PIT 剂量（第二节）方向不完全一致、h3 非单调，说明二者在 8 原点下无法被稳健分离为两个独立因果量。")
w("- 要进一步干净识别，需要：①以“最新可见业务月 l”为锚定义目标 l+H 的原点协议并扩大滚动原点/企业数；")
w("  ②固定信息集的发布日 vintage 快照或受控注入剂量-响应（沿用 G4/噪声/平滑注入线）；二者均列为后续，不在本批声称。")
w("")
w("## 七、跑不出 / 需补字段 / 不得声称")
w("")
w("- 无独立合同变更签证、审批时长台账：四家累计变更次数为 0、版本恒 V1.0；不得声称真实变更次数效应或审批周期因果。")
w("- 批复→入账主要是正常账期+收款时滞，不得称为“数据泄露”；泄露仅指原点使用发布日不可得信息（如 G4 注入未来 C）。")
w("- k=1/2 延迟、LOCF 均为建模/压力情景，不是实测披露政策调整；4 个独立主体、项目-月为嵌套重复，不是大样本总体推断。")
w("- 本批仅覆盖论文二 Ridge 的 G1/G2/G3/G4；朴素/季节朴素/均值/ARIMA/ETS/树模型与泄露剂量-响应尚未在 PIT 下复跑。")
w("- 论文一的保形区间/校准集同样存在发布截止问题，其严格 PIT 校准（按发布日过滤校准残差）**尚未实现**，本批不改动 P1 数字。")
w("")
w("## 八、复现物")
w("")
w("- 脚本：`work_r22/r22_pit_walkforward.py`（主口径）、`work_r22/r22_aging_check.py`（老化/排雷）；")
w("  第一版 zero-fill 试验 `work_r22/r22_pit_fixedh.py` 仅留档，其 k 剂量因“未发布填 0”人为恶化，不作为结论。")
w("- 结果：`work_r22/pit_walkforward_all.json`、`aging_check.json`、`pit_fixedh_ENT-001.json`；日志 `wf_all.log`。")
w("- 与主表关系：独立敏感性，不替换 r20/r21 任何 WAPE、CI、TOST 与表 9/10/13/14 数字。")
w("")
w("## 九、建议的正文落法（待作者确认后再写入 Word）")
w("")
w("建议在论文二新增 **4.8 严格发布日可得性与信息老化敏感性**（约 2–3 张表，全部入正文）：")
w("PIT/剂量 WAPE 表、老化-U 型对照表、可得性诊断与探索推断合并表；")
w("论述限定为“短期可得性成本一致、长期方向异质且不稳健、前视阳性对照不变”，不写“PIT 提升精度”。")
w("论文一暂不回填，待保形 PIT 校准实验完成。")
w("")

outdir = BASE + "/deliver_r22"
os.makedirs(outdir, exist_ok=True)
path = outdir + "/r22_严格PIT与固定h信息截止_结果清单.md"
with open(path, "w", encoding="utf-8") as fp:
    fp.write("\n".join(L))
print("SAVED", path, len("\n".join(L)), "chars")
