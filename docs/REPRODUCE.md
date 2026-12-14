# 复现说明（PABFormer / CMPB 双稿发布包，2026-10-30）

## 1. 内容

```
paper/paperA/main.md    Neurocomputing 投稿稿（理论 + 方法 + 机理与主表，351 行）
paper/paperB/main.md    CMPB 投稿稿（效度链路 + 筛查决策层，262 行）
src/                    模型 / 生物力学 / 决策层 / 数据读取 / 理论工具
scripts/                训练 / 机理 / 效度 / 筛查 / 绘图 / 灌数 / 评审 / 门禁 / 邮件通知
results/figures/        Fig.1 架构图 … Fig.11（含 Fig.9–11 为 B 篇）
results/tables/         Table 1 主表 / Table 2 机理 / Table 3 消融 / Table 4 Jev
results/*.json          机理、3DHP 效度、AP3D 效度、SportsPose 效度、筛查决策、Jev、审计
results/run_metrics.json 13 组 3DHP 运行的最终指标
reviews/theory_audit.json 三模型对命题 2/3 的对抗式审计原始输出
```

## 2. 环境与数据

```bash
bash env/setup.sh                     # torch cu121 + 依赖
bash scripts_fetch_data.sh            # MPI-INF-3DHP
bash scripts/fetch_sports_data.sh     # SportsPose + AthletePose3D（Kaggle 镜像，字节校验）
```

两个运动域数据集按各自非商业科研许可使用；本包不含任何受版权限制的原始视频。

## 3. 复现顺序

```bash
make protocol-check    # 关节协议 + 角度约定 + 带通核频谱性质 + 频谱工具（必须先过）
make train             # 13 组 3DHP 运行（两分片，**勿超过 2 个并发**）
make mech              # 机理 P1–P5
make validity          # 3DHP 效度链路
make validity-ap3d     # AP3D 图像域运动效度
make screening         # Jev 决策层（好/坏工作点）
make screening-sweep   # 决策稳定性曲线
make figures figures-b # 全部图表
make fill              # 实测值灌入论文
make check             # 投稿门禁
make audit-theory      # 三模型对抗式审计
```

## 4. 关键结论（全部以实测为准）

**算子层成立**
- 带通通路频响出现**内点峰**：直流 0.122、峰值 0.211 @ ω=1.02 rad/frame；凸通路增益最大值在直流（1.000）——正是命题 2/3 预言的对比。
- 内点峰与 clip 主频估计的相关系数 **r = 0.995**（推论 3 的匹配滤波成立）。
- 32 个注意力头中 **81%** 的直流增益 < 0.1（中位 0.0025、峰/直流中位 401）；其余约 19% 学成了直流峰的低通核（ψ 偏离 π/2、σ 过窄）——已列为改进目标。

**精度层不成立（如实报告）**
- PABFormer-BP 的 MPJPE **30.78 ± 0.76 mm**，未优于同协议基线 **30.39 mm**；去掉带通通路的温度变体反而更好（29.98 mm）。
- 论文按"**算子成立、精度不成立**的解离"组织，不做子集挑选。

**效度与决策层成立**
- 3DHP：MPJPE 31.0 mm；膝屈曲 MAE 5.37°、ICC 0.963；膝外翻 MAE 5.68°、ICC 0.810（额状面明显更弱）；冲击帧 MAE 7.0 帧。
- Jev 决策层：合规率 100%、事件帧 MAE **2.66 帧**（启发式 21.88）、延迟 2.84 s；好工作点端到端一致 75.3%（决策段 77.3%），ECE 0.177。
- 弃权是有信息量的：好/坏工作点的弃权率 62% → 94%，而置信度识别判错的 AUROC 0.551 → **0.303**（退化工作点下置信度反向）——这正是"选项集必须可修订"的实证依据。

## 5. 已知限制

- **AP3D 图像域效度为负面结果**：3DHP 训练的骨干未迁移到运动域（角度 ICC ≈ 0、冲击帧 MAE 66.7 帧），论文中作为"效度链在迁移处断裂"的证据呈现；后续需在 AP3D 上微调后再评。
- 频率匹配虽成立，但**约 19% 的头**未形成带通；可通过对 ψ/σ 加约束改进。
- 3DHP 主表基线的第 2、3 个种子与 `--no-band-gate` 消融在发布时仍在运行，其数值会由 `scripts/update_final_numbers.py` 定点回填论文。

## 6. 邮件通知工具（无人值守）

| 脚本 | 作用 |
|---|---|
| `scripts/auto_notify.py` | 主控：判断实验是否跑完 → 未完发进度邮件；完且文章变过 → 发交付邮件（带 Word 附件） |
| `scripts/docx_writer.py` | 零依赖 Markdown→DOCX（纯标准库写 OOXML，本机无 pip/node） |
| `scripts/export_deliverables.py` | 导出 `PaperA_PABFormer.docx` / `PaperB_CMPB.docx` / `审稿意见_roundN.docx` |
| `scripts/mail_browser.py` | Playwright 浏览器发信（校邮箱 CGI 直登被校验拦截，浏览器流程已端到端验证） |
| `scripts/setup_mail_cred.py` | 交互式写入 `~/.codebuddy/mail_cred`（权限 600） |

```bash
python scripts/setup_mail_cred.py                     # 一次性：写入密码
python scripts/auto_notify.py --mode check            # 只看状态，不发信
python scripts/auto_notify.py --mode progress --to you@x.com
python scripts/auto_notify.py --mode deliver  --to you@x.com
```

- **未跑完**：发一封极简进度邮件（完成数 / 在跑任务 / 预计完成时刻 / 需重跑项），无附件。
- **跑完且文章迭代过**：发交付邮件，附件为三份 Word（论文 A、论文 B、三审稿人意见，含全部 10 张图与 Table 1–4）。
- **去重**：`.notify_state.json` 记录内容指纹（两篇正文 + 最近一轮评审 JSON 的 sha256），未变化则不重复发信。
- 附件为异步上传，脚本会**等到附件名出现在页面才点击发送**，否则附件会丢。
- 收件人框没有稳定选择器，用主题框位置反推坐标后真实键入，并在发送前校验地址已出现在页面。
## 7. 断点续训

训练脚本默认开启断点保护（`--resume auto`），长跑被 kill、机器重启、OOM 后直接重跑同一条命令即可从断点继续。

```bash
# 正常启动（首次训练；之后任何一次重跑都会自动续训）
python scripts/train_3dhp.py --model ddceformer --epochs 60 --run-name my_run

# 强制从头重跑（忽略已有断点）
python scripts/train_3dhp.py --model ddceformer --epochs 60 --run-name my_run --resume off

# 延长训练预算（epochs 属于"软参数"，允许与断点不同）
python scripts/train_3dhp.py --model ddceformer --epochs 100 --run-name my_run
```

**落盘内容**：每个 epoch 结束写 `results/<dataset>/<run>/last.pt`，包含模型权重、EMA 权重、优化器状态（含 Adam 动量）、学习率调度器、AMP GradScaler、逐 epoch 历史、当前 best、随机数状态。写入走 `.tmp` + `os.replace` 原子替换，被 `kill -9` 或磁盘写满都不会留下半截文件。

**一致性校验**：架构与数据配置（模型、层数、维度、头数、帧长、数据集、2D 来源、验证集切分、随机种子）与断点不一致时**拒绝续训**并打印差异；`epochs / lr / decay / schedule / batch_size` 等允许变化，仅提示。

**已验证**：连续 4 个 epoch 与「2 epoch + 续训 2 epoch」的逐 epoch loss 完全一致（`1.678149 / 1.785186 / 1.74148 / 1.6717`），说明优化器动量、调度器与随机数状态恢复正确。

**其他行为**：
- 已完成的 run 再次重入时直接跳过（`metrics.json` 已存在），便于队列反复重跑。
- `last.pt` 读取失败（文件损坏/版本不符）时自动回退到从头训练，不中断。
- 队列脚本 `scripts/queue_ap3d.sh` 的日志改为追加写入，续训不会冲掉中断前的日志；`RESUME=off bash scripts/queue_ap3d.sh` 可整队强制重跑。
- 单 epoch 的 `last.pt` 体积 ≈ 模型参数 × 4 字节 × (1 + 2[Adam] )。81 M 的论文口径约 1 GB/epoch，1.4 M 的紧凑档约 20 MB/epoch。
