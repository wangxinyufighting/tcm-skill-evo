# 候选排序研究归档

这条研究线到此停止。它考察模型能否从共同上榜的标签中发现排序偏差。学习到的对象没有明确表达证候、治法、方义和用药依据，不能作为智能体掌握中医知识的证据。

[评分前版本](https://github.com/wangxinyufighting/tcm-skill-evo/commit/5600412f25c071bd03b91b5256fd8532ba85d77e) · [实验协议](protocol.md) · [全部结果](scores.json)

五份 PTM 的逐行 P@5 为 38.8171%。相对不动净增 82 项，差值 +0.049 个百分点，95% 区间 [−0.008, +0.102]。相对提案时隐藏反馈，差值 +0.012，区间 [−0.036, +0.061]。主要判据未通过。SDPR 同行逐行 P@5 为 40.180%，另一个共识配置按作者口径为 67.888%。先前同一测试集已多次用于开发。

原有[训练轨迹及复现依赖](../renewal/reproduce.md)准备好后，按顺序运行 `scripts/pilot_middle.py`、`scripts/pilot_encounters.py`、`scripts/learn_competition.py --replay runs/exp/middle/trials`、`scripts/lock_competition.py`、`scripts/bench_competition.py`、`scripts/eval_competition.py`。回放使用已保存回复，目录起初应为空。
