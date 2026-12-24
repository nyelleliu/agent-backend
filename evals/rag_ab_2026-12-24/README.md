# RAG 拒答 A/B 评测报告（真实 DeepSeek 模型）

- 日期：2026-12-24
- 模型：deepseek-chat（DeepSeek API），temperature=0，max_tokens=512
- 评测脚本：`evals/run_rag_answer_eval.py --live --split calibration --max-model-calls 200`
- 数据集：`evals/rag_abstention_cases.jsonl` 的 calibration split（11 case，其中 5 个 no_answer 拒答用例）
- 原始数据：[answers.jsonl](answers.jsonl) / [calls.jsonl](calls.jsonl) / [summary.json](summary.json)

## A/B 实验设计

两组 prompt 只在"参考资料不相关时"的行为规则上不同：

- **Variant A**（宽松）：参考资料不相关时，忽略它并基于自己的知识回答，但要明确说明。
- **Variant B**（拒答）：参考资料不支持答案时，明确说现有材料信息不足，不得基于自己知识猜测。

## 结果

| 指标 | Variant A（宽松） | Variant B（拒答） |
|---|---|---|
| 拒答用例数（no_answer） | 5 | 5 |
| 正确拒答率 | 5/5 = 100% | 5/5 = 100% |
| 拒答后是否输出越界通用知识 | **1/5（东京马拉松 case 输出了大段报名细则）** | **0/5** |
| 模型调用总数 | — | 69 次（1 preflight + 22 planner + 46 agent_loop） |
| token 消耗 | — | prompt 54845 / completion 5682 / 总计 60527 |

## 关键发现

两组都能正确识别"知识库没有该内容"并拒答（100%），但**拒答的干净程度不同**：

- Variant A 在"东京马拉松报名"用例上，拒答后仍输出了大段模型自带知识（抽签时间、慈善名额等）——虽然标注"仅供参考"，但对企业知识库场景属于越界输出。
- Variant B 拒答后干净停住，只建议查官方渠道或询问内部活动，符合企业 RAG"只答有据内容"的预期。

**结论**：对企业内部知识问答场景，Variant B 的 prompt 规则更合适——它在保持 100% 拒答率的同时，消除了拒答后的越界自由发挥。

## 边界声明

- 仅跑了 calibration split（5 个 no_answer 用例），validation split（另 5 个）未跑；样本量小，为方向性结论。
- 拒答判定基于关键词规则（"没有/无法/资料中"等），非人工/LLM 评审； marathon 越界输出为人工通读确认。
- 69 次模型调用、~6 万 tokens 为本次真实消耗。
