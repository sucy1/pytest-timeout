# pytest-timeout 双模型评测报告

## 数据概述

| 项目 | 值 |
|------|-----|
| 项目名称 | pytest-timeout |
| 查询名称 | pytest-timeout-refactor |
| 任务类型 | refactor-maintenance |
| 应用领域 | devtools_test |
| 编程语言 | python |
| 评分时间 | 2026-06-13 |

## 模型表现

| 指标 | Qwen3.7-max | Claude Opus 4.6 |
|------|-------------|-----------------|
| 得分 | 34.0 / 50.0 | 41.0 / 50.0 |
| 得分率 | 68.0% | 82.0% |
| 文件变更 | 3 个文件 | 3 个文件 |
| 新增行数 | 1094 | 439 |
| 删除行数 | 791 | 249 |
| 测试通过 | 53 passed, 1 skipped, 4 xfailed | 52 passed, 1 skipped, 4 xfailed |

## 各维度得分

| 维度 | Qwen | Claude |
|------|------|--------|
| Settings Dataclass 重构 | 3/5 | 5/5 |
| 验证函数统一化 | 4/5 | 4/5 |
| 类型注解完整性 | 3/5 | 4/5 |
| 测试重构与边缘覆盖 | 3/5 | 4/5 |
| CI 配置优化 | 5/5 | 3/5 |
| SUPPRESS_TIMEOUT 机制改进 | 4/5 | 3/5 |
| 信号处理与异常增强 | 3/5 | 5/5 |
| Marker 解析逻辑优化 | 4/5 | 4/5 |
| 代码可维护性 | 4/5 | 4/5 |
| 向后兼容性 | 1/5 | 5/5 |

## 关键差异分析

### Claude 的关键优势
1. **向后兼容性**: Claude 完整实现了 `__getitem__`/`__iter__`/`__len__` 保持 Settings 的 tuple-like 访问能力，Qwen 完全未处理此问题
2. **异常处理**: Claude 正确包裹 dump_stacks 操作在 try/except 中，Qwen 未处理此异常路径
3. **pytest_leave_pdb hook**: Claude 实现退出 pdb 后恢复超时功能，Qwen 未实现

### Qwen 的关键优势
1. **CI 配置**: Qwen 全面优化 CI（concurrency、独立 linting、条件化命令），Claude 仅做基础扩展
2. **SUPPRESS_TIMEOUT**: Qwen 实现线程安全版本（带 Lock 和 context manager）

## 验收结论

| 条件 | 结果 |
|------|------|
| Qwen 得分率 < 0.7 | ✅ 0.680 < 0.7 |
| Claude 得分率 > Qwen 得分率 | ✅ 0.820 > 0.680 |
| 差异率 > 20% | ✅ 20.6% > 20% |
| BadPattern 触发 | ✅ 未触发 |

## 数据交付

| 组件 | 路径 |
|------|------|
| Qwen Trajectory | trajectory/qwen3.7-max/ |
| Claude Trajectory | trajectory/claude-opus-4.6/ |
| Qwen Rubrics | rubrics/qwen-quality.toml |
| Claude Rubrics | rubrics/claude-quality.toml |
| Metadata | metadata.csv |
