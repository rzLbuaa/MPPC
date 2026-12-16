# 去中心化临床决策支持研究代码

**Decentralized AI for privacy-preserving and traceable clinical decision support across 39 hospitals**

[English](README.md) · [论文代码可用性声明](CODE_AVAILABILITY.md) · [访问权限](docs/compute.md) · [数据边界](SECURITY.md)

本仓库根据论文与补充方法重建了本地研究代码，涵盖异构观察表征、反事实排序、授权证据检索、证据追溯、医师分阶段审阅和多中心统计评价。原院内部署系统、私有训练工程和安全多方计算运行环境不在发布范围内。代码仅用于研究方法验证。

**Motif 和 DeTensor 均须另行申请使用权限。** 统一申请入口为 [DeTensor compute-core](https://gitlab.distribute-compute.cn/detensor/compute-core)。获取本仓库不代表获得这两个组件的访问许可。受限任务缺少授权适配器时会拒绝执行，不会自动转成本地明文计算。

## 本地运行

在包含 `pyproject.toml` 的项目根目录使用 Python 3.10 或更高版本运行以下命令。

```sh
python -m pip install ".[all]"
python -m clinical_ai check
python -m unittest discover -s tests -v
```

自检仅在内存中构造抽象符号，依次检查训练、定点聚合、授权投影、证据检索、四种输入条件和医师审阅。默认只显示检查状态。无需连接医院系统、申请受限组件或下载模型参数。

## 论文方法与实现

| 模块 | 功能 |
| --- | --- |
| [观察表征与证据检索](docs/methods.md) | 分别处理明确存在、疑似、明确否定、显示受限和未记录。先按授权范围投影字段，再编码和排序。 |
| [反事实排序](docs/ranking.md) | 按源病例划分集合，训练等义、遮蔽、反事实和字段投影目标。网络连接与损失细分中的重建假设单列说明。 |
| [跨院协同](docs/compute.md) | 提供本地定点聚合数值验证和外部授权任务接口。本地模拟对参与方更新明文可见。 |
| [证据优先审阅](docs/review.md) | 按观察、引导、选择、决策四个阶段锁定参考诊断，逐项核验来源并比较辅助前后意见。 |
| [统计评价](docs/metrics.md) | 计算院内标签加权、院间等权的完全匹配率、配对差、ROC AUC、AP、Brier 分数及 ECE。 |
| [计数界限](docs/bounds.md) | 根据汇总计数求阳性、阴性及全体完全匹配人数与等权率的可行范围。 |
| [补充材料读取](docs/supplement.md) | 从另行提供的 v52 中英文补充材料复算部分统计量，检查表头、分母、合计和配对方向。 |
| [绘图接口](docs/plotting.md) | 仅使用调用者提供的数组生成内存中的图形对象。 |

## 独立复算

在获准使用补充材料的本地环境中，将 `SUPPLEMENT_DOCX` 设为仓库外 Word 文件的绝对路径。以下命令默认不显示统计数值。

```sh
python -m clinical_ai supplement "$SUPPLEMENT_DOCX"
```

仅在指定 `--show-summary` 后，程序才向标准输出打印汇总指标。匹配率和校准误差使用比例单位，换算为百分数或百分点时乘以 100。补充表 S19 的分组结果按表中已舍入数值读取，并核对加权合计。其他布局可直接调用数组接口。

仓库不包含真实临床资料、专家临床数据、机构清单、逐院或全队列统计、原始图表、训练检查点、嵌入向量、中间结果、实验日志及私有凭据。运行自检无法复现临床研究的实测性能。
