# Code availability

The accompanying repository provides a data-free reference implementation of the methods in *Decentralized AI for privacy-preserving and traceable clinical decision support across 39 hospitals*. It includes code for representing clinical observations, training an evidence ranker, enforcing field-level disclosure in a local simulation, tracing evidence during review and calculating multicentre performance measures. An optional reader recomputes selected analyses from a separately supplied copy of the supplementary tables. The repository documents the implementation choices used to reconstruct components for which the original source code was unavailable.

Access to **Motif and DeTensor** requires a separate application through the [DeTensor compute-core project](https://gitlab.distribute-compute.cn/detensor/compute-core). The public interface requires an authorised integration for restricted execution. The local fixed-point calculation supports numerical verification only. The original training and hospital deployment systems, private multiparty computation runtime, clinical data, model checkpoints, intermediate artefacts and experimental results are excluded.

## 代码可用性

随文代码仓库提供本研究方法的无数据参考实现，涵盖临床观察表征、证据排序模型训练、本地模拟中的字段级授权、证据追溯与医师审阅，以及多中心性能评价。可选的补充表读取模块支持基于另行提供的补充材料复算部分统计分析。对未获得原始源码的组件，仓库说明了依据论文重建时采用的实现选择。

**Motif 和 DeTensor 均须通过 [DeTensor compute-core 项目](https://gitlab.distribute-compute.cn/detensor/compute-core) 另行申请使用权限。** 受限执行需要接入获授权的计算环境。本地定点聚合仅用于数值核验。仓库不包含原始训练工程、院内部署系统、私有多方计算运行环境、临床数据、模型检查点、中间产物或实验结果。
