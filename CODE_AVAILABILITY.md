# Code availability

The public [MPPC repository](https://github.com/rzLbuaa/MPPC) accompanies *Decentralised Privacy-Preserving Expertise Sharing for Diagnosing Fetal Congenital Heart Disease: Real-World Validation Across 39 Hospitals*. This distribution includes a reconstructed local reference implementation, synthetic examples, analysis functions and tests. The [methods map](docs/methods.md) describes the correspondence with the manuscript and identifies local implementation choices.

The clinical deployment, original training pipeline, production models, controlled evidence graph, patient data and non-public study outputs are excluded. Motif and DeTensor require separate authorisation. The public [task interface](docs/compute.md) contains no runtime implementation or MASCOT protocol code. Enquiries about restricted access may be directed to the study authors. Access depends on approval by the responsible parties.

The local example uses plaintext calculations and symbolic inputs. Reproduction of study estimates requires the appropriate authorised data and configuration. The MIT licence applies to the included public code.

## 代码可用性

本仓库提供本地参考实现、合成示例、统计分析函数和测试。方法说明列出了各模块与手稿的对应关系，以及为演示而采用的实现方式。

院内部署、原始训练工程、生产模型、受控证据图谱、患者数据及未公开实验输出均未纳入发布包。Motif 与 DeTensor 需另行授权。公开代码仅定义任务接口，不包含二者的核心实现或 MASCOT 协议实现。受限组件的访问事宜可向研究作者了解，具体以相关责任方审批为准。

本地示例使用明文运算和合成符号。复算研究结果仍需相应的授权数据与配置。MIT 许可证适用于本包内的公开代码。
