# 306 arXiv Papers on Improving Inference for Vision-Language-Action Models

*A curated reading list of work on making VLA inference faster, cheaper, more deployable, or more effective at test time — with emphasis on π₀/π₀.₅-style flow-matching robot foundation models.*

**Compiled:** 9–10 December 2026 · **Sources:** arXiv (titles, authors, links) and Semantic Scholar (citation counts) · **Citation tiers:** Part 1, fewer than 20 · Part 2, fewer than 50 · Part 3, more than 50

---

## Scope and method

Vision-language-action (VLA) models such as π₀.₅ couple a vision-language backbone with an action expert that generates continuous action chunks, usually through flow matching or diffusion. Their inference is expensive and latency-critical: the policy must run inside a closed control loop while the robot keeps moving. This list collects **306 arXiv papers** that discuss ways to improve that inference — from systems and hardware to token pruning, quantization, distillation, speculative decoding, few-step flow matching, asynchronous execution, and test-time compute.

The list has three parts: **Part 1** has 181 papers with fewer than 20 citations, **Part 2** has 100 further papers with fewer than 50, and **Part 3** has 25 papers with more than 50. No paper appears twice.

Part 1 merges two independently compiled 124-paper lists. One was built from Semantic Scholar bulk searches (3,573 records), the other from arXiv API searches (about 2,900 records). Both were filtered to fewer than 20 citations and screened by hand for relevance. The 67 papers that appeared in both lists are included once. Within each section, papers are ordered by citation count, highest first. Parts 2 and 3 come from a wider arXiv search (about 3,600 records), ranked by keyword and then selected by hand; their summaries are based on the abstracts. Citation counts are from Semantic Scholar, retrieved on 9 December 2026 for Part 1 and 9–10 December 2026 for Parts 2 and 3, and will drift over time. Some distinct papers share short names (such as *Reflex*, *FlashVLA*, and *RealtimeWAM*); check the arXiv ID to tell them apart.

**Contents**

**Part 1: Fewer than 20 citations** (181 papers, nos. 1–181)

1. [Serving Systems, Hardware, and On-Robot Deployment](#serving-systems-hardware-and-on-robot-deployment) — 24 papers
2. [Visual Token Pruning, Compression, and Caching](#visual-token-pruning-compression-and-caching) — 33 papers
3. [Quantization and Low-Bit Inference](#quantization-and-low-bit-inference) — 21 papers
4. [Distillation, Pruning, and Compact Architectures](#distillation-pruning-and-compact-architectures) — 17 papers
5. [Speculative, Parallel, and One-Step Action Decoding](#speculative-parallel-and-one-step-action-decoding) — 24 papers
6. [Flow-Matching and Diffusion Acceleration](#flow-matching-and-diffusion-acceleration) — 12 papers
7. [Asynchronous, Streaming, and Real-Time Execution](#asynchronous-streaming-and-real-time-execution) — 28 papers
8. [Test-Time Compute, Adaptation, and Verification](#test-time-compute-adaptation-and-verification) — 15 papers
9. [Benchmarks, Surveys, and Evaluation](#benchmarks-surveys-and-evaluation) — 7 papers

**Part 2: Fewer than 50 citations** (100 papers, nos. 182–281)

- [Serving Systems, Hardware, and On-Robot Deployment](#part-2-serving-systems-hardware-and-on-robot-deployment) — 8 papers
- [Visual Token Pruning, Compression, and Caching](#part-2-visual-token-pruning-compression-and-caching) — 11 papers
- [Quantization and Low-Bit Inference](#part-2-quantization-and-low-bit-inference) — 4 papers
- [Distillation, Pruning, and Compact Architectures](#part-2-distillation-pruning-and-compact-architectures) — 14 papers
- [Speculative, Parallel, and One-Step Action Decoding](#part-2-speculative-parallel-and-one-step-action-decoding) — 25 papers
- [Flow-Matching and Diffusion Acceleration](#part-2-flow-matching-and-diffusion-acceleration) — 8 papers
- [Asynchronous, Streaming, and Real-Time Execution](#part-2-asynchronous-streaming-and-real-time-execution) — 18 papers
- [Test-Time Compute, Adaptation, and Verification](#part-2-test-time-compute-adaptation-and-verification) — 7 papers
- [Benchmarks, Surveys, and Evaluation](#part-2-benchmarks-surveys-and-evaluation) — 5 papers

**Part 3: More than 50 citations** (25 papers, nos. 282–306)

- [Papers with More Than 50 Citations](#part-3-papers-with-more-than-50-citations) — 25 papers

---

## Serving Systems, Hardware, and On-Robot Deployment

### 1. Characterizing Vision-Language-Action Models across XPUs: Constraints and Acceleration for On-Robot Deployment

**Authors:** Kaijun Zhou, Qiwei Chen, Da Peng, Zhiyang Li, Xijun Li, Jinyu Gu

**Year:** 2026 · **Citations:** 19 · **arXiv:** [2604.24447](https://arxiv.org/abs/2604.24447)

**Summary:** A cross-accelerator (GPU/XPU/NPU) characterization of VLA inference that ranks model-hardware pairs by cost, energy, and time to identify edge configurations that still meet on-robot control rates.

### 2. Lite VLA: Efficient Vision-Language-Action Control on CPU-Bound Edge Robots

**Authors:** Justin Williams, Kishor Datta Gupta, Roy George, Mrinmoy Sarkar

**Year:** 2025 · **Citations:** 14 · **arXiv:** [2511.05642](https://arxiv.org/abs/2511.05642)

**Summary:** Lite VLA demonstrates real-time onboard scene understanding and control by running small VLMs on CPU-bound edge robots rather than separating perception from mobility.

### 3. AC^2-VLA: Action-Context-Aware Adaptive Computation in Vision-Language-Action Models for Efficient Robotic Manipulation

**Authors:** Wenda Yu, Tianshi Wang, Fengling Li, Jingjing Li, Lei Zhu

**Year:** 2026 · **Citations:** 13 · **arXiv:** [2601.19634](https://arxiv.org/abs/2601.19634)

**Summary:** AC²-VLA conditions computation on visual observations, language, and previous actions to exploit temporal, spatial, and depth redundancy and cut closed-loop VLA latency.

### 4. ActionFlow: A Pipelined Action Acceleration for Vision Language Models on Edge

**Authors:** Yuntao Dai, Hang Gu, Teng Wang, Qianyu Cheng, Yifei Zheng, Zhiyong Qiu, Lei Gong, Wenqi Lou, Xuehai Zhou

**Year:** 2025 · **Citations:** 13 · **arXiv:** [2512.20276](https://arxiv.org/abs/2512.20276)

**Summary:** A cross-request pipelining scheduler that batches memory-bound decode and compute-bound prefill across timesteps to speed VLA inference on edge devices.

### 5. Latency-Tolerant Cloud-Edge Collaborative Vision-Language-Action Models via Emergent Representational Specialization

**Authors:** Daojie Peng, Fulong Ma, Bingtao Wang, Sheng Wang, Jun Ma

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2608.00569](https://arxiv.org/abs/2608.00569)

**Summary:** CloudEdgeVLA treats cloud-edge temporal misalignment as representation learning, pairing slowly varying cloud task features with a lightweight edge head that fuses current local vision.

### 6. RoboECC: Multi-Factor-Aware Edge-Cloud Collaborative Deployment for VLA Models

**Authors:** Zihao Zheng, Hangyu Cao, Jiayu Chen, Sicheng Tian, Chenyue Li, Maoliang Li, Xinhao Sun, Guojie Luo, Xiang Chen

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2603.20711](https://arxiv.org/abs/2603.20711)

**Summary:** RoboECC is a multi-factor-aware edge-cloud collaborative deployment framework that selects VLA split points and adapts to bandwidth changes to sustain real-time inference.

### 7. OxyGen: Unified KV Cache Management for VLA Inference under Multi-Task Parallelism

**Authors:** Xiangyu Li, Huaizhi Tang, Xin Ding, Weijun Wang, Ting Cao, Yunxin Liu

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2603.14371](https://arxiv.org/abs/2603.14371)

**Summary:** OxyGen manages the KV cache as a shared first-class resource across concurrent tasks and control cycles to remove redundant computation in multi-task VLA inference.

### 8. Efficient Vision-Language-Action Management and Serving for Robot Factories

**Authors:** Dionysios Adamopoulos, Nattapol Chanpaisit, Basel Fakhri, Christina Giannoula

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2609.12075](https://arxiv.org/abs/2609.12075)

**Summary:** This paper designs a management and serving system that places two-stage VLA inference (VLM plus action diffusion transformer) on edge servers to meet robot-factory latency SLOs.

### 9. Beyond LLM Serving: Characterizing Vision-Language-Action Workloads for Embodied AI System Design

**Authors:** Seonghun Jung, Sieun Moon, Jiyoung Jeong, Jimin Lee, Jaehyuk Huh

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2610.05062](https://arxiv.org/abs/2610.05062)

**Summary:** A workload characterization of batch-1 VLA inference showing how per-control-period deadlines and mixed VLM, autoregressive, and diffusion behavior differ from ordinary LLM serving.

### 10. ActECC: Action Chunk Temporal Harnessing for Edge-Cloud Collaborative VLA Inference System

**Authors:** Zihao Zheng, Zhihao Mao, Hui Huang, Sicheng Tian, Hangyu Cao, Ziyun Zhang, Chenyue Li, Jiayu Chen, Maoliang Li, Hailong Zou, Guojie Luo, Xiang Chen

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2603.07949](https://arxiv.org/abs/2603.07949)

**Summary:** ActECC is an edge-cloud collaborative VLA inference system that analyzes action-chunk usable ranges and schedules replanning under fluctuating cross-edge latency.

### 11. Embodied.cpp: A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots

**Authors:** Ling Xu, Borui Li, Hao Wu, Chuyu Han, Xiangyu Li, Mohan Hua, Shiqi Jiang, Ting Cao, Chuanyou Li, Sheng Zhong, Shuai Wang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2607.02501](https://arxiv.org/abs/2607.02501)

**Summary:** A portable C++ runtime for VLAs and world action models with multi-rate execution and fused inference across heterogeneous robots.

### 12. EcoVLA: Energy-Efficient Device-Edge Co-Inference for Vision-Language-Action Models under Real-Time Constraints

**Authors:** Ao Zhou, Bo Dai, Le Yu, Xingyu Liu, Zeyu Hao, Lingkun Long, Chunming Hu, Jianlei Yang

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2608.15502](https://arxiv.org/abs/2608.15502)

**Summary:** EcoVLA (energy) is a device-edge co-inference scheduler that balances on-device compute and energy limits against edge-offload latency risk under real-time VLA constraints.

### 13. VLAgents: A Policy Server for Efficient VLA Inference

**Authors:** Tobias Jülg, Khaled Gamal, Nisarga Nilavadi, Pierre Krack, Seongjin Bien, Michael Krawez, Florian Walter, Wolfram Burgard

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2601.11250](https://arxiv.org/abs/2601.11250)

**Summary:** VLAgents is a modular VLA policy server with a unified Gymnasium-style interface and zero-copy shared memory or compressed streaming for efficient local and remote inference.

### 14. vla.cpp: A Unified Inference Runtime for Vision-Language-Action Models

**Authors:** Khanh D. Nguyen, Hung T. Ho, Chinh T. Nguyen, Thanh Q. Duong, Linh D. Le, Duy M. H. Nguyen, Vien A. Ngo, An T. Le

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2606.08094](https://arxiv.org/abs/2606.08094)

**Summary:** vla.cpp is a unified C++ inference runtime for eleven VLA models that shares loading, execution, and serving across heterogeneous processors without PyTorch.

### 15. ActTune: Action-Aware Precision and GPU Operating-Point Adaptation for Energy-Efficient Vision-Language-Action Inference

**Authors:** Zou Qingyun, Bin Gao, Wenju Zhao, Weng-Fai Wong, Bingsheng He, Tulika Mitra

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.08444](https://arxiv.org/abs/2610.08444)

**Summary:** Saves energy by choosing layer-wise precision and GPU frequency/power settings before each VLA call based on the predicted workload.

### 16. FlashRT-PAI: Fast Kernels Are Not Fast Pipelines for Physical AI

**Authors:** Liang Su, David Chen, Jason Li, Kevin Guo, Teresa Lv

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.24349](https://arxiv.org/abs/2610.24349)

**Summary:** A low-latency inference engine that co-designs the model–hardware pipeline with deep kernel fusion and cross-decision state reuse for physical AI.

### 17. Power-of-Two Leaky Integrate-and-Fire Neurons for Event-Driven Vision-Language-Action Inference

**Authors:** Rui Liu, He Lv, Ziyao Zhang, Rui Ma, Rongxiang Nie

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.33658](https://arxiv.org/abs/2610.33658)

**Summary:** This paper introduces power-of-two leaky integrate-and-fire neurons that add event-driven spiking computation to pretrained VLAs for energy-efficient inference without restructuring the policy.

### 18. EdgeDAE: Acceleration of Diffusion Action Experts for Real-Time Physical AI with Tiny VLAs on Edge FPGA-GPU Systems

**Authors:** Zhiheng Chen, Ye Qiao, Mohammad Abdullah Al Faruque, Sitao Huang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.00311](https://arxiv.org/abs/2610.00311)

**Summary:** EdgeDAE offloads the memory-bound diffusion action expert of a VLA to FPGA alongside a GPU that handles vision-transformer computation, targeting real-time edge physical AI.

### 19. Language-Guided Vision-Token Selection for Communication-Efficient Split Inference of Vision-Language-Action Models

**Authors:** Takumi Majima, Takayuki Nishio

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.03186](https://arxiv.org/abs/2612.03186)

**Summary:** This method selects language-relevant vision tokens on the robot before transmission, cutting communication traffic in split VLA inference without retraining the policy.

### 20. Resource-Aware VLA-MPC Co-Location for Efficient Embodied AI

**Authors:** Zeyu Guo, Hao Lou, Yuhui Hao, Han Zhao, Zihan Liu, Jingwen Leng, Yiming Gan, Yu Feng, Minyi Guo

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.30177](https://arxiv.org/abs/2611.30177)

**Summary:** Dubot co-locates VLA inference and high-frequency MPC on one mobile GPU through spatial partitioning, block-level co-location, and intra-block fusion to avoid control deadline misses.

### 21. RONDO: Segment-Level Continuous Batching for Multi-Tenant Flow-VLA Serving

**Authors:** Jiahua Huang, Weiwei Lin, Wentai Wu, Fang Shi, Yongheng Liu, Yang Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.00673](https://arxiv.org/abs/2612.00673)

**Summary:** RONDO partitions flow-VLA denoising trajectories into resumable segments to enable efficient continuous batching across multi-tenant robots with different step counts.

### 22. Scaling VLA Serving Under Robotic Execution Constraints

**Authors:** Yue Zhang, Zicong Ye, Lufang Chen, Dance Yang, Mingyang Li, Zhenwei Duan, Michael Zhao, Ziye Deng, Starrick Liu, Ruizhi Chengze, YongHua Chen, SongAo Han, Yu Sun, Ran Yu, Xiaofan Li, Ruyi Gan, Hao Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.14969](https://arxiv.org/abs/2611.14969)

**Summary:** XInfer is a production VLA fleet-serving system that coordinates heterogeneous VLA computation with robotic execution deadlines to raise GPU efficiency without violating time-critical feedback.

### 23. vla.simd: Efficient CPU Inference for Language-Conditioned Manipulation

**Authors:** Khanh D. Nguyen, Hoang M. Truong, An T. Le

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.24274](https://arxiv.org/abs/2609.24274)

**Summary:** vla.simd is a CPU inference engine with shared SIMD micro-kernels and reusable computation that achieves about 1.4× median speedup over compiled PyTorch for language-conditioned manipulation policies.

### 24. Where Is VLA Inference Time Spent? Bottlenecks and Optimization Interactions Across GPUs

**Authors:** Muhammad Danish Waseem, Ahmed Ali-Eldin Hassan

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.06710](https://arxiv.org/abs/2611.06710)

**Summary:** This profiling study decomposes where VLA inference time goes across GPUs and how quantization, pruning, kernel compilation, and CUDA graphs interact.

---

## Visual Token Pruning, Compression, and Caching

### 25. See What Matters: Differentiable Grid Sample Pruning for Generalizable Vision-Language-Action Model

**Authors:** Yixu Feng, Zinan Zhao, Yanxiang Ma, Chenghao Xia, Chengbin Du, Yunke Wang, Chang Xu

**Year:** 2026 · **Citations:** 18 · **arXiv:** [2605.11817](https://arxiv.org/abs/2605.11817)

**Summary:** See What Matters replaces hard visual-token pruning with differentiable, geometry-aware grid resampling so VLA acceleration preserves contact-critical spatial detail.

### 26. C$^3$ache: Accelerating World Action Models with Cross Inference Chunk Cache

**Authors:** Weisen Zhao, Lam Nguyen, Zhicong Lu, Yuzhang Shang

**Year:** 2026 · **Citations:** 17 · **arXiv:** [2606.08962](https://arxiv.org/abs/2606.08962)

**Summary:** Caches and reuses residuals across inference chunks at the same denoising step to speed world action models up to 2.5x without training.

### 27. SAFE-Pruner: Semantic Attention-Guided Future-Aware Token Pruning for Efficient Vision-Language-Action Manipulation

**Authors:** Shilin Ma, Chubin Zhang, Changyuan Wang, Yuji Wang, Yue Wu, Zixuan Wang, Jingqi Tian, Zheng Zhu, Yansong Tang

**Year:** 2026 · **Citations:** 13 · **arXiv:** [2605.29662](https://arxiv.org/abs/2605.29662)

**Summary:** SAFE-Pruner accelerates VLA inference with plug-and-play visual token pruning guided by future-layer semantic attention consistency rather than shallow-layer cues.

### 28. Compressor-VLA: Instruction-Guided Visual Token Compression for Efficient Robotic Manipulation

**Authors:** Juntao Gao, Feiyang Ye, Jing Zhang, Wenjing Qian

**Year:** 2025 · **Citations:** 10 · **arXiv:** [2511.18950](https://arxiv.org/abs/2511.18950)

**Summary:** Compressor-VLA applies instruction-conditioned hybrid visual token compression that preserves both global context and fine-grained task detail for efficient manipulation.

### 29. Token Expand-Merge: Training-Free Token Compression for Vision-Language-Action Models

**Authors:** Yifan Ye, Jiaqi Ma, Jun Cen, Zhihe Lu

**Year:** 2025 · **Citations:** 10 · **arXiv:** [2512.09927](https://arxiv.org/abs/2512.09927)

**Summary:** Training-free token compression that expands around attention-highlighted regions and then merges tokens to keep context while cutting cost.

### 30. Training-Free Interaction-Aligned Visual Token Pruning for Efficient Embodied Manipulation

**Authors:** Jintao Cheng, Weibin Li, Haozhe Wang, Gang Wang, Yipu Zhang, Xiaoyu Tang, Jin Wu, Xieyuanli Chen, Yunhui Liu, Wei Zhang

**Year:** 2026 · **Citations:** 10 · **arXiv:** [2603.22991](https://arxiv.org/abs/2603.22991)

**Summary:** Training-free pruning that sets a per-frame token budget from semantic–motion agreement and selects tokens aligned with the robot's interaction region.

### 31. Learning to Accelerate Vision-Language-Action Models through Adaptive Visual Token Caching

**Authors:** Yujie Wei, Jiahan Fan, Jiyu Guo, Ruichen Zhen, Rui Shao, Xiu Su, Zeke Xie, Hongxun Yao, Shuo Yang

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2602.00686](https://arxiv.org/abs/2602.00686)

**Summary:** This paper formulates VLA acceleration as a learnable policy optimization problem, training a dynamic task-aware controller for visual token caching instead of using static heuristics.

### 32. Sparse ActionGen: Accelerating Diffusion Policy with Real-time Pruning

**Authors:** Kangye Ji, Jianbo Zhou, Yuan Meng, Ye Li, Hanyun Cui, Zhi Wang

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2601.12894](https://arxiv.org/abs/2601.12894)

**Summary:** Accelerates diffusion policies by globally identifying prunable computations and substituting cached activations during action denoising rollouts.

### 33. BFA++: Hierarchical Best-Feature-Aware Token Prune for Multi-View Vision Language Action Model

**Authors:** Haosheng Li, Weixin Mao, Zihan Lan, Hongwei Xiong, Hongan Wang, Chenyang Si, Ziwei Liu, Xiaoming Deng, Hua Chen

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2602.20566](https://arxiv.org/abs/2602.20566)

**Summary:** Hierarchical token pruning for multi-view VLAs that removes irrelevant regions within each camera image and down-weights less useful camera views by manipulation phase.

### 34. KV-Efficient VLA: A Method to Speed up Vision Language Models with RNN-Gated Chunked KV Cache

**Authors:** Wanshun Xu, Long Zhuang, Lianlei Shan

**Year:** 2025 · **Citations:** 5 · **arXiv:** [2509.21354](https://arxiv.org/abs/2509.21354)

**Summary:** KV-Efficient VLA compresses long-horizon context with an RNN-gated chunked KV cache that selectively retains high-utility historical tokens.

### 35. Neural Introspection Gating for Adaptive KV-Cache Reuse in Vision-Language-Action Models

**Authors:** Zhijie Wu, Kento Kawaharazuka, Kei Okada

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2608.10824](https://arxiv.org/abs/2608.10824)

**Summary:** Gated VLA-Cache augments visual-similarity KV-cache reuse with neural introspection about model uncertainty, making training-free VLA caching more reliable.

### 36. DepthCache: Depth-Guided Training-Free Visual Token Merging for Vision-Language-Action Model Inference

**Authors:** Yuquan Li, Lianjie Ma, Han Ding, Lijun Zhu

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2603.10469](https://arxiv.org/abs/2603.10469)

**Summary:** DepthCache uses depth as a structural prior to merge visual tokens non-uniformly, preserving the near-field workspace while compressing distant background.

### 37. Fast Enough to Act: Spatio-Temporal Visual Token Merging for Low-Latency Robotic VLMs and VLAs

**Authors:** Junzhou Chen, Jindong Wang, Gang Zhou

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2606.29350](https://arxiv.org/abs/2606.29350)

**Summary:** ST-Merge is a training-free spatiotemporal token merging method that fuses redundant visual tokens during encoding to lower latency for robotic VLMs and VLAs.

### 38. The Gate, Not the Cache: Gate Provenance Bounds the Closed-Loop Reliability of Training-Free VLA Token Skipping

**Authors:** Qi Luo, Shuaijun Liu, Hao Zhao, Kunlin Li, Xiaobo Wang, Ningxing Su, Dongsheng Wang, Yun Chen

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2608.00391](https://arxiv.org/abs/2608.00391)

**Summary:** This study shows that the provenance of the token-skipping gate, not the reuse-versus-deletion mechanism, determines closed-loop reliability, and proposes an off-critical-path dense refresh to restore it.

### 39. FastVLA: Task-Conditioned and Temporally Adaptive Visual Token Compression for Efficient Vision-Language-Action Models

**Authors:** Jiuyi Xu, Chengyuan Qian, Zhengzhong Tu, Yang Sui, Yangming Shi

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2610.22146](https://arxiv.org/abs/2610.22146)

**Summary:** FastVLA performs task-conditioned, temporally adaptive visual token compression, choosing token budgets per step based on control relevance rather than static saliency.

### 40. Selective Perception for Robot: Task-Aware Attention in Multimodal VLA

**Authors:** Young-Chae Son, Jung-Woo Lee, Yoon-Ji Choi, Dae-Kwan Ko, Soo-Chul Lim

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2602.15543](https://arxiv.org/abs/2602.15543)

**Summary:** This paper proposes task-aware adaptive routing across multi-view camera streams, processing only views predicted to be relevant to the current instruction.

### 41. Role-Conditioned Sub-Token Routing for Efficient Vision-Language-Action Policies

**Authors:** Wei Jiang, Wei Wang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2608.18410](https://arxiv.org/abs/2608.18410)

**Summary:** This paper introduces role-conditioned sub-token routing that compresses token value width according to whether information serves perception, language, or control, instead of dropping tokens.

### 42. SR-VLA: Stall-Reduced VLA Execution via Predicted-Input Lookahead and Selective KV Cache Repair

**Authors:** Tao Zhang, Yi Zhong, Jinhao Ruan, Yipeng Gao, Linfeng Zhong, Youming Yang, Yuan Wang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2611.22356](https://arxiv.org/abs/2611.22356)

**Summary:** SR-VLA reduces control stalls by predicting the next observation, precomputing a speculative KV cache, and selectively repairing it when the actual input arrives.

### 43. VLA-ACL: Action-Consistent Visual Token Pruning for Efficient Vision-Language-Action Models

**Authors:** Owen Du, Yang Yue, Jie Zhang, Jiaqi Pi, Chi Bene Chen, Gao Huang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.08133](https://arxiv.org/abs/2610.08133)

**Summary:** VLA-ACL learns a lightweight action-consistency token pruning policy while keeping the base VLA frozen, avoiding both heuristic pruning and costly fine-tuning.

### 44. ActPrune: Action-Grounded Visual Token Pruning for Efficient Vision-Language-Action Models

**Authors:** Sungwon Moon, Minji Kim, Hyemin Boo, Daeun Song, Jiyoung Lee

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.08827](https://arxiv.org/abs/2611.08827)

**Summary:** Prunes image patches before the vision encoder by using the previous action chunk's predicted camera/end-effector motion as a geometric prior.

### 45. APS-VLA: Action-Guided and Future-Aware Token Pruning for Efficient Vision-Language-Action Models

**Authors:** Xiaoyang Xing, Chun-Mei Feng, Anthony Cohn, Xiaoliang Gong, Asoke Nandi

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.13030](https://arxiv.org/abs/2611.13030)

**Summary:** Trains a lightweight estimator on robot demonstrations to select which visual tokens a frozen VLA keeps, using action-level and future-aware supervision.

### 46. Beyond Attention Magnitude: Leveraging Inter-layer Rank Consistency for Efficient Vision-Language-Action Models

**Authors:** Peiju Liu, Jinming Liu, Xipeng Qiu, Xuanjing Huang

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2603.24941](https://arxiv.org/abs/2603.24941)

**Summary:** Training-free token selection that balances attention magnitude with inter-layer ranking consistency for more robust pruning.

### 47. Beyond Token Importance: Preserving Spatial Scaffolds for Efficient Vision-Language-Action Inference

**Authors:** Jiayu Chen, Shuyong Gao, Jingkai Jia, Xiaosheng Bu, Jiyuan Fu, Lingyi Hong, Kaixun Jiang, Yipan Xu, Wenqiang Zhang

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.36967](https://arxiv.org/abs/2609.36967)

**Summary:** Training-free token pruning that preserves spatial scaffolds via region budgets and farthest-point sampling, keeping 93.2% success on π0.5 with 20% of tokens.

### 48. Reducing Temporal Redundancy for Efficient Vision-Language-Action Inference

**Authors:** Yuzhou Wu, Yuxin Zheng, Muchun Niu, Yishan Yang, Tianhao Liu, hanwen kang, Jiajian Jing, Linfeng Zhang, Chuan Wen

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2607.12287](https://arxiv.org/abs/2607.12287)

**Summary:** Cuts temporal redundancy by re-encoding only dynamic scene regions and compressing diffusion sampling to a 2-step schedule.

### 49. rMuscle: Robotic Muscle Memory for Efficient Vision-Language-Action Model Inference

**Authors:** Kaijun Zhou, Zhiyang Li, Le Chen, Jinyu Gu

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.19104](https://arxiv.org/abs/2609.19104)

**Summary:** rMuscle exploits cross-execution similarity in factory tasks with a dual-phase cache that reuses visual-token outputs and neuron activation patterns to cut VLA inference latency.

### 50. Text-Vision Synergistic Token Caching: A Training-Free Framework for Efficient Vision-Language-Action Inference

**Authors:** Qianer Li, Chengjie Zhang, Jingwen Chen, Zanjia Tong, Jiyuan Zhang, Hong Zhang

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.34319](https://arxiv.org/abs/2609.34319)

**Summary:** Training-free token caching that chooses attention heads and reuse layers using text–vision information cues to keep cached visual representations stable and relevant.

### 51. When and What to Prune? Stage-Aware Visual Token Pruning for Efficient VLA

**Authors:** Tianjun Shi, Haotian Xiong, Ziyu Gong, Qi Lu, Li Li

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.05273](https://arxiv.org/abs/2610.05273)

**Summary:** A training-free pruning method that picks the layers at which to prune visual tokens based on when action-to-visual attention becomes reliable, using a dual-path keep rule.

### 52. FlowPAC: Flow-Guided Visual Pruning and Action Caching for Efficient VLA Inference

**Authors:** Jintao Cheng, Yipu Zhang, Haozhe Wang, Lin Jiang, Jiang Xu, Wei Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.28256](https://arxiv.org/abs/2611.28256)

**Summary:** FlowPAC uses task-aware optical flow as a shared signal to jointly guide visual token pruning and action caching, adapting computation to dynamic robotic scenes.

### 53. JPT-Pruner: Joint Patch-Token Pruning for Vision-Language-Action Models

**Authors:** Zhengxin Li, Chongzhen Tian, Hui Yuan, Longyue Qian, Tao Zhou, Jinglin Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.05108](https://arxiv.org/abs/2612.05108)

**Summary:** Jointly prunes image patches before the vision encoder and tokens before the LLM, predicting importance from the previous frame's attention maps.

### 54. Perception Is Enough, at the Right Scale: Scale-Adaptive Token Pruning for Vision-Language-Action Models

**Authors:** Yifeng Lin, Liuxiang Qiu, Yunfeng Chen, Tiesong Zhao

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.31954](https://arxiv.org/abs/2611.31954)

**Summary:** TauPrune-VLA is a training-free token pruning method that adapts the semantic scale of retained perception through a single temperature to match the manipulation stage.

### 55. POKE: Probe Offline, Keep Efficiently for Vision-Language-Action Models

**Authors:** Jaehyuk Lee, Yeajin Lee, Suhyun Bae, Donghun Lee

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.21033](https://arxiv.org/abs/2611.21033)

**Summary:** POKE estimates action sensitivity offline with a single backward pass and uses it for visual token pruning, avoiding the scoring-graph lock-in of online attention-based scoring.

### 56. TRIAGE: Efficient Vision-Language-Action Inference Needs Both Reuse and Pruning

**Authors:** Sooyoung Kwon, Carlee Joe-Wong, Kyunghan Lee

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.34519](https://arxiv.org/abs/2610.34519)

**Summary:** TRIAGE partitions skipped visual tokens into reuse, recompute, and prune based on KV drift, combining caching and pruning to cut VLA prefill latency by up to 48%.

### 57. VLA-InfoEntropy: A Training-Free Vision-Attention Information Entropy Approach for Vision-Language-Action Models Inference Acceleration and Success

**Authors:** Chuhang Liu, Yayun He, Zuheng Kang, Xiaoyang Qu, Jianzong Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2604.05323](https://arxiv.org/abs/2604.05323)

**Summary:** VLA-InfoEntropy uses image entropy and attention entropy to guide training-free visual token selection, aiming to improve both inference speed and task success.

---

## Quantization and Low-Bit Inference

### 58. Saliency-Aware Quantized Imitation Learning for Efficient Robotic Control

**Authors:** Seongmin Park, Hyungmin Kim, Sangwoo Kim, Wonseok Jeon, Juyoung Yang, Byeongwook Jeon, Yoonseon Oh, Jungwook Choi

**Year:** 2025 · **Citations:** 16 · **arXiv:** [2505.15304](https://arxiv.org/abs/2505.15304)

**Summary:** Quantization-aware training that up-weights saliency-identified critical states so low-bit imitation policies keep decision fidelity.

### 59. ActQuant: Sub-4-bit Action-Guided Backbone Weight-Only Quantization for Vision-Language-Action Models

**Authors:** Arash Akbari, Arman Akbari, Masih Eskandar, Qitao Tan, Yixiao Chen, Jingwu Luo, Bertha Pangaribuan, Liyun Zhang, Jennifer Dy, Geng Yuan, Xue Lin, Gaowen Liu, Stratis Ioannidis, Yanzhi Wang

**Year:** 2026 · **Citations:** 14 · **arXiv:** [2605.24011](https://arxiv.org/abs/2605.24011)

**Summary:** ActQuant is an action-guided mixed-precision post-training quantization framework that assigns sub-4-bit weight widths and action-aware scales to VLA backbones.

### 60. LiteVLA-Edge: Quantized On-Device Multimodal Control for Embedded Robotics

**Authors:** Justin Williams, Kishor Datta Gupta, Roy George, Mrinmoy Sarkar

**Year:** 2026 · **Citations:** 11 · **arXiv:** [2603.03380](https://arxiv.org/abs/2603.03380)

**Summary:** A deployment pipeline that runs a 4-bit GGUF-quantized VLA fully on a Jetson Orin via llama.cpp at about 6.6 Hz end-to-end.

### 61. HoloQ-VLA: Uniform W4A4 Quantization of Vision-Language-Action Models

**Authors:** Xinyu Wang, Mingze Li, Sicheng Lyu, Dongxiu Liu, Kaicheng Yang, Ziyu Zhao, Yufei Cui, Xiao-Wen Chang, Peng Lu

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2605.28803](https://arxiv.org/abs/2605.28803)

**Summary:** HoloQ-VLA achieves uniform W4A4 post-training quantization of both the VLA backbone and its sensitive diffusion action head by handling weight and activation outliers.

### 62. DA-PTQ: Drift-Aware Post-Training Quantization for Efficient Vision-Language-Action Models

**Authors:** Siyuan Xu, Tianshi Wang, Fengling Li, Lei Zhu, Heng Tao Shen

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2604.11572](https://arxiv.org/abs/2604.11572)

**Summary:** DA-PTQ is a drift-aware post-training quantization method that targets temporal error amplification at the vision-language-action interface to prevent kinematic drift.

### 63. HBVLA: Pushing 1-Bit Post-Training Quantization for Vision-Language-Action Models

**Authors:** Xin Yan, Zhenglin Wan, Feiyang Ye, Xingrui Yu, Hangyu Du, Yang You, Ivor Tsang

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2602.13710](https://arxiv.org/abs/2602.13710)

**Summary:** HBVLA is a VLA-tailored 1-bit binarization framework that uses a policy-aware enhanced Hessian to protect action-critical weights and curb error accumulation.

### 64. VLAQuantBench: Closed-Loop Evaluation of Post-Training Quantization for Vision-Language-Action Models

**Authors:** Jiuyi Xu, Qing Jin, Meida Chen, Song Wang, Yang Sui, Yangming Shi

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2609.25376](https://arxiv.org/abs/2609.25376)

**Summary:** VLAQuantBench provides a controlled closed-loop evaluation of VLA post-training quantization and shows, among other findings, that expanding the quantized π0.5 action-head subset can raise success from 7.0% to 70.5%.

### 65. EaqVLA: Encoding-aligned Quantization for Vision-Language-Action Models

**Authors:** Feng Jiang, Zihao Zheng, Xiuping Cui, Maoliang Li, JIayu Chen, Xiang Chen

**Year:** 2025 · **Citations:** 3 · **arXiv:** [2505.21567](https://arxiv.org/abs/2505.21567)

**Summary:** EaqVLA introduces encoding-aligned quantization to fix token misalignment that breaks existing quantization methods when applied to VLA models.

### 66. Mix-QVLA: Task-Evidence-Aware Mixed-Precision Quantization of Vision-Language-Action Models

**Authors:** Navin Ranjan, Andreas Savakis

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2606.19565](https://arxiv.org/abs/2606.19565)

**Summary:** Mix-QVLA is a task-evidence-aware mixed-precision PTQ framework that measures how quantization distorts action-token evidence at VLA functional boundaries.

### 67. FoldQuantVLA: Native Low-Bit Quantization of Vision-Language-Action Models via Consistent Folding

**Authors:** Hung T. Ho, Khanh D. Nguyen, Quang D. Nguyen, Thanh Q. Duong, Ngan Le, Meng Guo, Vien A. Ngo, An T. Le

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2609.24433](https://arxiv.org/abs/2609.24433)

**Summary:** Low-bit post-training quantization with consistent activation handling and TensorRT plugins for native 4-bit execution of backbone and action expert.

### 68. A Motion-Aware Vector Quantization Framework with Centroid Reuse for Efficient VLA Inference

**Authors:** Zhuoran Song, Haozhe Jiang, Chunyu Qi, Minnan Pei, Gang Li, Xiaoyao Liang, Haibing Guan

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2607.24148](https://arxiv.org/abs/2607.24148)

**Summary:** Accelerates VLA inference with motion-aware vector quantization that adapts precision to the robot's execution state, plus a centroid-reuse GEMM design in hardware.

### 69. CHASE-VLA: Post-Training Quantization Framework for Vision-Language-Action Models with Chunk-Aware Scale Estimation

**Authors:** Jin Hyun, Jung Gyu Min, Gyuhyun Jung, Youngjoo Lee

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.02666](https://arxiv.org/abs/2610.02666)

**Summary:** Chunk-aware PTQ that uses the previously generated action chunk and denoising step to adapt action-expert activation scales for W4A4.

### 70. Recovering Low-Bit Failures in Vision-Language-Action Policies via Quantization-Conditioned Reinforcement Learning

**Authors:** Seongmin Park, Jaewon Lee, Yujun Heo, Yoonsik Kim, Seheon Choi, Hyoung-rock Kim, Jungwook Choi

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.15675](https://arxiv.org/abs/2610.15675)

**Summary:** QCRL applies quantization-conditioned offline reinforcement learning with progress-based advantages to recover low-bit VLA performance that QAT leaves below full precision.

### 71. AGQ: Action-Guided Ultra-Low-Bit Quantization for Vision-Language-Action Models

**Authors:** Xuhong Qiu, Zhuoyu Wu, Qiawei Zheng, Wenhui Ou, Wenqi Fang, Raphaël C. -W. Phan

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.33074](https://arxiv.org/abs/2610.33074)

**Summary:** AGQ allocates matrix bit-widths under a storage budget using action sensitivity and a measured weight-recovery-cost proxy, with per-channel calibration.

### 72. DyQ-VLA: Temporal-Dynamic-Aware Quantization for Embodied Vision-Language-Action Models

**Authors:** Zihao Zheng, Hangyu Cao, Chibang Tao, Zhihao Mao, Lingyue Zhang, Maoliang Li, Jiayu Chen, Hailong Zou, Xuanzhe Liu, Donggang Cao, Hong Mei, Xiang Chen

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2603.07904](https://arxiv.org/abs/2603.07904)

**Summary:** DyQ-VLA is a temporal-dynamics-aware quantization method that models how quantization changes translation variance and rotational drift during closed-loop execution.

### 73. Hardware Acceleration of Vision-Language-Action Models with Weight Precision Rising over the Flow Steps

**Authors:** Robin Geens, Simon Haepers, Jonas Crols, Chao Fang, Marian Verhelst

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.24234](https://arxiv.org/abs/2611.24234)

**Summary:** This work accelerates memory-bound VLA action heads by raising weight precision across flow steps (2→4 bits), since later steps attenuate earlier quantization error.

### 74. Quantize by Doing: Task-Guided Mixed-Precision Quantization of Vision-Language-Action Models

**Authors:** Jiuyi Xu, Xiao Hu, Meida Chen, Song Wang, Yang Ye, Yangming Shi

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.38661](https://arxiv.org/abs/2610.38661)

**Summary:** QbD-VLA uses task success from short closed-loop evaluations to allocate mixed-precision weight and activation bit widths, accounting for interactions between VLA components.

### 75. Quantizing in the Loop: Drift-Aware Ultra-Low-Bit Vision-Language-Action Models

**Authors:** Yanlong Chen, Thongthornpatch Chamadol, Yichen Guo, Yunfei Gao, Mohan Liu, Addison Lin Wang, Yawei Li

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.30178](https://arxiv.org/abs/2611.30178)

**Summary:** LoopQ performs on-policy ultra-low-bit quantization by calibrating in the closed loop, addressing the distribution shift and flawed layer-wise proxy of standard PTQ.

### 76. SACQ: Structure-Aware Codebook Quantization for Ultra-Low-Bit Vision-Language-Action Models

**Authors:** Haesung Lee, Insu Han

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.41408](https://arxiv.org/abs/2610.41408)

**Summary:** SACQ is a structure-aware ultra-low-bit weight-only vector-codebook quantization framework that allocates precision according to downstream action effects.

### 77. Think Before You Distill: Generalization Recovery in Quantized VLAs via Selective Policy Distillation

**Authors:** Shen Ruan, Wenchang Gao, Jin Wang, Siao Liu, Zhaxizhuoma, Dongchun Ren, Xin Zheng

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.05745](https://arxiv.org/abs/2610.05745)

**Summary:** This paper shows quantized VLAs can lose robustness despite preserved in-distribution accuracy, and uses selective policy distillation to recover generalization.

### 78. Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models

**Authors:** Xuhong Qiu, Zhuoyu Wu, Qiawei Zheng, Wenhui Ou

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.41603](https://arxiv.org/abs/2611.41603)

**Summary:** This paper recovers 2-bit-weight/4-bit-activation VLA accuracy cheaply through groupwise clipping, low-rank corrections, and a frozen W4A4 teacher, folding corrections into the 2-bit codes.

---

## Distillation, Pruning, and Compact Architectures

### 79. Shallow-π: Knowledge Distillation for Flow-based VLAs

**Authors:** Boseong Jeon, Yunho Choi, Taehan Kim

**Year:** 2026 · **Citations:** 15 · **arXiv:** [2601.20262](https://arxiv.org/abs/2601.20262)

**Summary:** Shallow-π distills flow-based VLAs by aggressively reducing transformer depth in both the VLM backbone and action head (18→6 layers) for fast on-device inference.

### 80. HyperVLA: Efficient Inference in Vision-Language-Action Models via Hypernetworks

**Authors:** Zheng Xiong, Kang Li, Zilin Wang, Matthew Jackson, Jakob Foerster, Shimon Whiteson

**Year:** 2025 · **Citations:** 13 · **arXiv:** [2510.04898](https://arxiv.org/abs/2510.04898)

**Summary:** HyperVLA uses a hypernetwork to activate only a small task-specific policy at inference while retaining the capacity of a monolithic multi-task VLA during training.

### 81. Efficient Long-Horizon Vision-Language-Action Models via Static-Dynamic Disentanglement

**Authors:** Weikang Qiu, Huashuo Lei, Tinglin Huang, Rex Ying

**Year:** 2026 · **Citations:** 12 · **arXiv:** [2602.03983](https://arxiv.org/abs/2602.03983)

**Summary:** DySta disentangles visual inputs into static and dynamic tokens, storing static tokens once and reusing their KV cache through a recache gate to accelerate multi-frame long-horizon VLA inference.

### 82. A1: A Fully Transparent Open-Source, Adaptive and Efficient Truncated Vision-Language-Action Model

**Authors:** Kaidong Zhang, Jian Zhang, Rongtao Xu, Yu Sun, Shuoshuo Xue, Youpeng Wen, Xiaoyu Guo, Minghao Guo, Weijia Liufu, Liu Zihou, Kangyi Ji, Yangsong Zhang, Jiarun Zhu, Jingzhi Liu, Zihang Li, Ruiyi Chen, Meng Cao, Jingming Zhang, Shen Zhao, Xiaojun Chang, Feng Zheng, Ivan Laptev, Xiaodan Liang

**Year:** 2026 · **Citations:** 11 · **arXiv:** [2604.05672](https://arxiv.org/abs/2604.05672)

**Summary:** A1 is a fully open-source VLA framework whose budget-aware adaptive inference monitors action consistency for early termination and uses inter-layer truncated flow matching to cut backbone and action-head cost.

### 83. Don't Run with Scissors: Pruning Breaks VLA Models but They Can Be Recovered

**Authors:** Jason Jabbour, Dong-Ki Kim, Max Smith, Jay Patrikar, Radhika Ghosal, Youhui Wang, Ali Agha, Vijay Janapa Reddi, Shayegan Omidshafiei

**Year:** 2025 · **Citations:** 11 · **arXiv:** [2510.08464](https://arxiv.org/abs/2510.08464)

**Summary:** GLUESTICK is a post-pruning recovery method that restores VLA capability and safety after aggressive pruning, whose fragility the authors trace to spectral properties of VLA weights.

### 84. ActDistill: General Action-Guided Self-Derived Distillation for Efficient Vision-Language-Action Models

**Authors:** Wencheng Ye, Tianshi Wang, Lei Zhu, Fengling Li, Guoli Yang, Hengtao Shen

**Year:** 2025 · **Citations:** 9 · **arXiv:** [2511.18082](https://arxiv.org/abs/2511.18082)

**Summary:** Action-guided self-distillation that transfers any VLA's action prediction ability into a lighter, dynamically routed student model.

### 85. Environment-Aware Adaptive Pruning with Interleaved Inference Orchestration for Vision-Language-Action Models

**Authors:** Yuting Huang, Leilei Ding, Zhipeng Tang, Zenghuan Zhu, Jiajun Deng, Xinrui Lin, Shuo Liu, Haojie Ren, Jianmin Ji, Yanyong Zhang

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2602.00780](https://arxiv.org/abs/2602.00780)

**Summary:** EcoVLA (adaptive pruning) is a training-free, plug-and-play adaptive layer-pruning framework that adjusts sparsity to the evolving environment and interleaves pruning with inference orchestration.

### 86. Finetuning Vision-Language-Action Models Requires Fewer Layers Than You Think

**Authors:** Gia-Binh Nguyen, Trong-Bao Ho, Thien-Loc Ha, Khoa Vo, Philip Lund Møller, Quang T. Nguyen, Long Dinh, Tung M. Luu, Tuan Dam, Vu Duong, Trung Le, Nghi D. Q. Bui, Minh Vu, Tran Nguyen Le, An Thai Le, Ngan Le, Daniel Sonntag, James Zou, Jan Peters, Duy M. H. Nguyen, Ngo Anh Vien

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2606.20246](https://arxiv.org/abs/2606.20246)

**Summary:** Training-free structural compression that removes redundant 'twin' layers found via CKA in one forward pass, halving VLA depth.

### 87. FastOPD: On-Policy Distillation for Lightweight VLA Deployment

**Authors:** Yoojin Oh, Jeongsol Kim, Yeonwoo Seo, Jangho Park, Seonghyun Jin, Sunwoo Park, Youngmin Kim, Youngjun Jun, Kyumin Choi, Jong Chul Ye

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2610.02832](https://arxiv.org/abs/2610.02832)

**Summary:** Distills a large VLA into a compact student via on-policy distillation with a flow-map objective, for practical lightweight deployment.

### 88. Multi-Teacher On-Policy Distillation for Flow-Based Vision-Language-Action Models

**Authors:** Lichao Ni, Yuhan Liu, Pengfei Li, Guanghuan Fang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2610.21522](https://arxiv.org/abs/2610.21522)

**Summary:** This two-level on-policy distillation framework consolidates multiple specialized flow-based VLA teachers into one student using student-driven environment and action-flow states.

### 89. PolicyTrim: Boosting Intrinsic Policy Efficiency of Vision-Language-Action Models

**Authors:** Xianghui Wang, Feng Chen, Wenbo Zhang, Hua Yan, Zixuan Wang, Changsheng Li, Yinjie Lei

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2606.22540](https://arxiv.org/abs/2606.22540)

**Summary:** PolicyTrim improves intrinsic policy efficiency by lengthening the effectively executable action chunk and reducing physical steps per task, thereby cutting the total number of forward inference calls.

### 90. AnolisVLA: Lightweight Vision-Language-Action Model with Deep State Space Models for Mobile Manipulation

**Authors:** Yusuke Takagi, Motonari Kambara, Daichi Yashima, Koki Seno, Kento Tokura, Komei Sugiura

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2603.15046](https://arxiv.org/abs/2603.15046)

**Summary:** AnolisVLA is a lightweight VLA that replaces the standard transformer backbone with a deep state-space model to process multimodal sequences efficiently on resource-constrained robots.

### 91. AutoPruner: Agentic Depth Pruning for Vision-Language-Action Models

**Authors:** Tao Lin, Yikeng Chen, Qiwei Liang, Zinan Xie, Zhengtu Liang, Renjing Xu

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.23880](https://arxiv.org/abs/2610.23880)

**Summary:** AutoPruner uses an LLM agent to jointly search layer-pruning structures and recovery recipes through closed-loop experimentation within a budget.

### 92. Offline Semantic Guidance for Efficient Vision-Language-Action Policy Distillation

**Authors:** Jin Shi, Brady Zhang, Yishun Lu

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2605.16241](https://arxiv.org/abs/2605.16241)

**Summary:** Distills large VLA teachers into lightweight students using a VLM as an offline semantic supervisor providing task-phase and direction cues.

### 93. Decoupled Early Exits for Task-Dependent Compute Allocation in Flow-Matching VLAs

**Authors:** Riccardo Andrea Izzo, Rimvydas Rubavicius, Gianluca Bardaro, Subramanian Ramamoorthy, Matteo Matteucci, Alessandro Suglia

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.29382](https://arxiv.org/abs/2609.29382)

**Summary:** Adds early-exit transformers to both backbone and action expert of a flow-matching VLA so backbone depth, action-expert depth, and denoising steps can be tuned per task.

### 94. DriftOPD: Sequence-Level Reverse-KL Distillation for One-Step VLA Policies

**Authors:** Youngjun Jun, Kyumin Choi, Youngmin Kim, Seonghyun Jin, Sunwoo Park, Jangho Park, Jong Chul Ye

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.00317](https://arxiv.org/abs/2610.00317)

**Summary:** DriftOPD is a teacher-free, rollout-free sequence-level reverse-KL distillation method that turns multi-step flow action experts into one-step VLA policies.

### 95. Recovering Aggressively Pruned Vision-Language-Action Models with Offline Hidden-State Distillation

**Authors:** Chiyoung Kim, Sanghyuk Roy Choi, Minhyeok Lee

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.19579](https://arxiv.org/abs/2609.19579)

**Summary:** This work recovers aggressively pruned VLAs entirely offline by matching hidden states between width-pruned students and their teachers, avoiding online rollouts or RL.

---

## Speculative, Parallel, and One-Step Action Decoding

### 96. Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs

**Authors:** Jiahui Niu, Kefan Gu, Yucheng Zhao, Shengwen Liang, Tiancai Wang, Xing Hu, Ying Wang, Huawei Li

**Year:** 2026 · **Citations:** 18 · **arXiv:** [2605.13778](https://arxiv.org/abs/2605.13778)

**Summary:** Realtime-VLA FLASH uses a lightweight draft model, Action Expert verification, and phase-aware fallback to replace most full diffusion-VLA inference calls during replanning.

### 97. One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies

**Authors:** Shaolong Li, Lichao Sun, Yongchao Chen

**Year:** 2026 · **Citations:** 16 · **arXiv:** [2603.12480](https://arxiv.org/abs/2603.12480)

**Summary:** From-scratch self-distillation for single-step flow policies using self-consistency and self-guided regularization, with temporal warm starts.

### 98. HeiSD: Hybrid Speculative Decoding for Embodied Vision-Language-Action Models with Kinematic Awareness

**Authors:** Zihao Zheng, Zhihao Mao, Sicheng Tian, Maoliang Li, Jiayu Chen, Xinhao Sun, Zhaobo Zhang, Xuanzhe Liu, Donggang Cao, Hong Mei, Xiang Chen

**Year:** 2026 · **Citations:** 12 · **arXiv:** [2603.17573](https://arxiv.org/abs/2603.17573)

**Summary:** HeiSD combines drafter-based and retrieval-based speculative decoding with kinematic awareness to speed up embodied VLA action generation.

### 99. Mean-Flow based One-Step Vision-Language-Action

**Authors:** Yang Chen, Xiaoguang Ma, Bin Zhao

**Year:** 2026 · **Citations:** 11 · **arXiv:** [2603.01469](https://arxiv.org/abs/2603.01469)

**Summary:** A MeanFlow-based one-step VLA that removes iterative sampling for much faster action generation.

### 100. Open-Loop Planning, Closed-Loop Verification: Speculative Verification for VLA

**Authors:** Zihua Wang, Zhitao Lin, Ruibo Li, Yu Zhang, Xu Yang, Siya Mi, Xiu-Shen Wei

**Year:** 2026 · **Citations:** 11 · **arXiv:** [2604.02965](https://arxiv.org/abs/2604.02965)

**Summary:** SV-VLA pairs open-loop action-chunk planning with lightweight closed-loop speculative verification to keep the compute savings of chunking while correcting stale or erroneous actions.

### 101. ActionCache: Training-Free Acceleration for Vision-Language-Action Models with Action Caching and Refinement

**Authors:** Ryuji Oi, Hikari Otsuka, Kosuke Matsushima, Yuki Ichikawa, Masato Motomura, Tatsuya Kaneko, Daichi Fujiki

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2607.06370](https://arxiv.org/abs/2607.06370)

**Summary:** ActionCache is a training-free external cache that warm-starts flow-matching denoising from past intermediate actions, sharply reducing action-head inference latency.

### 102. Let It Be Simple: One-Step Action Generation for Vision-Language-Action Models

**Authors:** Yitong Chen, Shiduo Zhang, Jingjing Gong, Xipeng Qiu

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2606.05737](https://arxiv.org/abs/2606.05737)

**Summary:** This paper shows that VLAs can generate actions in a single step by biasing the training timestep distribution toward noise, often matching multi-step decoding on LIBERO, CALVIN, and SimplerEnv.

### 103. DFM-VLA: Iterative Action Refinement for Robot Manipulation via Discrete Flow Matching

**Authors:** Jiayi Chen, Wenxuan Song, Jiaxin Fang, Ruiqing Yin, Jingbo Wang, Shuai Chen, Jieyuan Pei, Yikai Qin, Feifan Chen, Haodong Yan, Zhide Zhong, Wen Chen, Yan Wang, Yuxiang Gao, Haoang Li

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2603.26320](https://arxiv.org/abs/2603.26320)

**Summary:** DFM-VLA uses discrete flow matching to iteratively revise all action tokens, correcting early token errors that autoregressive or one-shot discrete diffusion decoding leaves fixed.

### 104. TS-DP: Reinforcement Speculative Decoding For Temporal Adaptive Diffusion Policy Acceleration

**Authors:** Ye Li, Jiahe Feng, Yuan Meng, Kangye Ji, Chen Tang, Jiajun Fan, Xinwan Wen, Jiawei Li, Wenwu Zhu, Shu-Tao Xia, Xin Wang, Zhi Wang

**Year:** 2025 · **Citations:** 8 · **arXiv:** [2512.15773](https://arxiv.org/abs/2512.15773)

**Summary:** Brings speculative decoding to diffusion policies with a distilled drafter and an RL scheduler that adapts speculation to time-varying task difficulty.

### 105. AdaVLA: Adaptive Step Flow Matching for Training-free Acceleration of Vision-Language-Action Models

**Authors:** Sunghwan Han, Youngtae Han, Youngmin Yi

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2608.29208](https://arxiv.org/abs/2608.29208)

**Summary:** AdaVLA is a training-free adaptive flow-matching accelerator that uses trajectory curvature to reduce ODE steps and adjust MLP pruning, reporting 1.87× speedup on π0.5.

### 106. BlockVLA: Accelerating Autoregressive VLA via Block Diffusion Finetuning

**Authors:** Ruiheng Wang, Shuanghao Bai, Haoran Zhang, Badong Chen, Xiangyu Xu

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2605.13382](https://arxiv.org/abs/2605.13382)

**Summary:** BlockVLA converts a pretrained autoregressive VLA into a block discrete-diffusion policy, enabling parallel token refinement with fewer denoising evaluations and compatible KV caching.

### 107. CF-VLA: Efficient Coarse-to-Fine Action Generation for Vision-Language-Action Policies

**Authors:** Fan Du, Feng Yan, Jianxiong Wu, Xinrun Xu, Weiye Zhang, Weinong Wang, Yu Guo, Bin Qian, Zhihai He, Fei Wang, Heng Yang

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2604.24622](https://arxiv.org/abs/2604.24622)

**Summary:** CF-VLA restructures flow-based action generation into a coarse action-aware initialization followed by one local refinement step, improving the efficiency-quality trade-off.

### 108. DriftingVLA: Native One-Step Vision-Language-Action Generation via Per-Dimension Temporal Drifting

**Authors:** Yuxuan Gao, Shiqi Zhang, Yedong Shen, Yifan Duan, Wenhao Yu, Xin Zhang, Siyuan Cao, Jiajun Deng, Yanyong Zhang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2608.29749](https://arxiv.org/abs/2608.29749)

**Summary:** DriftingVLA learns a direct noise-to-action-chunk mapping with a distribution-drifting objective and per-dimension temporal drifting, enabling native one-step action generation.

### 109. IMLE-VLA: Fast Single-Step Action Generation for Vision-Language-Action Policies

**Authors:** Kian Hosseinkhani, Qinhe Peng, George Shramko, Mehran Aghabozorgi, Jianing Qian, Tristan Engst, Alireza Moazeni, Dinesh Jayaraman, Ke Li

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2609.10915](https://arxiv.org/abs/2609.10915)

**Summary:** Replaces π0.5's iterative action head with a single-step generator trained by conditional IMLE, raising inference frequency 3.67x.

### 110. Deltoris: Enabling Real-time VLA Inference in Embodied AI via Bit-level Sparsity and Speculative Inference

**Authors:** Zheng Liu, Zeyu Guo, Zihan Liu, Anbang Wu, Han Zhao, Fangxin Liu, Zhezhi He, Yinhe Han, Jingwen Leng, Minyi Guo, Yiming Gan, Yu Feng

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2608.04428](https://arxiv.org/abs/2608.04428)

**Summary:** Deltoris is an algorithm-hardware co-design that exploits temporal bit-sparsity and speculative inference to run diffusion-based VLAs at 50–200 Hz on edge devices.

### 111. Fewer Steps, Better Actions: Rethinking Flow-Matching Inference for VLA Policies

**Authors:** Zhipeng Tang, Xinda Chen, Weining Rao, Xiao Li, Wenting Tan, Yuning Wang, Xiao Shi, Xiaofang Zhao

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2609.21216](https://arxiv.org/abs/2609.21216)

**Summary:** Coda reallocates part of the flow-matching integration budget to a single learned endpoint corrector trained with demonstration supervision, improving actions at fewer denoising steps.

### 112. PACT-VLA: Speculative Action-Chunk Verification with Pre-Commit Observations

**Authors:** Yixiang Zhu, Ruilong Wu, Yonghao Chen, Jiaxiang Zou, Yusong Hu, Xinyu Chen

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2610.28019](https://arxiv.org/abs/2610.28019)

**Summary:** PACT-VLA verifies multiple speculative action chunks against pre-commit observations, selecting one with fresher scene information while keeping the executed sequence continuous.

### 113. PaceVLA: Adaptive Temporal Action Quantization in Vision-Language-Action Models

**Authors:** Hojin Jeon, Jimin Lee, Taekwan Kim, Nayoung Oh, Taeyoung Kim, Myungkyu Koo, Jinmo Koo, Joonwoo Ahn, Jinwoo Shin

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.25961](https://arxiv.org/abs/2610.25961)

**Summary:** PaceVLA adaptively quantizes actions in time, aggregating consecutive low-level actions into coarser ones to reduce the number of control steps and execution time.

### 114. Algorithm-Architecture Co-Design for Efficient VLA Inference via Speculative Inference and Verification

**Authors:** Chunyu Qi, Zhuoran Song, Jian Weng, Haozhe Jiang, Xueyuan Liu, Naifeng Jing, Guanghui He, Xiaoyao Liang, Haibing Guan

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2608.15636](https://arxiv.org/abs/2608.15636)

**Summary:** SpecVLA pairs a small quantized verification model with a state-aware execution scheme and heterogeneous hardware to trade off action length, latency, and reliability.

### 115. EdgeWAM: An Efficient One-Step World Action Model for Low-Cost Edge Device Manipulation

**Authors:** Dake Zhong, Choo Sin Wai, Jingye Zhang, Zhifang Liu, Siyao Xiao, Zirong Ding, Yuhong Zhang, Kangjie Chen, Dongbin Zhang, Guorui Song, Guocun Wang, Peng Jiao, Haoqian Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.08581](https://arxiv.org/abs/2612.08581)

**Summary:** Replaces the iterative action DiT of a world action model with a kinematics-aware one-step decoder so bimanual manipulation runs on a low-cost Jetson edge device.

### 116. Efficient VLA Inference via Retrieval-Based Speculation and Hardware Acceleration

**Authors:** Zhengyang Cheng, He Zhu, Zeyu Guo, Zihan Liu, Anbang Wu, Yiming Gan, Jingwen Leng, Yu Feng, Minyi Guo

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.11098](https://arxiv.org/abs/2611.11098)

**Summary:** Zora combines retrieval-based speculative decoding with hardware acceleration, using a lightweight RAG drafter instead of a neural draft model to speed up autoregressive VLA inference on edge devices.

### 117. Speculative Action Generation for World Action Models

**Authors:** Lingkun Xiu, Xiaobo Wang, Bingwen Wei, Ruoyu Zhao, Jiahong Ning, Maoqing Li, Renquan Wan, Xiao-Ping Zhang, Jincheng Yu, Xinlei Chen

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.36009](https://arxiv.org/abs/2611.36009)

**Summary:** Plug-and-play speculative sampling that performs multiple denoising steps per action-DiT call in world action models without extra training.

### 118. TrailBlazer-R: Speculative Decoding for Autoregressive Vision-Language-Action Models in Robotics

**Authors:** Haibo Hu, Weilan Wang, Qiao Li, Nan Guan, Chun Jason Xue

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.36064](https://arxiv.org/abs/2611.36064)

**Summary:** TrailBlazer-R uses lightweight non-autoregressive drafters that propose translational, rotational, and grasp-timing action paths for parallel speculative verification by a frozen autoregressive VLA.

### 119. VSpark: Speculative Decoding for Autoregressive Vision-Language-Action Models

**Authors:** Suho Yoo, Youngjoon Jang, Hyebin Cho, Taeyeop Lee, Jaewook Jeong, Joon Son Chung

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.22666](https://arxiv.org/abs/2611.22666)

**Summary:** VSpark improves speculative decoding for autoregressive VLAs with noise-calibrated draft rollouts, hidden-feature alignment, and reuse of rejected-draft continuations, yielding 1.28–2.10× lossless speedups.

---

## Flow-Matching and Diffusion Acceleration

### 120. FLASH: Efficient Visuomotor Policy via Sparse Sampling

**Authors:** Jiaqi Bai, Jindou Jia, Yuxuan Hu, Gen Li, Xiangyu Chen, Tuo An, Kuangji Zuo, Jianfei Yang

**Year:** 2026 · **Citations:** 13 · **arXiv:** [2605.15492](https://arxiv.org/abs/2605.15492)

**Summary:** Represents actions as Legendre polynomial trajectories under sparse sampling so one inference covers a longer horizon.

### 121. Reflex: Real-Time Vision-Language-Action Control through Streaming Inference

**Authors:** Yuanchun Guo, Bingyan Liu

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2607.14695](https://arxiv.org/abs/2607.14695)

**Summary:** Reflex exploits the timestep-invariance of flow-matching perception encoders to enable KV-cached streaming inference without the quadratic recomputation or incorrect cache reuse that plagues real-time flow VLAs.

### 122. ElegantVLA: Learning When to Think for Efficient Vision-Language-Action Models

**Authors:** Ye Li, Huanan Liu, Kangye Ji, Yuan Meng, Jiajun Fan, Yuansong Wang, Shiyu Qin, Chenglei Wu, Shu-Tao Xia, Zhi Wang

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2605.29438](https://arxiv.org/abs/2605.29438)

**Summary:** ElegantVLA learns when to think, allocating computation non-uniformly across control steps according to their reasoning demands instead of applying fixed acceleration rules.

### 123. ReactVLA: Fast and Lightweight Reactive Robot Manipulation via Improved Mean Flow Action Generation

**Authors:** Yanzhao Guo, Wenkai Chen, Jianwei Zhang

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2606.14255](https://arxiv.org/abs/2606.14255)

**Summary:** Combines an improved Mean Flow action generator (one-to-few steps) with attention residual routing for a fast, lightweight reactive VLA.

### 124. VLA-Rolling: Fewer Denoising Steps, Better Control via Adaptive Action Reuse

**Authors:** Sicheng He, Yi Pan, Qiuting Yu, Jiaming Huang, Qi Lu, Shuyan Wu, Hongyan Feng, Xuanyu Liu, Jun Zhang, Jie Zhang, Wenqi Zhang, Xuhong Zhang, Jianwei Yin

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2610.25043](https://arxiv.org/abs/2610.25043)

**Summary:** Reuses action tails from previous chunks with confidence-guided renoising, reducing denoising steps for π0.5, SmolVLA, and others.

### 125. Barrier-Constrained Guidance For Real-time Asynchronous VLA Execution

**Authors:** Wenbo Yu, Jifan Li, Wenke Xia, Yuchen Li, Yizhuo Zhang, Pei Ren, Zhengping Che, Di hu

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2610.14997](https://arxiv.org/abs/2610.14997)

**Summary:** FreeBar is a training-free barrier-constrained guidance plugin that aligns asynchronously generated action chunks with the committed action stream at marginal extra inference cost.

### 126. REACT: Rolling Denoising and Dual Decoupling for Reactive Robot Control with VLA Models

**Authors:** Houlong Xiong, Zhenqi Qiu, Zechen Wang, Suohang Zhang, Yiyu Ren, Wanting Xu, Hongfei Niu, Chengyang He, Ge Sun, Ran Cheng, Qian Zhu

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.12007](https://arxiv.org/abs/2610.12007)

**Summary:** REACT maintains a persistent action buffer with staggered flow timesteps and rolling denoising, making chunked flow-based VLAs more reactive without regenerating chunks from scratch.

### 127. FASA: Feedback-Aware Sampling Adaptation for Efficient Diffusion-Based VLA Models

**Authors:** Yuchen Han, Jianhan Wu, Xiaoyang Qu, Lingwei Kong, Shiyi Li, Jianzong Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.19475](https://arxiv.org/abs/2609.19475)

**Summary:** FASA adapts diffusion sampling schedules to feedback and dynamic workload variance, avoiding expensive retraining or static pruning for efficient diffusion-VLA inference.

### 128. Imagine the Future, Internalize the Gist: Efficient VLA Reasoning via Internalized Spatiotemporal Imagination

**Authors:** Shenglan Li, Zhendong Mi, Hengyi Zhu, Jingwu Luo, Chun Kit Chan, Geng Yuan, Yanzhi Wang, Pu Zhao, Shaoyi Huang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.02626](https://arxiv.org/abs/2610.02626)

**Summary:** IG-VLA internalizes future scene imagination in latent visual space, gaining the benefit of spatiotemporal reasoning without pixel-level video generation at inference.

### 129. MambaAct: Efficient Mamba Action Experts for Flow-Matching Vision-Language-Action Models

**Authors:** Khuyen Pham, Tran Nguyen Le, Edoardo Fazzari, Cesare Stefanini

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.22951](https://arxiv.org/abs/2610.22951)

**Summary:** MambaAct replaces the transformer action expert of π0.5 with a compact Mamba-based expert that models dependencies across the noisy action sequence more efficiently.

### 130. Stochastic Self-Distillation for Flow-Based Vision-Language-Action Models

**Authors:** Jingru Guo, Alessandra Russo, Joey Bose, Christos Ziakas

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.20460](https://arxiv.org/abs/2611.20460)

**Summary:** Self-distills a flow-matching action head into a stochastic one-step policy, cutting latency while enabling likelihood-based RL post-training.

### 131. Toward Real-Time VLAs: Stage-Aware Two-Step Flow Denoising and System-Level Evaluation

**Authors:** Di Wu, Rongtian Shen, Ping Liu, Yan Shen, Zhenhan Yin, Shun Zuo, Xuhua Chen, He Zheng, Lingfeng Zhang, Jiangning Zhang, Tao Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.39822](https://arxiv.org/abs/2609.39822)

**Summary:** This paper characterizes end-to-end VLA latency and proposes stage-aware two-step flow denoising, showing flow velocity is stable early and needs correction mainly near the endpoint.

---

## Asynchronous, Streaming, and Real-Time Execution

### 132. Asynchronous Fast-Slow Vision-Language-Action Policies for Whole-Body Robotic Manipulation

**Authors:** Teqiang Zou, Hongliang Zeng, Yuxuan Nong, Yifan Li, Kehui Liu, Haotian Yang, Xinyang Ling, Xin Li, Lianyang Ma

**Year:** 2025 · **Citations:** 18 · **arXiv:** [2512.20188](https://arxiv.org/abs/2512.20188)

**Summary:** DuoCore-FS is a truly asynchronous fast-slow VLA framework with a high-frequency action pathway and a slow VLM reasoning pathway for whole-body manipulation.

### 133. FutureRTC: Real-Time Robot Execution with Anticipatory-Conditioned Action Chunking

**Authors:** Hai Jiang, Yixian Zou, Binbin Liang, Boqian Liu, Fanman Meng, Shuaicheng Liu

**Year:** 2026 · **Citations:** 18 · **arXiv:** [2607.24008](https://arxiv.org/abs/2607.24008)

**Summary:** Plug-and-play asynchronous control that predicts execution-time observations and states so chunks are conditioned on the future.

### 134. Understanding Asynchronous Inference Methods for Vision-Language-Action Models

**Authors:** Ayoub Agouzoul

**Year:** 2026 · **Citations:** 15 · **arXiv:** [2605.08168](https://arxiv.org/abs/2605.08168)

**Summary:** This single-author study systematically compares four asynchronous VLA inference methods (IT-RTC, TT-RTC, VLASH, and A2C2) under controlled codebases, policies, and protocols.

### 135. Reflex: Enabling Fast and Predictive Vision-Language-Action Models for Reaction-Critical Manipulation

**Authors:** Yuxuan Chen, Wanruo Zhang, Xiao Li

**Year:** 2026 · **Citations:** 14 · **arXiv:** [2608.14379](https://arxiv.org/abs/2608.14379)

**Summary:** ReflexBench and ReflexVLA target reaction-critical manipulation, evaluating VLAs under configurable latency and synchronous/asynchronous inference with an efficient policy designed without large-scale robot pretraining.

### 136. FlashVLA: Streaming Action Decoding for Fast and Asynchronous VLA Inference

**Authors:** Zekai Li, Jiaming Tang, Zhijian Liu

**Year:** 2026 · **Citations:** 13 · **arXiv:** [2608.27384](https://arxiv.org/abs/2608.27384)

**Summary:** FlashVLA unifies streaming flow-matching action decoding with temporally consistent asynchronous execution to reduce latency without unstable replanning.

### 137. EagleVLA: Towards Onboard Real-Time Robot Control via Foresight-Aligned Asynchronous Inference

**Authors:** Zebin Yang, Qi Wang, Yunhe Wang, Xiurui Guo, Bo Yu, Shaoshan Liu, Jiafeng Xu, Hao Dong, Meng Li

**Year:** 2026 · **Citations:** 10 · **arXiv:** [2607.12659](https://arxiv.org/abs/2607.12659)

**Summary:** Makes asynchronous onboard VLA control work by predicting future scene representations so the action expert plans for when actions will actually execute, plus confidence-based scheduling.

### 138. Acting While Understanding: Asynchronous Semantic-Action Decoupling for Real-Time Vision-Language-Action Models

**Authors:** Shenhao Yan, Ge Wang, Qi Liu, Weilin Meng, Jiahao Yang, Chengsi Yao, Fan Feng, Xiaoguang Ma, Yiming Zhao, Yatong Han

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2606.15285](https://arxiv.org/abs/2606.15285)

**Summary:** This framework decouples a low-frequency semantic-understanding module from a high-frequency action module so existing VLAs can act continuously without repeated full-model inference.

### 139. Latent Bridge: Feature Delta Prediction for Efficient Dual-System Vision-Language-Action Model Inference

**Authors:** Yudong Liu, Yuan Li, Zijia Tang, Yuxi Zheng, Yueqian Lin, Qinsi Wang, Yi Li, Shuangjun Liu, Shuai Zhang, Taotao Jing, Dashan Gao, Ning Bi, Jingwei Sun, Yiran Chen, Hai Li

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2605.02739](https://arxiv.org/abs/2605.02739)

**Summary:** Latent Bridge predicts VLM feature or KV-cache deltas between timesteps, letting the action head run while the expensive backbone is invoked only periodically; it is demonstrated on GR00T and π0.5.

### 140. DiscreteRTC: Discrete Diffusion Policies are Natural Asynchronous Executors

**Authors:** Pengcheng Wang, Kaiwen Hong, Chensheng Peng, Katherine Driggs-Campbell, Masayoshi Tomizuka, Chenfeng Xu, Chen Tang

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2604.25050](https://arxiv.org/abs/2604.25050)

**Summary:** Shows discrete diffusion policies support asynchronous inpainting natively, giving simpler and faster real-time chunking than continuous RTC.

### 141. OGPO: One-Step Generative Policy Optimization for Real-Time Robot Control

**Authors:** Guowei Zou, Haitao Wang, Hejun Wu, Yukun Qian, Yuhang Wang, Weibing Li

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2601.20701](https://arxiv.org/abs/2601.20701)

**Summary:** A framework for distillation-free one-step generative policies followed by on-policy RL fine-tuning for real-time robot control.

### 142. Accelerating VLA Inference with Perturbation Informed Execution

**Authors:** Jehun Lee, Hajun Lee, Jimin Ryu, Youhan Lee, Beomseok Kang, Jonghyun Choi, Jae-Joon Kim

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2610.19656](https://arxiv.org/abs/2610.19656)

**Summary:** PICES is a training-free method that jointly selects an action chunk and its execution horizon from perturbed samples, amortizing VLA inference over more actions while preserving precision.

### 143. Action ControlNet: A Lightweight Delay-Aware Adapter for Smooth Asynchronous Control in Vision-Language-Action Models

**Authors:** Tiecheng Guo, Meng Guo

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2606.25985](https://arxiv.org/abs/2606.25985)

**Summary:** A small delay-aware adapter that conditions a frozen action head on the already-executed motion suffix for smooth asynchronous chunk transitions.

### 144. BLURR: A Boosted Low-Resource Inference for Vision-Language-Action Models

**Authors:** Xiaoyu Ma, Zhengqing Yuan, Zheyuan Zhang, Kaiwen Shi, Lichao Sun, Yanfang Ye

**Year:** 2025 · **Citations:** 4 · **arXiv:** [2512.11769](https://arxiv.org/abs/2512.11769)

**Summary:** BLURR is a lightweight, retraining-free inference wrapper for π0 that combines an instruction-prefix KV cache, mixed-precision execution, and a single-step rollout schedule.

### 145. React When You Need To: Event-Triggered Asynchronous Inference for VLA Policies

**Authors:** Yansong Wu, Huaqing Li, Tianding Hou, Lingyun Chen, Alois Knoll

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2609.22587](https://arxiv.org/abs/2609.22587)

**Summary:** This method replaces fixed-gap asynchronous VLA inference with event-triggered scheduling that adapts the inference gap to observed scene changes, improving reactivity while preserving motion consistency.

### 146. Fast-VLA: You Only Think Once for Robot Manipulation

**Authors:** Kehong Gong, Guanli Hou, Xiaoxu Zheng, Qi Wang, Mingxi Xu, Anbang Zhai, Xiaoyu He, Mingyuan Zhang, Michael Bi Mi

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2610.21389](https://arxiv.org/abs/2610.21389)

**Summary:** Fast-VLA invokes a frozen 4B VLM once per episode to build fixed multi-layer KV task memory, then uses a lightweight online actor to retrieve context and predict chunks without re-running the foundation model.

### 147. Coupling Execution Horizon and Sampling Depth in Flow-Matching VLA Policies

**Authors:** Jiabing Yang, Yuan Xu, Yixiang Chen, Qisen Ma, Peiyan Li, Kai Wang, Chenhang Cui, Tao Yu, Zichen Wen, Wen Ye, Bowen Fang, Ziheng He, Xiangnan Wu, Yingda Li, Yan Huang, Liang Wang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.32102](https://arxiv.org/abs/2610.32102)

**Summary:** Couples execution horizon with the number of sampling steps in flow VLAs (π0, π0.5, GR00T) to lower latency and raise success without training.

### 148. Leap-VLA: High-Rate Robot Control from a Low-Rate VLM Backbone

**Authors:** Lin Yang, Yunjie Shen, Zheyu Li, Zhenjie Tian, Yongli Wang, Dongze Huang, Weiqi Wang, Yucheng Zhu, Zhaoquan Jiang, Guofeng Xie, Peigen Fang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2611.01011](https://arxiv.org/abs/2611.01011)

**Summary:** Leap-VLA runs a VLM as a low-frequency semantic anchor with a cached context while a high-frequency flow-matching expert consumes fresh compact visual features.

### 149. SparkVLA: Stop-Aware Hierarchical VLA with Adaptive Action Chunking for Long-Horizon Manipulation

**Authors:** Xunyao Lei, Renjun Wu, Tianlin Huo, Xuesong Li

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2608.16172](https://arxiv.org/abs/2608.16172)

**Summary:** SparkVLA jointly decides when to terminate a subtask and how long to execute the resulting action chunk, adapting chunk length at re-observation points to reduce inference calls.

### 150. Catch Me If You Can: Real-Time Feedback Denoising for Responsive VLAs

**Authors:** Yiheng Ji, Xingru Zhou, Luis Sentis, Mingyo Seo

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.21022](https://arxiv.org/abs/2609.21022)

**Summary:** Keeps the final denoising step as a high-frequency feedback interface so each action is corrected with the latest observation before execution.

### 151. Decoupled Asynchronous System for Humanoids (DASH): Latency-Agnostic Scaling of Vision-Language-Action Models for Humanoid Manipulation

**Authors:** Bingzhang Wang, Nathan Zhao, Jialeng Ni, Jiayin Zheng, Yin Zhang, Kehua Chen, Jian Yao

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.11854](https://arxiv.org/abs/2611.11854)

**Summary:** DASH decouples a slow VLM from a fast flow-matching action head into concurrent processes so that humanoid control rate is set by the action head, independent of backbone size.

### 152. RAVEL: Asynchronous Rolling Inference for Flow-Based Vision-Language-Action Models

**Authors:** Yuhan Chen, Ke Yu, Pengfei Liu, Shuxun Wang, Yi Yang, Linchao Zhu

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.34170](https://arxiv.org/abs/2609.34170)

**Summary:** Decouples VLM encoding from rolling action generation so the action expert of a flow VLA runs continuously with a fast observation pathway.

### 153. Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment

**Authors:** Moritz Zoellner, Reece O'Mahoney, Ioannis Havoutis, Rohan Paleja

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.36540](https://arxiv.org/abs/2609.36540)

**Summary:** Shows asynchronous execution can change a flow policy's action distribution and restores reactivity by aligning async outputs with the original VLA's distribution.

### 154. Real-Time Execution with Autoregressive Policies

**Authors:** Sangkyu Lee, Seohyeon Park, Tackgeun You, Avi Caciularu, Idan Szpektor, Hwasup Lim, Youngjae Yu

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2606.13355](https://arxiv.org/abs/2606.13355)

**Summary:** Shows autoregressive policies can match or beat flow-matching policies in real-time execution with better task completion speed.

### 155. Same Path, Less Time: Training-Free Fast Execution of Vision-Language-Action Models under Inference Latency

**Authors:** Fuyi Chen

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.01390](https://arxiv.org/abs/2611.01390)

**Summary:** A training-free execution layer for action-chunking policies that preserves the planned path while re-timing motion to compensate for inference latency.

### 156. What Makes a VLA Reactive? A Study of Execution Strategies for Dynamic Manipulation

**Authors:** Zhuoyue Li, Zhendong Han, Pankhuri Vanjani, Wenting Li, Rudolf Lioutikov

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.15491](https://arxiv.org/abs/2611.15491)

**Summary:** This empirical study with π0.5 varies prediction and execution horizons and synchronous versus asynchronous inference to identify what makes a VLA reactive in dynamic manipulation.

### 157. HybridFlow: A 2-NFE Generative Policy for Real-Time Robotic Manipulation

**Authors:** Zhenchen Dong, Fulin Chen, Jinna Fu, Jiaming Wu, Qingran Wu, Shengyuan Yu, Hongyu Yu, Yide Liu

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2602.13718](https://arxiv.org/abs/2602.13718)

**Summary:** A 2-function-evaluation policy that does a MeanFlow global jump, renoises, and locally refines for real-time manipulation.

### 158. RTPolicy: Real-Time (32.9 Hz) Multi-View Visuomotor Policy for Robotic Manipulation on Edge Devices

**Authors:** Xianbao Hou, Zehao Ni, Yonghao He, Lingfeng Qian, Xin Shi, Hu Su, Wei Sui, Cong Yang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.41625](https://arxiv.org/abs/2610.41625)

**Summary:** A multi-view visuomotor policy using view-aware fusion and visual compression to run flow-matching control at 32.9 Hz on edge devices.

### 159. Urgent Actions Go First: Urgency-Aware Denoising for Real-Time VLA Control

**Authors:** Zibo Wang, Haochen Han, Pengzhen Ren, Mingtong Dai, Fangming Liu

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.37772](https://arxiv.org/abs/2609.37772)

**Summary:** Releases urgent near-term actions early during denoising and corrects later actions, improving action availability latency up to 1.89x.

---

## Test-Time Compute, Adaptation, and Verification

### 160. Towards Deploying VLA without Fine-Tuning: Plug-and-Play Inference-Time VLA Policy Steering via Embodied Evolutionary Diffusion

**Authors:** Zhuo Li, Junjia Liu, Zhipeng Dong, Tao Teng, Quentin Rouxel, Darwin Caldwell, Fei Chen

**Year:** 2025 · **Citations:** 18 · **arXiv:** [2511.14178](https://arxiv.org/abs/2511.14178)

**Summary:** VLA-Pilot steers a frozen pretrained VLA at inference time with embodied evolutionary diffusion, improving zero-shot deployment without fine-tuning or additional demonstrations.

### 161. τ₀-VLA: a Hierarchical Robot Foundation Model with World-Model-Guided Test-Time Computation

**Authors:** Xiaowei Cai, Yunuo Cai, Bingao Chen, Jingxiao Chen, Zhi Chen, Siyuan Feng, Tengyu Hou, Jingshun Huang, Han Jiang, Runkun Ju, Dong Li, Mingxiang Li, Shaowei Li, Xinchen Li, Yifan Li, Yi Liu, Zhongyuan Liu, Jianlan Luo, Junwen Miao, Ruiqi Ni, Buqing Nie, Mingjie Pan, Xinlin Ren, Jianheng Song, Jiaxu Wang, Peiqi Wang, Sen Wang, Xiaoyan Wang, Dafeng Wei, Dongming Wu, Pengwei Xie, Pu Yang, Hangjian Ye, Xiangyu Yue, Jinyu Zhang, Qinglin Zhang, Xueyong Zhao, Pengfei Zhou, Yue Zhou

**Year:** 2026 · **Citations:** 17 · **arXiv:** [2608.16885](https://arxiv.org/abs/2608.16885)

**Summary:** τ0-VLA is a hierarchical robot foundation model that spends extra test-time computation, guided by a world model, on difficult or consequential high-level subtask decisions.

### 162. TTT-VLA: Test-Time Latent Prompt Optimization for Vision-Language-Action Models

**Authors:** Wenbo Zhang, Jianxiong Li, Shuai Yang, Sijin Chen, Jiajun Liu, Lingqiao Liu, Xiao Ma

**Year:** 2026 · **Citations:** 11 · **arXiv:** [2606.03127](https://arxiv.org/abs/2606.03127)

**Summary:** TTT-VLA performs test-time training by optimizing a latent prompt from interaction, adapting the steering interface to deployment distribution shifts without external guidance.

### 163. ELASTIC: Efficiently Learning to Adaptively Scale Test-Time Compute for Generative Control Policies

**Authors:** Andrew Zou Li, Gokul Swamy, Yonatan Bisk, Andrea Bajcsy

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2606.31132](https://arxiv.org/abs/2606.31132)

**Summary:** Learns state-dependent test-time compute schedules (denoising steps and parallel samples) for generative control policies via a meta-policy trained with RL.

### 164. QPILOTS: Efficient Test-Time Q-Steering for Flow Policies

**Authors:** Yifan Ruan, Chenyang Cao, Andreas Burger, Ali Pesaranghader, Kaveh Kamali, Jaehong Kim, Nandita Vijaykumar, Alan Aspuru-Guzik, Igor Gilitschenski, Nicholas Rhinehart

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2606.14801](https://arxiv.org/abs/2606.14801)

**Summary:** Steers flow policies at inference with a critic evaluated on projected clean actions, improving behavior without modifying the policy.

### 165. INSIGHT: INference-time Sequence Introspection for Generating Help Triggers in Vision-Language-Action Models

**Authors:** Ulas Berk Karli, Ziyao Shangguan, Tesca FItzgerald

**Year:** 2025 · **Citations:** 7 · **arXiv:** [2510.01389](https://arxiv.org/abs/2510.01389)

**Summary:** INSIGHT uses token-level uncertainty from π0-FAST at inference time to train compact classifiers that decide when a VLA should ask a human for help.

### 166. VisualThink-VLA: Visual Intermediate Reasoning for Effective and Low-Latency Vision-Language-Action Policies

**Authors:** Mingjian Gao, Wenqiao Zhang, Yuqian Yuan, Yang Dai, Binhe Yu, Zheqi Lv, Haoyu Zheng, Jiaqi Zhu, Zhiqi Ge, Zixuan Wan, Siliang Tang, Yueting Zhuang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2605.30011](https://arxiv.org/abs/2605.30011)

**Summary:** VisualThink-VLA replaces latency-heavy textual chain-of-thought with a compact visual-evidence interface that preserves spatial precision for low-latency action prediction.

### 167. DiVeR: Decision-Critical Verifier Learning for VLA Test-Time Scaling

**Authors:** Seongheon Park, Heecheol Kim, Shulin Tian, Lilika Makabe, Namiko Saito, Katsushi Ikeuchi, Sharon Li, Yasuyuki Matsushita

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2610.04933](https://arxiv.org/abs/2610.04933)

**Summary:** DiVeR learns a decision-critical verifier that focuses test-time scaling on states where candidate actions are actually distinguishable, improving VLA success per sample.

### 168. MPCoT: Reward-Guided Multi-Path Latent Reasoning for Test-Time Scalable Vision-Language-Action

**Authors:** Boyang Zhang, Lianlei Shan

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2606.06245](https://arxiv.org/abs/2606.06245)

**Summary:** MPCoT performs reward-guided multi-path latent reasoning with configurable depth and width, adding inference-time deliberation to VLA policies without textual chain-of-thought latency.

### 169. Reasoning Without Inference Cost: Latent Semantic Scaffolding for Robot VLA Policies

**Authors:** Andrew Ting Yan Li, Zhuo Li, Zhelin Yang, Zhipeng Dong, Quentin Rouxel, Fei Chen

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2609.04893](https://arxiv.org/abs/2609.04893)

**Summary:** Latent Semantic Scaffolding injects physical-reasoning supervision into VLA action-token training so reasoning benefits remain at deployment without generating reasoning tokens or future rollouts.

### 170. SITCOM: Scaling Inference-Time COMpute for VLAs

**Authors:** Ayudh Saxena, Harsh Shah, Sandeep Routray, Rishi Rajesh Shah, Esha Pahwa

**Year:** 2025 · **Citations:** 2 · **arXiv:** [2510.04041](https://arxiv.org/abs/2510.04041)

**Summary:** SITCOM scales inference-time compute for VLAs with model-based rollouts and reward-based trajectory selection, borrowing from model-predictive control to reduce compounding errors.

### 171. CrossVLA: Cross-Paradigm Post-Training and Inference Optimization for Vision-Language-Action Models

**Authors:** Zhi Liu

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2605.21854](https://arxiv.org/abs/2605.21854)

**Summary:** CrossVLA empirically studies DPO-style post-training across discrete-autoregressive and flow-matching VLA paradigms such as OpenVLA and π0.5.

### 172. Fast and Accurate: An Adaptive VLA Inference Framework through Environment-aware Model Selection

**Authors:** Yuewei Sun, Lang Qin, Zechuan Tian, Jingwen Li, Guiqin Wang, Shengzeng Huo, Wenxin Ren, Tao Fang, Xiaochen Zhang, Guanqing Deng, Xiang Wang, Xiaowen Dong, Qinghai Guo, Yuxin Ma

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2608.06434](https://arxiv.org/abs/2608.06434)

**Summary:** Switches between a large deliberative VLA and a lightweight reactive model via RL-based environment-aware selection.

### 173. PlanDiv: Test-Time Scaling with Latent Plans for Vision-Language-Action Models

**Authors:** Hanbo Zhang, Lianlei Shan, Liuhaichen Yang, Zezhi Tang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.20010](https://arxiv.org/abs/2611.20010)

**Summary:** PlanDiv makes test-time action candidates differ by latent plan rather than noise, decoding one chunk per plan from a shared backbone and selecting by likelihood.

### 174. Scaling Gain Estimator: Learning to Allocate Test-Time Compute Dynamically for Vision-Language-Action Models

**Authors:** Yangchenchen Jin, Yuning Han, Yudong Liu, Yunze Man, Lin Duan, Tamer Kahveci, Hongxu Yin, Jingwei Sun

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.02941](https://arxiv.org/abs/2612.02941)

**Summary:** The Scaling Gain Estimator learns when test-time scaling is worth applying at a given action step, avoiding the cost of sampling and verifying candidates everywhere.

---

## Benchmarks, Surveys, and Evaluation

### 175. Survey of Vision-Language-Action Models for Embodied Manipulation

**Authors:** Haoran Li, Yuhui Chen, Wenbo Cui, Weiheng Liu, Kai Liu, Mingcai Zhou, Zhengtao Zhang, Dongbin Zhao

**Year:** 2025 · **Citations:** 18 · **arXiv:** [2508.15201](https://arxiv.org/abs/2508.15201)

**Summary:** This survey reviews vision-language-action models for embodied manipulation, covering architecture evolution, training, data, and open challenges.

### 176. VLA-HWBench: Where the Time Goes When VLA Models Run on Edge Hardware

**Authors:** Borui Xu, Hongshi Tan, Wenqi Jiang, Bingsheng He, Ming Wu, Jason Zeng, Michael Heinrich

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2610.34717](https://arxiv.org/abs/2610.34717)

**Summary:** Benchmarks 18 VLAs on edge hardware with stage-level breakdowns, showing action-generation strategy matters more than model size for latency.

### 177. VLALagBench: Understanding When and Why VLA Inference Latency Matters

**Authors:** Qi Wen, Borui Xu, Hussein Amro, Hongshi Tan, Hanmin Lin, Chaoyi Ruan, Shanghao Liu, Gang Yang, Yuejiang Liu, Jiafei Duan, Bingsheng He, Jason Clemons, Christos Kozyrakis, Wenqi Jiang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2611.03103](https://arxiv.org/abs/2611.03103)

**Summary:** VLALagBench is a benchmark showing that even 100 ms of VLA inference latency can nearly halve success on moving targets, with sensitivity varying by task, object speed, execution mode, and policy.

### 178. What Makes an Efficient VLA? Navigating Action-Head Design, Scaling, and Latency

**Authors:** Luoyang Sun, Guoyang Xia, Fengfa Li, Lei Ren, Xinyu Cui, Haifeng Zhang, Fangxiang Feng, Kaike Zhang, Kun Zhan, Yan Xie, Jun Wang, Cheng Deng

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2609.13984](https://arxiv.org/abs/2609.13984)

**Summary:** Studies action-head design, scaling, and latency trade-offs, yielding EffVLA, a compact model matching strong open VLAs at lower latency.

### 179. Faster and Better? Benchmark Bugs and Design Limitations Distort the Evaluation of Vision-Language-Action Acceleration

**Authors:** Qiwei Chen, Kaijun Zhou, Nuohui Shi, Zhiyang Li, Yuxuan Feng, Jinyu Gu

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2609.37771](https://arxiv.org/abs/2609.37771)

**Summary:** This audit finds 22 benchmark bugs and 4 design limitations across seven VLA benchmarks, showing that such flaws can reverse acceleration-method rankings, and proposes fixes.

### 180. LoopQ: Fair, Closed-Loop Evaluation of Quantized Vision-Language-Action Models

**Authors:** Syed Umer Bukhari, Magnus Almgren, Ahmed Ali-Eldin

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.05093](https://arxiv.org/abs/2611.05093)

**Summary:** LoopQ (benchmark) is a closed-loop benchmark that compares VLA quantization methods on the same checkpoint, layers, and engine so that only the quantization method and kernels vary.

### 181. CARE: Certifying Acceleration for Vision-Language-Action Inference

**Authors:** Rui Liu, Tong Zheng, Jindong Gu, Zhipeng Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.08917](https://arxiv.org/abs/2610.08917)

**Summary:** CARE certifies VLA acceleration with paired rollouts and finite-sample guarantees that acceleration-induced failure risk stays within a user-specified budget, then deploys the fastest certified configuration.

---

## Part 2: Serving Systems, Hardware, and On-Robot Deployment

### 182. Action Chunk Scheduling for Batched Robot Policy Serving

**Authors:** Rohan Bansal, David He, Nadun Ranawaka Arachchige, Zhenyang Chen, Soobum Kim, Kexin Rong, Danfei Xu

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2608.00337](https://arxiv.org/abs/2608.00337)

**Summary:** Armory is a serving system that schedules batched action-chunk requests from multiple robots on a remote GPU, accounting for different action consumption rates.

### 183. SkipVLA: Skipping VLA Steps with Classical Planning for Fast Robot Manipulation

**Authors:** Kaivalya Agrawal, Md Ashiqur Rahman, Raymond A. Yeh, Zachary Kingston

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2609.20648](https://arxiv.org/abs/2609.20648)

**Summary:** SkipVLA uses a classical motion planner for free-space motion and queries the VLA only for contact-rich skills, reducing the number of VLA calls.

### 184. VLA-ULAP: Interleaving Cloud VLA Calls with Ultra-Lightweight Local Action Prediction at the Edge

**Authors:** Deyu Cao, Ryuji Oi, Kosuke Matsushima, Yuxuan Pan, Ziheng Wang, Daichi Fujiki, Atsutake Kosuge

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2609.18663](https://arxiv.org/abs/2609.18663)

**Summary:** VLA-ULAP alternates cloud VLA calls with a 7.4M-parameter on-robot action predictor that takes about 21 ms on a Jetson Orin Nano.

### 185. RealtimeWAM: How Fast Can I Run My World Action Model?

**Authors:** Huanan Liu, Ye Li, Kangye Ji, Xiaoyu Chen, Hanyun Cui, Yutian Shen, Yuan Meng, Chenglei Wu, Jingyan Jiang, Bo Li, Zhi Wang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.10079](https://arxiv.org/abs/2610.10079)

**Summary:** RealtimeWAM (parallel execution) is a training-free framework that overlaps observation processing with prediction and selectively reuses features across world action models.

### 186. MotionServe: Efficient Multi-Robot Serving by Exploiting Robot Execution Slack

**Authors:** Zikang Wen, Yuning Zhang, Dong Yuan

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.30083](https://arxiv.org/abs/2611.30083)

**Summary:** MotionServe coordinates when robots send observations with how a shared GPU batches requests, using the slack in each robot's buffered actions.

### 187. SpikingVLA: Asynchronous Spiking Vision-Language-Action Models

**Authors:** Jingya Wang, Dehao Zhang, Shuai Wang, Malu Zhang, Yang Yang, Haizhou Li

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.09710](https://arxiv.org/abs/2610.09710)

**Summary:** SpikingVLA converts VLAs into spiking neural networks and overlaps computation across components to reduce inference latency.

### 188. Reflex: Fast Robot Policy Serving by Reusing and Correcting Past Actions

**Authors:** Ziyang Lin, Zixuan Sun, Rami Nasser, Jianli Jin, Xuanle Li, Jayanth Srinivasa, Fan Lai

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.00524](https://arxiv.org/abs/2611.00524)

**Summary:** Reflex (policy serving) caches complete past action chunks and corrects them for the current observation, bypassing both the policy backbone and the action head.

### 189. vla-hip: Real-Time Vision-Language-Action Inference on an AMD APU with HIP Kernels and Reference-Gated Numerics

**Authors:** Alex He, Andy Luo

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.13120](https://arxiv.org/abs/2612.13120)

**Summary:** vla-hip is an inference engine with custom HIP kernels that runs eleven open policies, including π₀.₅, in real time on an AMD integrated GPU.

---

## Part 2: Visual Token Pruning, Compression, and Caching

### 190. Think Twice, Act Once: Token-Aware Compression and Action Reuse for Efficient Inference in Vision-Language-Action Models

**Authors:** Xudong Tan, Yaoxin Yang, Peng Ye, Jialin Zheng, Bizhe Bai, Xinyi Wang, Jia Hao, Tao Chen

**Year:** 2025 · **Citations:** 48 · **arXiv:** [2505.21200](https://arxiv.org/abs/2505.21200)

**Summary:** FlashVLA (action reuse) skips redundant decoding during stable action steps and prunes low-information visual tokens, cutting latency by 36% without training.

### 191. SemanticVLA: Semantic-Aligned Sparsification and Enhancement for Efficient Robotic Manipulation

**Authors:** Wei Li, Renshan Zhang, Rui Shao, Zhijian Fang, Kaiwen Zhou, Zhuotao Tian, Liqiang Nie

**Year:** 2025 · **Citations:** 38 · **arXiv:** [2511.10518](https://arxiv.org/abs/2511.10518)

**Summary:** SemanticVLA prunes visual tokens using instruction-driven and spatial-aggregation pruners, while enhancing the semantic and geometric features that remain.

### 192. Fast ECoT: Efficient Embodied Chain-of-Thought via Thoughts Reuse

**Authors:** Zhekai Duan, Yuan Zhang, Shikai Geng, Gaowen Liu, Joschka Boedecker, Chris Xiaoxuan Lu

**Year:** 2025 · **Citations:** 28 · **arXiv:** [2506.07639](https://arxiv.org/abs/2506.07639)

**Summary:** Fast ECoT speeds up embodied chain-of-thought VLAs without retraining by caching and reusing reasoning across timesteps, parallelizing reasoning steps, and decoupling reasoning from action decoding.

### 193. Bridging the Semantic-Action Gap in Visual Token Pruning for Efficient VLA Inference

**Authors:** Ziyan Liu, Yeqiu Chen, Hongyi Cai, Tao Lin, Shuo Yang, Zheng Liu, Bo Zhao

**Year:** 2025 · **Citations:** 24 · **arXiv:** [2511.16449](https://arxiv.org/abs/2511.16449)

**Summary:** VLA-Pruner scores visual tokens by both semantic prefill attention and temporally smoothed action relevance, then filters out redundant ones, for up to 1.99x speedup.

### 194. Sparse-WAM: Accelerating World Action Models via Action-Guided Sparse Imagination

**Authors:** Xinling Xie, Haodong Wang, Jiazhi Mi, Zhiming Liu, Zicong Hong, Xiaoyi Pang, Qianli Liu, Yangjia Hu, Zhengyang Yan, Ying Chen, Song Guo

**Year:** 2026 · **Citations:** 3 · **arXiv:** [2609.38984](https://arxiv.org/abs/2609.38984)

**Summary:** Sparse-WAM is a training-free method that processes only the future-frame tokens relevant to action generation, accelerating world action models.

### 195. Complementary Future Token Pruning for World Action Models

**Authors:** Baekseung Kim, Junhoo Lee, Sohyeon Hong, Suhyun Jeon, Minkyu Kim, Seungyeon Kim, Donghoon Han, Nojun Kwak

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.19957](https://arxiv.org/abs/2610.19957)

**Summary:** CF-Prune is a training-free method that prunes future-frame tokens in world action models using instruction and action attention, staying dense in precision phases.

### 196. 2D or 3D? Rethinking Token Pruning in 3D VLAs with Cross-Modal Correlation Awareness

**Authors:** Zihao Zheng, Zhihao Mao, Quanyou Li, Hangyu Cao, Sicheng Tian, Lingyue Zhang, Chenyue Li, Ziyun Zhang, Hong Gao, Yuchen Huang, Yutong Xu, Guojie Luo, Xiang Chen

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2604.09244](https://arxiv.org/abs/2604.09244)

**Summary:** 2Dor3D jointly decides which 2D and 3D tokens to keep in 3D VLAs, using correlations between modalities and neighboring patches under a fixed budget.

### 197. Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models

**Authors:** Jintao Cheng, Haozhe Wang, Weibin Li, Qiuchi Xiang, Yipu Zhang, Gang Wang, Jin Wu, Xieyuanli Chen, Yunhui Liu, Wei Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2612.06518](https://arxiv.org/abs/2612.06518)

**Summary:** PCP is a training-free token compression method that keeps visual tokens whose features covary with projected robot actions, rather than relying on visual saliency.

### 198. MARS: Systematic Multi-Level Acceleration for World Action Models

**Authors:** Zengyuan Zuo, Yongchang Zhang, Guangyu Zhao, Tianze Zhang, Biao Wu, Meng Fang, Yiwu Zhong

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.17141](https://arxiv.org/abs/2610.17141)

**Summary:** MARS is a training-free framework that combines attention skipping, motion-adaptive diffusion steps, and speculative reuse of predicted visuals, reaching up to 4x speedup.

### 199. ReActWAM: Action-Consistent Caching for Efficient World-Action Models

**Authors:** Zhaochen Guo, Yunke Wang, Siyu Xu, Zijian Wang, Chenghao Xia, Chengbin Du, Shinan Liu, Chang Xu

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.27372](https://arxiv.org/abs/2611.27372)

**Summary:** ReActWAM is a training-free caching framework that skips early denoising steps and reuses stable predictions in world action models when motion and visuals are consistent.

### 200. T3R: Training-Free Two-Stage Token Refinement Towards Efficient and Robust VLA Models

**Authors:** Mohammed Hassan, Zhenyang Chen, Zheng Wang, Zhixin Zhu, Tianlong Chen,  Yingyan,  Lin, Chaojian Li

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.08413](https://arxiv.org/abs/2611.08413)

**Summary:** T3R is a training-free method that first prunes irrelevant patches using segmentation and then biases attention toward action-critical regions and instructions.

---

## Part 2: Quantization and Low-Bit Inference

### 201. QuantVLA: Scale-Calibrated Post-Training Quantization for Vision-Language-Action Models

**Authors:** Jingxuan Zhang, Yunta Hsieh, Zhongwei Wan, Haokun Lin, Xin Wang, Ziqi Wang, Yingtie Lei, Mi Zhang

**Year:** 2026 · **Citations:** 46 · **arXiv:** [2602.20309](https://arxiv.org/abs/2602.20309)

**Summary:** QuantVLA is a training-free post-training quantization framework for VLAs that also quantizes the diffusion transformer action head.

### 202. QVLA: Not All Channels Are Equal in Vision-Language-Action Model's Quantization

**Authors:** Yuhao Xu, Yantai Yang, Zhenyang Fan, Yufan Liu, Yuming Li, Bing Li, Zhipeng Zhang

**Year:** 2026 · **Citations:** 43 · **arXiv:** [2602.03782](https://arxiv.org/abs/2602.03782)

**Summary:** QVLA is an action-centric framework that assigns quantization bit-widths channel by channel instead of applying one uniform precision.

### 203. Quantization-Aware Imitation-Learning for Resource-Efficient Robotic Control

**Authors:** Seongmin Park, Hyungmin Kim, Wonseok Jeon, Juyoung Yang, Byeongwook Jeon, Yoonseon Oh, Jungwook Choi

**Year:** 2024 · **Citations:** 32 · **arXiv:** [2412.01034](https://arxiv.org/abs/2412.01034)

**Summary:** This quantization-aware imitation-learning framework makes 4-bit robot policies robust to precision errors, with up to 2.5x speedup on an edge GPU.

### 204. SQAP-VLA: A Synergistic Quantization-Aware Pruning Framework for High-Performance Vision-Language-Action Models

**Authors:** Hengyu Fang, Yijiang Liu, Yuan Du, Li Du, Huanrui Yang

**Year:** 2025 · **Citations:** 24 · **arXiv:** [2509.09090](https://arxiv.org/abs/2509.09090)

**Summary:** SQAP-VLA co-designs quantization and token pruning so the two can be used together, giving training-free VLA acceleration.

---

## Part 2: Distillation, Pruning, and Compact Architectures

### 205. Efficient-WAM: A 1B-Parameter World-Action Model with Low-Cost Future Imagination

**Authors:** Jiajun Li, Tiecheng Guo, Yifan Ye, Rongyu Zhang, Xiaowei Chi, Qianpu Sun, Ying Li, Yunfan Lou, Jinqiao Wang, Zhihe Lu, Meng Guo, Shanghang Zhang

**Year:** 2026 · **Citations:** 46 · **arXiv:** [2606.10040](https://arxiv.org/abs/2606.10040)

**Summary:** Efficient-WAM is a 1B-parameter world action model that uses a compact video expert, sparse video tokens, and fewer denoising steps for video than for actions.

### 206. Flash-WAM: Modality-Aware Distillation for World Action Models

**Authors:** Arman Akbari, Ci Zhang, Arash Akbari, Lin Zhao, Yixiao Chen, Weiwei Chen, Xuan Zhang, Geng Yuan, Yanzhi Wang

**Year:** 2026 · **Citations:** 45 · **arXiv:** [2606.05254](https://arxiv.org/abs/2606.05254)

**Summary:** Flash-WAM distills world action models with a consistency function matched to the noise regime of each modality, sharply reducing the number of inference steps.

### 207. Fast-ThinkAct: Efficient Vision-Language-Action Reasoning via Verbalizable Latent Planning

**Authors:** Chi-Pin Huang, Yunze Man, Zhiding Yu, Min-Hung Chen, Jan Kautz, Yu-Chiang Frank Wang, Fu-En Yang

**Year:** 2026 · **Citations:** 42 · **arXiv:** [2601.09708](https://arxiv.org/abs/2601.09708)

**Summary:** Fast-ThinkAct distills explicit chain-of-thought reasoning into compact latent reasoning so reasoning VLAs can plan with lower latency.

### 208. Faster-WAM: Do World Action Models Need Deep Action Modules?

**Authors:** Liheng Ma, Rui Heng Yang, Amin Abyaneh, George Z. Xue, Behnam Rahmati, Mateo Clemente, Ziwen Hu, Anlin Chen, Tongtong Cao, Zhanguang Zhang, Yingxue Zhang

**Year:** 2026 · **Citations:** 37 · **arXiv:** [2608.02365](https://arxiv.org/abs/2608.02365)

**Summary:** Faster-WAM (single-layer action expert) concentrates computation in the video world model, reporting about 3.7x faster inference than Fast-WAM and 1.3x faster than π₀.₅.

### 209. TurboVLA: Real-Time Vision-Language-Action Model at 32 Hz on an RTX 4090 with <1 GB VRAM

**Authors:** Hengyi Xie, Chenfei Yao, Xianjin Wu, Yingying Zhu, Dingkang Liang, Xiang Bai, Han Ding

**Year:** 2026 · **Citations:** 30 · **arXiv:** [2607.27205](https://arxiv.org/abs/2607.27205)

**Summary:** TurboVLA removes the LLM from the perception-to-action pathway, giving a 0.2B-parameter policy that runs at about 31 ms per inference in under 1 GB of VRAM.

### 210. RLRC: Reinforcement Learning-based Recovery for Compressed Vision-Language-Action Models

**Authors:** Yuxuan Chen, Yixin Han, Yize Huang, Xiao Li

**Year:** 2025 · **Citations:** 29 · **arXiv:** [2506.17639](https://arxiv.org/abs/2506.17639)

**Summary:** RLRC compresses VLAs by structured pruning and quantization with RL-based recovery in between, giving up to 8x less memory and 2.3x faster inference.

### 211. EdgeVLA: Efficient Vision-Language-Action Models

**Authors:** Paweł Budzianowski, Wesley Maa, Matthew Freed, Jingxiang Mo, Winston Hsiao, Aaron Xie, Tomasz Młoduchowski, Viraj Tipnis, Benjamin Bolte

**Year:** 2025 · **Citations:** 26 · **arXiv:** [2507.14049](https://arxiv.org/abs/2507.14049)

**Summary:** EdgeVLA speeds up VLAs for edge devices by removing autoregressive end-effector prediction, for a 7x speedup, and using a small language model backbone.

### 212. DySL-VLA: Efficient Vision-Language-Action Model Inference via Dynamic-Static Layer-Skipping for Robot Manipulation

**Authors:** Zebin Yang, Yijiahao Qi, Tong Xie, Bo Yu, Shaoshan Liu, Meng Li

**Year:** 2026 · **Citations:** 24 · **arXiv:** [2602.22896](https://arxiv.org/abs/2602.22896)

**Summary:** DySL-VLA always runs the informative layers of a VLA and skips the others according to how important the current action is.

### 213. NanoVLA: Routing Decoupled Vision-Language Understanding for Nano-sized Generalist Robotic Policies

**Authors:** Jiahong Chen, Jing Wang, Long Chen, Chuwei Cai, Jinghui Lu

**Year:** 2025 · **Citations:** 21 · **arXiv:** [2510.25122](https://arxiv.org/abs/2510.25122)

**Summary:** NanoVLA delays vision-language fusion so features can be cached, and routes between light and heavy backbones, to make compact VLAs efficient on limited hardware.

### 214. On-Device Diffusion Transformer Policy for Efficient Robot Manipulation

**Authors:** Yiming Wu, Huan Wang, Zhenghao Chen, Jianxin Pang, Dong Xu

**Year:** 2025 · **Citations:** 20 · **arXiv:** [2508.00697](https://arxiv.org/abs/2508.00697)

**Summary:** LightDP compresses the denoising network and reduces sampling steps so diffusion transformer policies can run in real time on mobile devices.

### 215. TurboWAM: Learning What Matters for Fast World Action Models

**Authors:** Guile Wu, Shuangzhi Li, Xingxin Chen, Chengjie Huang, Sam Hosseini, Tongtong Cao, Dongfeng Bai, Yingxue Zhang

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2610.33941](https://arxiv.org/abs/2610.33941)

**Summary:** TurboWAM speeds up world action models by aggregating representations only from the world-model layers found to matter for action prediction.

### 216. Distilling World Action Models for Efficient Bimanual Manipulation via Anchored Path Matching

**Authors:** Jialong Liu, Junjie He, Yandu Chen, Bin Zhou, Heng Su, Peijun Tang, Jianan Wang, Changhao Chen

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.22592](https://arxiv.org/abs/2611.22592)

**Summary:** Anchored Path Matching distills world action models into one checkpoint that supports 1-, 2-, or 4-step generation, with the budget chosen at inference.

### 217. DriftWAM: Faster World-Action Models via Action-Aware Video Drifting

**Authors:** Minyang Li, Siyu Xu, Yunke Wang, Ying-Cong Chen, Chang Xu, Daochang Liu

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.33797](https://arxiv.org/abs/2611.33797)

**Summary:** DriftWAM distills world action models to a few steps by using the actions implied by predicted videos to guide video distribution matching.

### 218. SPAR: Structural Pruning and Action Recovery for Vision-Language-Action Models

**Authors:** Shenli Zheng, Zhou Fang, Yuan Du, Yijiang Liu, Li Du

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2610.26487](https://arxiv.org/abs/2610.26487)

**Summary:** SPAR prunes π₀.₅ from 3.37B to 1.12B parameters and uses reinforcement learning to recover success rates on LIBERO.

---

## Part 2: Speculative, Parallel, and One-Step Action Decoding

### 219. CEED-VLA: Consistency Vision-Language-Action Model with Early-Exit Decoding

**Authors:** Wenxuan Song, Jiayi Chen, Pengxiang Ding, Yuxin Huang, Han Zhao, Donglin Wang, Haoang Li

**Year:** 2025 · **Citations:** 49 · **arXiv:** [2506.13725](https://arxiv.org/abs/2506.13725)

**Summary:** CEED-VLA uses consistency distillation to predict several correct action tokens per iteration and an early-exit decoding rule, for more than 4x acceleration.

### 220. FASTer: Toward Efficient Autoregressive Vision Language Action Modeling via Neural Action Tokenization

**Authors:** Yicheng Liu, Shiduo Zhang, Zibin Dong, Baijun Ye, Tianyuan Yuan, Xiaopeng Yu, Linqi Yin, Chenhao Lu, Junhao Shi, Luca Jiang-Tao Yu, Liangtao Zheng, Tao Jiang, Jingjing Gong, Xipeng Qiu, Hang Zhao

**Year:** 2025 · **Citations:** 30 · **arXiv:** [2512.04952](https://arxiv.org/abs/2512.04952)

**Summary:** FASTer pairs a learnable, high-compression action tokenizer with block-wise autoregressive decoding and a light action expert for faster autoregressive VLA inference.

### 221. FreqPolicy: Efficient Flow-based Visuomotor Policy via Frequency Consistency

**Authors:** Yifei Su, Ning Liu, Dong Chen, Zhen Zhao, Kun Wu, Meng Li, Zhiyuan Xu, Zhengping Che, Jian Tang

**Year:** 2025 · **Citations:** 27 · **arXiv:** [2506.08822](https://arxiv.org/abs/2506.08822)

**Summary:** FreqPolicy enforces consistency between frequency-domain action features along the flow so that flow-based policies can generate good actions in one step.

### 222. SnapFlow: One-Step Action Generation for Flow-Matching VLAs via Progressive Self-Distillation

**Authors:** Wuyang Luan, Junhui Li, Weiguang Zhao, Rui Ma, Tieru Wu

**Year:** 2026 · **Citations:** 26 · **arXiv:** [2604.05656](https://arxiv.org/abs/2604.05656)

**Summary:** SnapFlow self-distills a pretrained flow-matching VLA such as π₀.₅ into a one-step action generator without a separate teacher network.

### 223. VOTE: Vision-Language-Action Optimization with Trajectory Ensemble Voting

**Authors:** Juyi Lin, Amir Taherin, Arash Akbari, Arman Akbari, Lei Lu, Guangyu Chen, Taskin Padir, Xiaomeng Yang, Weiwei Chen, Yiqian Li, Xue Lin, David Kaeli, Pu Zhao, Yanzhi Wang

**Year:** 2025 · **Citations:** 26 · **arXiv:** [2507.05116](https://arxiv.org/abs/2507.05116)

**Summary:** VOTE fine-tunes VLAs to generate far fewer action tokens in parallel and combines current and past predictions by voting, reporting 39x faster inference than OpenVLA.

### 224. KERV: Kinematic-Rectified Speculative Decoding for Embodied VLA Models

**Authors:** Zihao Zheng, Zhihao Mao, Maoliang Li, Jiayu Chen, Xinhao Sun, Zhaobo Zhang, Donggang Cao, Hong Mei, Xiang Chen

**Year:** 2026 · **Citations:** 21 · **arXiv:** [2603.01581](https://arxiv.org/abs/2603.01581)

**Summary:** KERV uses a kinematics-based Kalman filter to fix speculative decoding errors and adjust the acceptance threshold, giving 27% to 37% acceleration of VLAs.

### 225. Score and Distribution Matching Policy: Advanced Accelerated Visuomotor Policies via Matched Distillation

**Authors:** Bofang Jia, Pengxiang Ding, Can Cui, Mingyang Sun, Pengfang Qian, Siteng Huang, Zhaoxin Fan, Donglin Wang

**Year:** 2024 · **Citations:** 19 · **arXiv:** [2412.09265](https://arxiv.org/abs/2412.09265)

**Summary:** SDM Policy turns diffusion policies into single-step generators through score and distribution matching with two teachers, achieving a 6x inference speedup.

### 226. Dynamic Execution Commitment of Vision-Language-Action Models

**Authors:** Feng Chen, Xianghui Wang, Yuxuan Chen, Boying Li, Yefei He, Zeyu Zhang, Yicheng Wu

**Year:** 2026 · **Citations:** 14 · **arXiv:** [2605.11567](https://arxiv.org/abs/2605.11567)

**Summary:** A3 decides how many predicted actions to execute by treating the choice as self-speculative verification of the action chunk's prefix.

### 227. OMP: One-step Meanflow Policy with Directional Alignment

**Authors:** Han Fang, Yize Huang, Yuheng Zhao, Paul Weng, Xiao Li, Yutong Ban

**Year:** 2025 · **Citations:** 11 · **arXiv:** [2512.19347](https://arxiv.org/abs/2512.19347)

**Summary:** OMP is a one-step MeanFlow policy that adds directional alignment of velocities and a memory-saving derivative approximation for real-time manipulation.

### 228. OmniSAT: Compact Action Token, Faster Auto Regression

**Authors:** Huaihai Lyu, Chaofan Chen, Senwei Xie, Pengwei Wang, Xiansheng Chen, Shanghang Zhang, Changsheng Xu

**Year:** 2025 · **Citations:** 9 · **arXiv:** [2510.09667](https://arxiv.org/abs/2510.09667)

**Summary:** OmniSAT is an action tokenizer that uses B-spline encoding and residual quantization to shorten action sequences by 6.8x for autoregressive policies.

### 229. NinA: Normalizing Flows in Action. Training VLA Models with Normalizing Flows

**Authors:** Denis Tarasov, Alexander Nikulin, Ilya Zisman, Albina Klepach, Nikita Lyubaykin, Andrei Polubarov, Alexander Derevyagin, Vladislav Kurenkov

**Year:** 2025 · **Citations:** 8 · **arXiv:** [2508.16845](https://arxiv.org/abs/2508.16845)

**Summary:** NinA replaces a VLA's diffusion action decoder with a normalizing flow that samples in one shot, matching performance on LIBERO with much faster inference.

### 230. RealtimeWAM: One-Step Asynchronous World Action Models

**Authors:** Chengtao Lv, Jinyang Du, Shuyi Feng, Yang Yong, Shiqiao Gu, Shunzi Yang, Ruihao Gong, Shen Ren, Tianwei Zhang, Wenya Wang

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2610.06617](https://arxiv.org/abs/2610.06617)

**Summary:** RealtimeWAM (one-step) combines teacher-anchored consistency distillation with cross-expert pipelining to give world action models one-step, asynchronous inference.

### 231. 1Step-WAM: Your World Action Model but Faster using 1-Step Action Generation

**Authors:** Rundong Su, Pengtao Chen, Haohan Geng, Sha Zhang, Zhihang Yuan, Yicheng Rong, Chong Yu, Hao Huang, Tao Chen

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2610.15625](https://arxiv.org/abs/2610.15625)

**Summary:** 1Step-WAM exploits nearly straight action-denoising paths, using a lightweight calibrator to correct the first-step velocity and generate actions in one step.

### 232. From Flow to One Step: Real-Time Multi-Modal Trajectory Policies via Implicit Maximum Likelihood Estimation-based Distribution Distillation

**Authors:** Ju Dong, Liding Zhang, Lei Zhang, Yu Fu, Kaixin Bai, Zoltan-Csaba Marton, Zhenshan Bing, Zhaopeng Chen, Alois Christian Knoll, Jianwei Zhang

**Year:** 2026 · **Citations:** 5 · **arXiv:** [2603.09415](https://arxiv.org/abs/2603.09415)

**Summary:** This paper distills a flow-matching expert into a single-step policy using implicit maximum likelihood estimation, preserving multimodal actions at high control rates.

### 233. WA-SpecDec: World-Aware Speculative Decoding for Vision-Language-Action Models

**Authors:** Zikang Wen, Yuning Zhang, Dong Yuan

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2608.08725](https://arxiv.org/abs/2608.08725)

**Summary:** WA-SpecDec adds world-model-derived scene awareness to the VLA prefill stage, so speculative decoding can accept longer drafts at comparable task success.

### 234. FRMD: Fast Robot Motion Diffusion with Consistency-Distilled Movement Primitives for Smooth Action Generation

**Authors:** Xirui Shi, Jun Jin

**Year:** 2025 · **Citations:** 3 · **arXiv:** [2503.02048](https://arxiv.org/abs/2503.02048)

**Summary:** FRMD combines movement primitives with consistency distillation to generate smooth robot trajectories in a single step.

### 235. Invertible Neural Network Adapter for One-Step Flow Matching in Robot Manipulation

**Authors:** Yu Zhang, Kangyi Ji, Yongxiang Zou, Rongtao Xu, Feng Zheng, Long Cheng

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2606.19194](https://arxiv.org/abs/2606.19194)

**Summary:** This paper introduces an invertible neural network adapter that constrains flow-matching generation to a latent space where one denoising step is enough.

### 236. ESP: Energy-Score Policy for One-Step Multimodal Action Generation

**Authors:** Lilika Makabe, Heecheol Kim, Yasuyuki Matsushita

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.07696](https://arxiv.org/abs/2610.07696)

**Summary:** ESP trains the action head with the energy score, so multimodal action chunks can be generated in a single network evaluation without a teacher.

### 237. High-Fidelity One-Step Generative Visuomotor Policy via Recursive Correction, Frequency Consistency, and Contrastive Flow Matching

**Authors:** Yuran Chen, Xinye Cai, Zhonglin Gong, Yang Huang

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2607.03865](https://arxiv.org/abs/2607.03865)

**Summary:** This one-step policy uses recursive correction, frequency consistency, and contrastive flow matching to recover the fidelity usually lost in single-step generation.

### 238. ElasticFlow: One-Step Physics-Consistent Policy with Elastic Time Horizons for Language-Guided Manipulation

**Authors:** Kewei Chen, Yayu Long, Shuai Li, Mingsheng Shang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2605.08799](https://arxiv.org/abs/2605.08799)

**Summary:** ElasticFlow models the average velocity field to map noise to actions in one step without distillation, with time horizons that adapt to the task.

### 239. FODMP: Fast One-Step Diffusion of Movement Primitives Generation for Time-Dependent Robot Actions

**Authors:** Xirui Shi, Arya Ebrahimi, Yi Hu, Jun Jin

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2603.24806](https://arxiv.org/abs/2603.24806)

**Summary:** FODMP distills diffusion models into a movement-primitive parameter space with a single-step decoder, running up to 10x faster than movement-primitive diffusion.

### 240. SAVE-WAM: Speculative Action Verification with Environment Feedback for Asynchronous World-Action Models

**Authors:** Ruiqi Xie, Tianchen Zhao, Yiran Shi, Feng Gao, Chao Yu, Qingmin Liao, Yu Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.36361](https://arxiv.org/abs/2611.36361)

**Summary:** SAVE-WAM treats asynchronously generated world-model actions as speculative drafts and triggers replanning when updated observations show they deviate too far.

### 241. SOAR: temporal Structure-guided One-step Action generation for Robotic manipulation

**Authors:** Di Xin, Mingfei Han, Genming Cui, Yuanxiang Chen, Xiaolong Wu, Siyu Ning, Xiaojun Chang, Zhihui Li

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.30363](https://arxiv.org/abs/2611.30363)

**Summary:** SOAR predicts a discrete cosine transform representation of future actions to guide direct one-step generation of clean action trajectories.

### 242. Unified Condition-Action Modeling for Accurate One-Step Action Generation

**Authors:** Xinyu Zhou, Zikun Cai, Kuangji Zuo, Gen Li, Boyu Ma, Yanshuo Lu, Yutong Song, Mingqi Yuan, Jiayu Chen, Jianfei Yang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2608.16153](https://arxiv.org/abs/2608.16153)

**Summary:** UCA-Flow represents conditions and actions in one shared token sequence, allowing a compact model to generate accurate one-step actions in about 3 ms.

### 243. WAMotor: Accelerating World Action Models via Speculative Inference under Dual Nonuniform Denoising Dynamics

**Authors:** Zexun Lin, Yuan Feng, Xike Xie

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.25413](https://arxiv.org/abs/2611.25413)

**Summary:** WAMotor is a plug-and-play speculative inference method for world action models that reaches 2.86x to 4.28x end-to-end speedups while maintaining task success.

---

## Part 2: Flow-Matching and Diffusion Acceleration

### 244. AsyncVLA: Asynchronous Flow Matching for Vision-Language-Action Models

**Authors:** Yuhua Jiang, Shuang Cheng, Yan Ding, Feifei Gao, Biqing Qi

**Year:** 2025 · **Citations:** 22 · **arXiv:** [2511.14148](https://arxiv.org/abs/2511.14148)

**Summary:** AsyncVLA (asynchronous flow matching) generates action tokens on a non-uniform time schedule and selectively refines low-confidence actions before execution.

### 245. Block-wise Adaptive Caching for Accelerating Diffusion Policy

**Authors:** Kangye Ji, Yuan Meng, Hanyun Cui, Ye Li, Jianbo Zhou, Shengjia Hua, Lei Chen, Zhi Wang

**Year:** 2025 · **Citations:** 22 · **arXiv:** [2506.13456](https://arxiv.org/abs/2506.13456)

**Summary:** BAC accelerates Diffusion Policy by adaptively caching and reusing intermediate action features separately for each transformer block.

### 246. Falcon: Fast Visuomotor Policies via Partial Denoising

**Authors:** Haojun Chen, Minghao Liu, Chengdong Ma, Xiaojian Ma, Zailin Ma, Huimin Wu, Yuanpei Chen, Yifan Zhong, Mingzhi Wang, Qing Li, Yaodong Yang

**Year:** 2025 · **Citations:** 22 · **arXiv:** [2503.00339](https://arxiv.org/abs/2503.00339)

**Summary:** Falcon reuses partially denoised actions from earlier timesteps instead of starting from pure noise, reducing diffusion policy sampling steps without training.

### 247. Real-Time Iteration Scheme for Diffusion Policy

**Authors:** Yufei Duan, Hang Yin, Danica Kragic

**Year:** 2025 · **Citations:** 20 · **arXiv:** [2508.05396](https://arxiv.org/abs/2508.05396)

**Summary:** This paper adapts the Real-Time Iteration scheme from optimal control, using the previous solution to initialize diffusion policy inference without distillation.

### 248. STEP: Warm-Started Visuomotor Policies with Spatiotemporal Consistency Prediction

**Authors:** Jinhao Li, Yuxuan Cong, Yingqiao Wang, Hao Xia, Shan Huang, Yijia Zhang, Ningyi Xu, Guohao Dai

**Year:** 2026 · **Citations:** 16 · **arXiv:** [2602.08245](https://arxiv.org/abs/2602.08245)

**Summary:** STEP predicts temporally consistent warm-start actions so a diffusion policy needs fewer denoising steps without losing its generative capability.

### 249. Hybrid Consistency Policy: Decoupling Multi-Modal Diversity and Real-Time Efficiency in Robotic Manipulation

**Authors:** Qianyou Zhao, Yuliang Shen, Xuanran Zhai, Ce Hao, Duidi Wu, Jin Qi, Jie Hu, Qiaojun Yu

**Year:** 2025 · **Citations:** 5 · **arXiv:** [2510.26670](https://arxiv.org/abs/2510.26670)

**Summary:** Hybrid Consistency Policy runs a short stochastic denoising prefix and then a one-step consistency jump, keeping action diversity while reducing latency.

### 250. Evolving Cache Schedules for Fast Diffusion Policy Inference

**Authors:** Siying Wang, Kangye Ji, Di Wang, Fei Cheng

**Year:** 2026 · **Citations:** 2 · **arXiv:** [2607.20293](https://arxiv.org/abs/2607.20293)

**Summary:** EVO uses evolutionary search to find a global cache-refresh schedule that skips redundant computation during diffusion policy denoising, without training.

### 251. VITA-WAM: Manifold-Aligned World-Action Modeling for Real-Time Robot Control

**Authors:** Boqi Zhao, Dechen Gao, Hanchu Zhou, Hang Wang, Junshan Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.31195](https://arxiv.org/abs/2611.31195)

**Summary:** VITA-WAM transports latent observations directly into latent actions, removing repeated conditioning attention and needing only a few ODE steps.

---

## Part 2: Asynchronous, Streaming, and Real-Time Execution

### 252. Learning Native Continuation for Action Chunking Flow Policies

**Authors:** Yufeng Liu, Hang Yu, Juntu Zhao, Bocheng Li, Di Zhang, Mingzhu Li, Wenxuan Wu, Yingdong Hu, Junyuan Xie, Junliang Guo, Dequan Wang, Yang Gao

**Year:** 2026 · **Citations:** 37 · **arXiv:** [2602.12978](https://arxiv.org/abs/2602.12978)

**Summary:** Legato trains flow-based VLAs to continue from partially known actions, producing smoother chunk transitions under varying inference delays.

### 253. FASTER: Rethinking Real-Time Flow VLAs

**Authors:** Yuxiang Lu, Zhe Liu, Xianzhe Fan, Zhenya Yang, Jinghua Hou, Junyi Li, Kaixin Ding, Hengshuang Zhao

**Year:** 2026 · **Citations:** 36 · **arXiv:** [2603.19199](https://arxiv.org/abs/2603.19199)

**Summary:** FASTER analyzes what determines a flow VLA's reaction time and uses a horizon-aware sampling schedule so the first actions are ready before all denoising steps finish.

### 254. VLA-Corrector: Lightweight Detect-and-Correct Inference for Adaptive Action Horizon

**Authors:** Yi Pan, Miao Pan, Qi Lu, Jiaming Huang, Man Zhang, Siteng Huang, Xin Li, Jie Zhang, Yongliang Shen, Xuhong Zhang, Wenqi Zhang

**Year:** 2026 · **Citations:** 28 · **arXiv:** [2607.01804](https://arxiv.org/abs/2607.01804)

**Summary:** VLA-Corrector monitors predicted versus actual visual features during chunk execution and truncates and replans only when the two diverge.

### 255. VLA-RAIL: A Real-Time Asynchronous Inference Linker for VLA Models and Robots

**Authors:** Yongsheng Zhao, Lei Zhao, Baoping Cheng, Gongxin Yao, Xuanzhang Wen, Han Gao

**Year:** 2025 · **Citations:** 27 · **arXiv:** [2512.24673](https://arxiv.org/abs/2512.24673)

**Summary:** VLA-RAIL runs inference and motion control asynchronously, smoothing each chunk by polynomial fitting and fusing consecutive chunks for continuous motion.

### 256. ABPolicy: Asynchronous B-Spline Flow Policy for Real-Time and Smooth Robotic Manipulation

**Authors:** Fan Yang, Peiguang Jing, Kaihua Qu, Ningyuan Zhao, Yuting Su

**Year:** 2026 · **Citations:** 17 · **arXiv:** [2602.23901](https://arxiv.org/abs/2602.23901)

**Summary:** ABPolicy predicts actions as B-spline control points and refits them across chunks, giving smooth, continuous control under asynchronous inference.

### 257. Realtime-VLA V2: Learning to Run VLAs Fast, Smooth, and Accurate

**Authors:** Chen Yang, Yucheng Hu, Yunchao Ma, Yunhuan Yang, Jing Tan, Haoqiang Fan

**Year:** 2026 · **Citations:** 14 · **arXiv:** [2603.26360](https://arxiv.org/abs/2603.26360)

**Summary:** Realtime-VLA V2 describes calibration, planning and control, and learned speed selection techniques that let VLA-driven robots run close to casual human speed.

### 258. Knowing When to Stop: Adaptive Action Chunking via Internal Cross-Attention Dynamics in VLAs

**Authors:** Runze Xu, Xiaolong Shan, Shuang Dai, Yu Wang, Jincheng Yu

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2609.00908](https://arxiv.org/abs/2609.00908)

**Summary:** This training-free method chooses how much of an action chunk to execute by detecting when the policy's cross-attention to the observation becomes diffuse.

### 259. GlanceWAM: Sparse Test-Time Imagination for World-Action Models

**Authors:** Linhan Wang, Zijian An, Mingyuan Zhang, Chen Dai, Yi Xu, Can Cui, Jiayan Wang, Zichong Yang, Yinlin Chen, Lifeng Zhou, Chang-Tien Lu

**Year:** 2026 · **Citations:** 8 · **arXiv:** [2608.23927](https://arxiv.org/abs/2608.23927)

**Summary:** GlanceWAM imagines a future frame asynchronously in the background while an action head decodes chunks at control rate, in about 48 ms.

### 260. LiPo: A Lightweight Post-optimization Framework for Smoothing Action Chunks Generated by Learned Policies

**Authors:** Dongwoo Son, Suhan Park

**Year:** 2025 · **Citations:** 8 · **arXiv:** [2506.05165](https://arxiv.org/abs/2506.05165)

**Summary:** LiPo smooths action chunks after inference using overlap-aware scheduling, linear blending, and jerk-minimizing trajectory optimization.

### 261. TIDAL: Temporally Interleaved Diffusion and Action Loop for High-Frequency VLA Control

**Authors:** Yuteng Sun, Haoran Wang, Ruofei Bai, Zhengguo Li, Jun Li, Meng Yee Michael Chuah, Wei Yun Yau

**Year:** 2026 · **Citations:** 6 · **arXiv:** [2601.14945](https://arxiv.org/abs/2601.14945)

**Summary:** TIDAL caches semantic embeddings in a slow loop while a fast loop interleaves single-step flow integration with execution, raising the control rate of diffusion-based VLAs.

### 262. DEFLECT: Temporal Counterfactual Preference Learning for Delay-Robust Asynchronous VLAs

**Authors:** Yixiang Zhu, Yonghao Chen, Jiaxiang Zou, Yusong Hu, Xinyu Chen

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2605.19294](https://arxiv.org/abs/2605.19294)

**Summary:** DEFLECT is an offline post-training method that uses preference learning on recorded trajectories to make asynchronous VLAs robust to inference delay.

### 263. Don't Throw Away the Tail: Action Upcycling for Policy Acceleration

**Authors:** Taesung Kwon, Jangho Park, Sunwoo Park, Youngmin Kim, Seonghyun Jin, Youngjun Jun, Kyumin Choi, Jong Chul Ye

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.34911](https://arxiv.org/abs/2609.34911)

**Summary:** Action Upcycling keeps executing actions that would normally be discarded while their velocity stays smooth, reducing policy calls by 1.2x to 1.7x without training.

### 264. FluentAct: Efficient Action Continuations for Asynchronous Vision-Language-Action Control

**Authors:** Shuo Bao, Ming Shang, Yuchen Huang, Hongjin Niu, Han Yu, Yilong Qiu, Yifan Wang, Shuo Tian, Jiangtao Wang, Hongyu Wang, Xinzhou Wang, Fuchun Sun

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2608.13924](https://arxiv.org/abs/2608.13924)

**Summary:** FluentAct generates action continuations in two forward evaluations, conditioned on already committed actions, to keep commands smooth at asynchronous chunk handoffs.

### 265. Staircase Policy: Streaming Inference for World-Action Models with Large Action Chunks

**Authors:** Guoheng Sun, Chen Chen, Jin Wang, Ang Li, Teresa Lv

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2609.36471](https://arxiv.org/abs/2609.36471)

**Summary:** Staircase Policy splits a large action chunk into sub-chunks at staggered denoising stages, so near-term actions execute while later ones are still being refined.

### 266. Act on the Low Frequencies: Prefix Execution of Vision-Language-Action Chunks

**Authors:** Ziming Wang, Jingmin Zhu, Chutian Wang, Wenhao Zhang, Xiuyu Li

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.41170](https://arxiv.org/abs/2611.41170)

**Summary:** Frequency-prefix execution sends only the low-frequency part of each action chunk to the robot, which rebuilds the full motion without any change to the policy.

### 267. CauSyncVLA: Causal Latent World Modeling for Asynchronous Robot Control

**Authors:** Xu Pan, Chubin Zhang, Xingrui Yu, Runmin Lan, Zihao Wang, Wenkai Guo, Bofang Jia, Bo An, Ziwei Wang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.25667](https://arxiv.org/abs/2611.25667)

**Summary:** CauSyncVLA predicts current perceptual memory from delayed observations and executed actions, then corrects the remaining action chunk with a single flow step.

### 268. DelayOPSD: On-Policy Self-Distillation from a Synchronous Teacher for Real-time Asynchronous Policies

**Authors:** Hyeonjae Kim, Jeongsol Kim, Sunwoo Park, Chanyu Moon, Yoojin Oh, Youngjun Jun, Kyumin Choi, Jong Chul Ye

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2611.30534](https://arxiv.org/abs/2611.30534)

**Summary:** DelayOPSD trains a delayed, asynchronous policy to imitate its own synchronous version on the policy's own rollouts, reducing errors caused by stale observations.

### 269. LiMA: Bridging Long-term Imagination to Real-time Dexterous Manipulation via Asynchronous Diffusion

**Authors:** Ning Chen, Yankai Fu, Junkai Zhao, Qianpu Sun, Guocai Yao, Pengwei Wang, Zhongyuan Wang, Shanghang Zhang

**Year:** 2026 · **Citations:** 0 · **arXiv:** [2609.28431](https://arxiv.org/abs/2609.28431)

**Summary:** LiMA splits control into a slow long-horizon intent generator and a fast motion refiner, reducing inference latency by 45.8%.

---

## Part 2: Test-Time Compute, Adaptation, and Verification

### 270. RoVer: Robot Reward Model as Test-Time Verifier for Vision-Language-Action Model

**Authors:** Mingtong Dai, Lingbo Liu, Yongjie Bai, Yang Liu, Zhouxia Wang, Rui SU, Chunjie Chen, Liang Lin, Xinyu Wu

**Year:** 2025 · **Citations:** 43 · **arXiv:** [2510.10975](https://arxiv.org/abs/2510.10975)

**Summary:** RoVer uses a robot process reward model at test time to score and refine candidate VLA actions, sharing cached perception features to evaluate more candidates.

### 271. Steering Vision-Language-Action Models as Anti-Exploration: A Test-Time Scaling Approach

**Authors:** Siyuan Yang, Yang Zhang, Haoran He, Ling Pan, Xiu Li, Chenjia Bai, Xuelong Li

**Year:** 2025 · **Citations:** 38 · **arXiv:** [2512.02834](https://arxiv.org/abs/2512.02834)

**Summary:** TACO samples several action chunks from a VLA and executes the one a lightweight pseudo-count estimator rates closest to the successful training data.

### 272. Recurrent-Depth VLA: Implicit Test-Time Compute Scaling of Vision-Language-Action Models via Latent Iterative Reasoning

**Authors:** Yalcin Tur, Jalal Naghiyev, Haoquan Fang, Wei-Chuan Tsai, Jiafei Duan, Dieter Fox, Ranjay Krishna

**Year:** 2026 · **Citations:** 29 · **arXiv:** [2602.07845](https://arxiv.org/abs/2602.07845)

**Summary:** RD-VLA refines actions in latent space with a recurrent, weight-tied action head and stops when the latents converge, adapting compute to task difficulty.

### 273. VLA-ATTC: Adaptive Test-Time Compute for VLA Models with Relative Action Critic Model

**Authors:** Wenhao Li, Xiu Su, Yichao Cao, Hongyan Xu, Xiaobo Xia, Shan You, Yi Chen, Chang Xu

**Year:** 2026 · **Citations:** 24 · **arXiv:** [2605.01194](https://arxiv.org/abs/2605.01194)

**Summary:** VLA-ATTC switches from reflexive execution to test-time deliberation only when uncertain, choosing among candidate actions through pairwise comparison.

### 274. DREAM-Chunk: Reactive Action Chunking with Latent World Model

**Authors:** Wenxi Chen, Kaidi Zhang, Chi Lin, Zhiyuan Zhang, Yu She, Yuejiang Liu, Raymond A. Yeh, Shaoshuai Mou, Yan Gu

**Year:** 2026 · **Citations:** 9 · **arXiv:** [2606.18589](https://arxiv.org/abs/2606.18589)

**Summary:** DREAM-Chunk samples several action chunks, predicts their latent futures, and follows the chunk whose prediction best matches what is actually observed.

### 275. Think Less, Act Early: Reinforced Latent Reasoning with Early Exit in Vision-Language-Action Models

**Authors:** Dianqiao Lei, Lianlei Shan

**Year:** 2026 · **Citations:** 4 · **arXiv:** [2606.15099](https://arxiv.org/abs/2606.15099)

**Summary:** AVA-VLA replaces explicit text reasoning with RL-refined latent reasoning and adds an early-exit mechanism to avoid unnecessary computation.

### 276. Learning Low-Latency Action Verification for Frozen Vision-Language-Action Models

**Authors:** Wen-Han Hsieh, Ken Jiankun Zheng, Chia-Chien Chen, David M. Chan, Trevor Darrell

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2611.14834](https://arxiv.org/abs/2611.14834)

**Summary:** HDH trains a compact verifier on a frozen VLA's own rollouts and uses it to select the best candidate action chunk with low latency.

---

## Part 2: Benchmarks, Surveys, and Evaluation

### 277. How Fast Can I Run My VLA? Demystifying VLA Inference Performance with VLA-Perf

**Authors:** Wenqi Jiang, Jason Clemons, Karu Sankaralingam, Christos Kozyrakis

**Year:** 2026 · **Citations:** 43 · **arXiv:** [2602.18397](https://arxiv.org/abs/2602.18397)

**Summary:** VLA-Perf is an analytical model that predicts inference performance for combinations of VLA models and hardware, used to derive 15 takeaways on model design and deployment.

### 278. A Survey on Efficient Vision-Language-Action Models

**Authors:** Zhaoshu Yu, Bo Wang, Pengpeng Zeng, Haonan Zhang, Ji Zhang, Zheng Wang, Lianli Gao, Jingkuan Song, Nicu Sebe, Heng Tao Shen

**Year:** 2025 · **Citations:** 42 · **arXiv:** [2510.24795](https://arxiv.org/abs/2510.24795)

**Summary:** This survey organizes work on efficient VLAs into efficient model design, efficient training, and efficient data collection.

### 279. Efficient Vision-Language-Action Models for Embodied Manipulation: A Systematic Survey

**Authors:** Weifan Guan, Qinghao Hu, Aosheng Li, Jian Cheng

**Year:** 2025 · **Citations:** 34 · **arXiv:** [2510.17111](https://arxiv.org/abs/2510.17111)

**Summary:** This survey reviews ways to reduce VLA latency, memory, and cost across model architecture, perception features, action generation, and training and inference strategies.

### 280. World Action Models in Real Time: An Empirical Study of Smooth Execution via Asynchronous Deployment

**Authors:**  Motubrain Team

**Year:** 2026 · **Citations:** 7 · **arXiv:** [2608.01880](https://arxiv.org/abs/2608.01880)

**Summary:** This empirical study compares six deployment strategies, synchronous and asynchronous, for running world action models smoothly on a 10 Hz bimanual robot.

### 281. When One Step Is Enough: An Empirical Study of Euler Integration in Flow-Matching Policies

**Authors:** Shivakanth Sujit, Luca Nunziante, Rousslan Fernand Julien Dossa, Kai Arulkumaran

**Year:** 2026 · **Citations:** 1 · **arXiv:** [2610.30735](https://arxiv.org/abs/2610.30735)

**Summary:** This study of six flow-matching VLAs finds that, with enough training and capacity, one-step action generation largely matches multi-step sampling without retraining.

---

## Part 3: Papers with More Than 50 Citations

### 282. Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success

**Authors:** Moo Jin Kim, Chelsea Finn, Percy Liang

**Year:** 2025 · **Citations:** 1488 · **arXiv:** [2502.19645](https://arxiv.org/abs/2502.19645)

**Summary:** OpenVLA-OFT combines parallel decoding, action chunking, continuous actions, and L1 regression to improve both the speed and the success rate of fine-tuned VLAs.

### 283. FAST: Efficient Action Tokenization for Vision-Language-Action Models

**Authors:** Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine

**Year:** 2025 · **Citations:** 1019 · **arXiv:** [2501.09747](https://arxiv.org/abs/2501.09747)

**Summary:** FAST compresses robot action sequences using the discrete cosine transform, allowing autoregressive VLAs to handle high-frequency, dexterous tasks.

### 284. SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics

**Authors:** Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, Simon Alibert, Matthieu Cord, Thomas Wolf, Remi Cadene

**Year:** 2025 · **Citations:** 928 · **arXiv:** [2506.01844](https://arxiv.org/abs/2506.01844)

**Summary:** SmolVLA is a small open VLA that runs on consumer GPUs or CPUs and decouples action prediction from execution through asynchronous inference.

### 285. Fast-WAM: Do World Action Models Need Test-time Future Imagination?

**Authors:** Tianyuan Yuan, Zibin Dong, Yicheng Liu, Hang Zhao

**Year:** 2026 · **Citations:** 722 · **arXiv:** [2603.16666](https://arxiv.org/abs/2603.16666)

**Summary:** Fast-WAM skips future video imagination at test time and runs at 190 ms latency, over 4x faster than imagine-then-execute world action models, while staying competitive.

### 286. Real-Time Execution of Action Chunking Flow Policies

**Authors:** Kevin Black, Manuel Y. Galliker, Sergey Levine

**Year:** 2025 · **Citations:** 545 · **arXiv:** [2506.07339](https://arxiv.org/abs/2506.07339)

**Summary:** Real-time chunking (RTC) generates the next action chunk while the current one executes, inpainting around committed actions, and works on any diffusion- or flow-based VLA without retraining.

### 287. TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation

**Authors:** Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, Yaxin Peng, Feifei Feng, Jian Tang

**Year:** 2024 · **Citations:** 533 · **arXiv:** [2409.12514](https://arxiv.org/abs/2409.12514)

**Summary:** TinyVLA builds compact VLAs from fast multimodal backbones and a diffusion policy decoder, improving inference speed and data efficiency without a pre-training stage.

### 288. Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation

**Authors:** Aaditya Prasad, Kevin Lin, Jimmy Wu, Linqi Zhou, Jeannette Bohg

**Year:** 2024 · **Citations:** 302 · **arXiv:** [2405.07503](https://arxiv.org/abs/2405.07503)

**Summary:** Consistency Policy distills a Diffusion Policy by enforcing self-consistency along its trajectories, enabling low-latency control on limited hardware.

### 289. DeeR-VLA: Dynamic Inference of Multimodal Large Language Models for Efficient Robot Execution

**Authors:** Yang Yue, Yulin Wang, Bingyi Kang, Yizeng Han, Shenzhi Wang, Shiji Song, Jiashi Feng, Gao Huang

**Year:** 2024 · **Citations:** 184 · **arXiv:** [2411.02359](https://arxiv.org/abs/2411.02359)

**Summary:** DeeR-VLA adds early exits to the multimodal LLM in a robot policy, so easier situations use a smaller part of the model.

### 290. VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching

**Authors:** Siyu Xu, Yunke Wang, Chenghao Xia, Dihao Zhu, Tao Huang, Chang Xu

**Year:** 2025 · **Citations:** 166 · **arXiv:** [2502.02175](https://arxiv.org/abs/2502.02175)

**Summary:** VLA-Cache reuses cached key-value representations for visual tokens that barely change between frames, while recomputing task-relevant ones, without training.

### 291. EfficientVLA: Training-Free Acceleration and Compression for Vision-Language-Action Models

**Authors:** Yantai Yang, Yuhao Wang, Zichen Wen, Luo Zhongwei, Chang Zou, Zhipeng Zhang, Chuan Wen, Linfeng Zhang

**Year:** 2025 · **Citations:** 154 · **arXiv:** [2506.10100](https://arxiv.org/abs/2506.10100)

**Summary:** EfficientVLA is a training-free framework that prunes redundant language layers, selects compact visual tokens, and reduces temporal redundancy in the diffusion action head.

### 292. One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation

**Authors:** Zhendong Wang, Zhaoshuo Li, Ajay Mandlekar, Zhenjia Xu, Jiaojiao Fan, Yashraj Narang, Linxi Fan, Yuke Zhu, Yogesh Balaji, Mingyuan Zhou, Ming-Yu Liu, Yu Zeng

**Year:** 2024 · **Citations:** 146 · **arXiv:** [2410.21257](https://arxiv.org/abs/2410.21257)

**Summary:** OneDP distills a pretrained diffusion policy into a single-step action generator with only 2% to 10% additional training cost.

### 293. Training-Time Action Conditioning for Efficient Real-Time Chunking

**Authors:** Kevin Black, Allen Z. Ren, Michael Equi, Sergey Levine

**Year:** 2025 · **Citations:** 142 · **arXiv:** [2512.05964](https://arxiv.org/abs/2512.05964)

**Summary:** Training-time RTC simulates inference delay during training and conditions on action prefixes, removing the runtime overhead of real-time chunking; it is tested on π₀.₆.

### 294. Bidirectional Decoding: Improving Action Chunking via Guided Test-Time Sampling

**Authors:** Yuejiang Liu, Jubayer Ibn Hamid, Annie Xie, Yoonho Lee, Maximilian Du, Chelsea Finn

**Year:** 2024 · **Citations:** 132 · **arXiv:** [2408.17355](https://arxiv.org/abs/2408.17355)

**Summary:** Bidirectional Decoding samples several action chunks at test time and picks the one that best balances consistency with past decisions and likelihood of good future plans.

### 295. VLASH: Real-Time VLAs via Future-State-Aware Asynchronous Inference

**Authors:** Jiaming Tang, Yufei Sun, Yilong Zhao, Shang Yang, Yujun Lin, Zhuoyang Zhang, James Hou, Yao Lu, Zhijian Liu, Song Han

**Year:** 2025 · **Citations:** 121 · **arXiv:** [2512.01031](https://arxiv.org/abs/2512.01031)

**Summary:** VLASH rolls the robot state forward to execution time so asynchronous VLA inference stays accurate, reducing reaction latency by up to 11.8x with no extra runtime overhead.

### 296. RoboMonkey: Scaling Test-Time Sampling and Verification for Vision-Language-Action Models

**Authors:** Jacky Kwok, Christopher Agia, Rohan Sinha, Matt Foutter, Shulu Li, Ion Stoica, Azalia Mirhoseini, Marco Pavone

**Year:** 2025 · **Citations:** 118 · **arXiv:** [2506.17811](https://arxiv.org/abs/2506.17811)

**Summary:** RoboMonkey samples and verifies multiple candidate actions at deployment, showing that action error falls predictably as more samples are generated.

### 297. PD-VLA: Accelerating Vision-Language-Action Model Integrated with Action Chunking via Parallel Decoding

**Authors:** Wenxuan Song, Jiayi Chen, Pengxiang Ding, Han Zhao, Wei Zhao, Zhide Zhong, Zongyuan Ge, Zhijun Li, Donglin Wang, Jun Ma, Lujia Wang, Haoang Li

**Year:** 2025 · **Citations:** 117 · **arXiv:** [2503.02310](https://arxiv.org/abs/2503.02310)

**Summary:** PD-VLA reformulates autoregressive action decoding as parallel fixed-point iteration, giving 2.52x faster execution without retraining.

### 298. MoLe-VLA: Dynamic Layer-skipping Vision Language Action Model via Mixture-of-Layers for Efficient Robot Manipulation

**Authors:** Rongyu Zhang, Menghang Dong, Yuan Zhang, Liang Heng, Xiaowei Chi, Gaole Dai, Li Du, Yuan Du, Shanghang Zhang

**Year:** 2025 · **Citations:** 112 · **arXiv:** [2503.20384](https://arxiv.org/abs/2503.20384)

**Summary:** MoLe-VLA uses a router to activate only some LLM layers based on the robot's current state, with self-distillation to recover lost capability.

### 299. SP-VLA: A Joint Model Scheduling and Token Pruning Approach for VLA Model Acceleration

**Authors:** Ye Li, Yuan Meng, Zewen Sun, Kangye Ji, Chen Tang, Jiajun Fan, Xinzhu Ma, Shutao Xia, Zhi Wang, Wenwu Zhu

**Year:** 2025 · **Citations:** 88 · **arXiv:** [2506.12723](https://arxiv.org/abs/2506.12723)

**Summary:** SP-VLA accelerates VLAs by switching between the full model and a lightweight generator depending on the action type, while also pruning visual tokens.

### 300. Leave No Observation Behind: Real-time Correction for VLA Action Chunks

**Authors:** Kohei Sendai, Maxime Alvarez, Tatsuya Matsushima, Yutaka Matsuo, Yusuke Iwasawa

**Year:** 2025 · **Citations:** 76 · **arXiv:** [2509.23224](https://arxiv.org/abs/2509.23224)

**Summary:** A2C2 adds a lightweight correction head that adjusts each action in a VLA's chunk at every control step using the latest observation, without retraining the base policy.

### 301. SpecPrune-VLA: Accelerating Vision-Language-Action Models via Action-Aware Self-Speculative Pruning

**Authors:** Hanzhen Wang, Jiaming Xu, Yushun Xiang, Jiayi Pan, Yongkang Zhou, Yong-Lu Li, Guohao Dai

**Year:** 2025 · **Citations:** 73 · **arXiv:** [2509.05614](https://arxiv.org/abs/2509.05614)

**Summary:** SpecPrune-VLA is a training-free method that prunes visual tokens per action and per layer, adjusting how aggressively it prunes to the end-effector speed.

### 302. The Better You Learn, The Smarter You Prune: Towards Efficient Vision-language-action Models via Differentiable Token Pruning

**Authors:** Titong Jiang, Xuefeng Jiang, Yuan Ma, Xin Wen, Bailin Li, Kun Zhan, Peng Jia, Yahui Liu, Sheng Sun, Xianpeng Lang

**Year:** 2025 · **Citations:** 63 · **arXiv:** [2509.12594](https://arxiv.org/abs/2509.12594)

**Summary:** LightVLA learns which visual tokens to keep through differentiable, performance-driven token selection.

### 303. Action-aware Dynamic Pruning for Efficient Vision-Language-Action Manipulation

**Authors:** Xiaohuan Pei, Yuxing Chen, Siyu Xu, Yunke Wang, Yuheng Shi, Chang Xu

**Year:** 2025 · **Citations:** 58 · **arXiv:** [2509.22093](https://arxiv.org/abs/2509.22093)

**Summary:** ADP adapts how many visual tokens a VLA keeps using recent action trajectories, pruning more in coarse motion than in fine manipulation.

### 304. BitVLA: 1-bit Vision-Language-Action Models for Robotics Manipulation

**Authors:** Hongyu Wang, Chuyan Xiong, Ruiping Wang, Xilin Chen

**Year:** 2025 · **Citations:** 58 · **arXiv:** [2506.07530](https://arxiv.org/abs/2506.07530)

**Summary:** BitVLA is a VLA with ternary (1-bit) weights whose vision encoder is also compressed to 1.58 bits, greatly reducing memory use.

### 305. Running VLAs at Real-time Speed

**Authors:** Yunchao Ma, Yizhuang Zhou, Yunhuan Yang, Tiancai Wang, Haoqiang Fan

**Year:** 2025 · **Citations:** 58 · **arXiv:** [2510.26742](https://arxiv.org/abs/2510.26742)

**Summary:** This paper shows how to run a π₀-level VLA at 30 Hz on a single consumer GPU by eliminating inference overheads, and proposes a full streaming inference framework.

### 306. Spec-VLA: Speculative Decoding for Vision-Language-Action Models with Relaxed Acceptance

**Authors:** Songsheng Wang, Rucheng Yu, Zhihang Yuan, Chao Yu, Feng Gao, Yu Wang, Derek F. Wong

**Year:** 2025 · **Citations:** 55 · **arXiv:** [2507.22424](https://arxiv.org/abs/2507.22424)

**Summary:** Spec-VLA brings speculative decoding to VLAs and relaxes the acceptance rule using distances between action tokens to increase speed.

---

## Addendum (16 December 2026): general papers used in this project

Not VLA papers and not counted in the 306. Titles and authors from arXiv; no citation counts collected.

### A1. Leveraging the true depth of LLMs

**Authors:** Ramón Calvo González, Daniele Paliotta, Matteo Pagliardini, Martin Jaggi, François Fleuret

**Year:** 2025 · **arXiv:** [2502.02790](https://arxiv.org/abs/2502.02790)

**Summary:** Consecutive transformer layers run in parallel pairs without retraining: 1.19x throughput on Llama 2 7B for a 1.5% average accuracy loss. Tested here on SigLIP (`vitpar`): 1.27x per pair, 0.37 ms per call, and a larger change in actions than skipping two Gemma layers.

### A2. SNLP: Layer-Parallel Inference via Structured Newton Corrections

**Authors:** Ligong Han, Kai Xu, Hao Wang, Akash Srivastava

**Year:** 2026 · **arXiv:** [2605.17842](https://arxiv.org/abs/2605.17842)

**Summary:** Treats the hidden states across layers as the solution of a nonlinear equation and solves it with parallel Newton-style updates, with training that makes the cheap updates stable. Related here to running SigLIP layers side by side from an earlier frame's hidden states.

### A3. FlashFormer: Whole-Model Kernels for Efficient Low-Batch Inference

**Authors:** Aniruddha Nrusimha, William Brandon, Mayank Mishra, Yikang Shen, Rameswar Panda, Jonathan Ragan-Kelley, Yoon Kim

**Year:** 2025 · **arXiv:** [2505.22758](https://arxiv.org/abs/2505.22758)

**Summary:** Fuses a whole transformer forward pass into one kernel to avoid launch overhead and memory stalls at low batch. Aimed at decoding; this project's prefix pass is limited by arithmetic instead (REPORT.md).

### A4. When Better Teachers Don't Make Better Students: Revisiting Knowledge Distillation for CLIP Models in VQA

**Authors:** Pume Tuchinda, Parinthapat Pengpun, Romrawin Chumpu, Patomporn Payoungkhamdee, Sarana Nutanong, Peerat Limkonchotiwat

**Year:** 2025 · **arXiv:** [2511.17886](https://arxiv.org/abs/2511.17886)

**Summary:** A systematic study of distilling CLIP-style vision encoders that finds stronger teachers do not reliably give better students. A caution for shrinking SigLIP.

---

*Citation counts are as retrieved and are not re-verified continuously. arXiv links point to the abstract pages.*
