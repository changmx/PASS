粒子自旋与极化追踪
==================

PASS 可在六维粒子坐标之外，为每个宏粒子追踪一个三分量极化矢量。
自旋更新与原有轨道跟踪使用同一元件及积分切片顺序。目前采用被动自旋模型，
自旋不反作用于洛伦兹力决定的粒子轨道。该功能默认关闭，已有输入文件的
轨道跟踪方式保持不变。

配置参数
--------

在 Python 中使用 ``MainConfig.spin_tracking`` 的
``PASS.para.schema.spin.SpinTrackingConfig`` 配置对象，或在现有 JSON 输入的
顶层加入以下字段：

.. code-block:: json

   "Spin tracking": {
       "Enabled": true,
       "Initial spin": [0.0, 1.0, 0.0],
       "Anomaly G": null,
       "Edge model": "hard-edge"
   }

.. list-table::
   :header-rows: 1
   :widths: 22 23 15 40

   * - Python 字段
     - JSON 键
     - 默认值
     - 说明
   * - ``enabled``
     - ``Enabled``
     - ``false``
     - 启用粒子级自旋追踪。
   * - ``initial_spin``
     - ``Initial spin``
     - ``[0, 1, 0]``
     - 局部 (x, y, s) 坐标系下的有限极化矢量，模长不得大于 1。
   * - ``anomaly_g``
     - ``Anomaly G``
     - ``null``
     - 反常磁矩参数 G = (g - 2)/2；null 时根据已支持的粒子种类和电荷态选取内置值。
   * - ``edge_model``
     - ``Edge model``
     - ``"hard-edge"``
     - 包含已实现的一阶自旋边缘场项；``"body-only"`` 仅用于模型对比。

自旋矢量 ``[Sx, Sy, Ss]`` 采用局部右手参考坐标系，x 为水平方向，y 为
竖直方向，s 沿设计轨道。每次注入时，新注入粒子均赋予配置的初始极化矢量；
原有六维粒子分布输入格式不变。初始模长小于 1 表示部分矢量极化。

粒子种类及带符号电荷由 :doc:`injection` 中的参数确定。内置反常磁矩覆盖质子、
反质子、氘核、全剥离氦-3 离子、电子及正电子；其他电荷态需要给出有限且
与实际粒子相符的 ``Anomaly G``。自旋为 1 的粒子目前只计算矢量极化，不含
张量极化。六维轨道坐标使用 ``float32`` 时，自旋分量仍采用双精度。

内置的裸核反常磁矩采用
`NIST CODATA 2022 <https://physics.nist.gov/cuu/Constants/Table/allascii.txt>`_ 数据。
设磁矩为 :math:`\mu`，质量为 :math:`m`，电荷为 :math:`Ze`，自旋量子数为
:math:`I`，则 :math:`G=(\mu/\mu_N)(m/m_p)/(2ZI)-1`。

物理模型
--------

静止系极化矢量在实验室空间坐标轴上的变化满足 Thomas--BMT 方程：

.. math::

   \frac{d\mathbf S}{dt}=\boldsymbol\Omega\times\mathbf S,\qquad
   \boldsymbol\Omega=-\frac{q}{m}\left[
   \left(G+\frac{1}{\gamma}\right)\mathbf B
   -\frac{G\gamma}{\gamma+1}(\boldsymbol\beta\cdot\mathbf B)\boldsymbol\beta
   -\left(G+\frac{1}{\gamma+1}\right)
        \boldsymbol\beta\times\frac{\mathbf E}{c}\right].

其中 q 为带符号的粒子电荷，m 为静质量，
:math:`\boldsymbol\beta=\mathbf v/c`，:math:`\gamma` 为该粒子相对论因子。
程序在相应轨道积分子步利用粒子的能量和动量进行自旋更新，采用有限旋转
保持自旋模长，计算误差受浮点精度限制。在弯转元件中，局部参考坐标轴的
几何转动与磁场引起的自旋进动分别处理。

主要元件模型及适用条件：

* 对理想扇形偏转磁铁轴上参考粒子，按 PASS 的弯转角符号约定，
  自旋在局部参考系绕 y 轴旋转 :math:`-G\gamma\theta` ，其中
  :math:`\theta` 为带符号弯转角。正常/斜多极场以及已实现的硬边缘场
  自旋项均在相应的原有轨道积分步骤计算。
* 均匀螺线管体场采用解析自旋映射。对理想轴上粒子，绕 s 轴旋转角为
  :math:`-(1+G)k_s L` 。固定物理场、归一化场强及边缘场近似见
  :doc:`element/solenoid`。
* :doc:`element/exciter` 采用极板横向电场，:doc:`element/ac_dipole`、
  :doc:`element/kicker` 和 :doc:`element/bump` 采用磁场。自旋和轨道使用相同的
  带符号冲量。纯偶极磁场薄踢在随动量旋转的坐标系中采用固定场轴的解析解。
  含高阶多极场的薄踢采用中点动量。
* 射频腔自旋更新基于原有射频映射给出的粒子到达时间和动量、能量变化，
  积分理想纵向电场引起的自旋转动，不计算腔内完整三维场。
* ``body-only`` 省略自旋边缘场项，不改变原有粒子轨道映射及局部
  参考坐标的几何转动。此选项用于定量分析模型差异，不代表实际磁铁的改造。

配置示例
--------

将下面的 Python 程序保存为 ``spin_example.py``。示例包含长度为 2 m 的
束线、400 MeV 质子束、一个偏转磁铁、一个四极铁及一个有限长度螺线管，
无需外部光学或粒子分布文件。

.. code-block:: python

   from PASS.para.api import (
       MainConfig, Sequence, SpinMonitorItem, SpinTrackingConfig, generate_input,
   )
   from PASS.para.schema.bunch import BunchConfig, InjectionItem
   from PASS.para.schema.elements import QuadrupoleItem, SBendItem, SolenoidItem

   main = MainConfig(
       beam_name="proton", num_turns=1, circumference=2.0, backend="cpu",
       spin_tracking=SpinTrackingConfig(enabled=True, initial_spin=[0.0, 0.0, 1.0]),
   )
   main.timing.mode = "off"
   rows = [
       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
       [0.001, 0.0003, 0.002, -0.0001, 0.0, 0.01],
       [-0.002, 0.001, 0.001, 0.004, 0.0, -0.01],
       [0.0, 0.0, 0.001, 0.0, 0.0, 0.0],
   ]
   bunch = BunchConfig(
       kinetic_energy=400e6, num_real_particles=4, num_macro_particles=4,
       insert_particle=rows,
   )
   sequence = Sequence()
   sequence.add("injection", InjectionItem(random_seed=33, bunches=[bunch]))
   sequence.add("B1", SBendItem(
       s=1.0, length=1.0, k0l=0.2, num_slices=8,
       model="rot-kick-rot", integrator="uniform",
   ))
   sequence.add("Q1", QuadrupoleItem(
       s=1.5, length=0.5, k1l=0.35, num_slices=8,
       model="mat-kick-mat", integrator="uniform",
   ))
   sequence.add("S1", SolenoidItem(s=2.0, length=0.5, bz=0.2, num_slices=4))
   sequence.add("spin_end", SpinMonitorItem(s=2.0, particle_ids=[1, 2, 3, 4]))
   generate_input(main, sequence, "spin_example.json")

.. code-block:: console

   python spin_example.py
   python -m PASS.validation spin_example.json
   pass-run spin_example.json --output spin_runs --task-name cpu_spin

在受支持的 NVIDIA GPU 及兼容 CuPy/CUDA 环境中，可使用相同输入并指定 GPU：

.. code-block:: console

   pass-run spin_example.json --backend=gpu --output spin_runs --task-name gpu_spin

:doc:`monitor/spinmonitor` 的结果保存在本次运行的 ``particle/spin/``
目录中。分析时应同时比较平均极化率与存活粒子数。若需进行关闭自旋追踪的
对照计算，请移除全部 SpinMonitor 命令，省略自旋配置或将 Enabled 设为 false。

适用范围与验证
--------------

目前建议在受支持的元件模型下开展单束流自旋追踪。CPU 后端支持 Injection、
Drift、Marker、SBend、Quadrupole、Sextupole、Octupole、Multipole、Solenoid、
RFCavity、Exciter、ACDipole、Kicker、Bump 以及受支持的束团排序、切片和监视器命令。
GPU 后端支持 Injection、
Drift、Marker、SBend、Quadrupole、Sextupole、Octupole、Multipole、纯均匀
轴向场且无安装误差的 Solenoid、RFCavity、Exciter、ACDipole、Kicker、Bump 和 SpinMonitor。
GPU 螺线管自旋追踪不支持多极场叠加、场误差、安装误差及元件内部空间电荷；
在 GPU 上使用固定物理场时，即使关闭自旋追踪，也要求螺线管为纯均匀轴向场且无安装误差。

程序将拒绝不支持的命令组合、集体效应、元件内部空间电荷以及上游尚未实际
执行的 SBend 爬升场文件输入；运行前请执行 :doc:`input_validation`。
Twiss 传输映射尚无自旋模型。目前不支持任意三维场图、张量极化、自旋反作用
及 EDM 计算。硬边缘场自旋项、理想射频能量增益及均匀螺线管模型不能代替
实测场图或实际自旋调控系统。

CPU/GPU 对照可采用相同的注入坐标，检查关闭自旋时的粒子轨道一致性、
理想轴上偏转磁铁与螺线管的解析自旋转角、自旋模长以及积分切片收敛性。
定量分析多圈自旋演化时，建议使用双精度轨道坐标，并采用足够的积分步数
分辨相关共振过程。即使自旋模长守恒，进动相位也可能有误差，需单独比较累积相位。
SpinMonitor 应放在跟踪实际到达的边界。轨道映射逐粒子判定损失，若存活粒子的
自旋分量出现非有限值，监视器采样或运行结束检查会报错。
