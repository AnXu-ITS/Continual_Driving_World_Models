"""生成 SUMO 反应式匝道并线场景文件（`.net.xml` / `.rou.xml` / `.sumocfg`）。

- 几何（加速车道 + 换道并线，而非严格优先的合流路口——后者会让匝道车永远排在主线车之后，
  无法表达"自车并到 trailing 前方"的并线语义）：
    * `main_in`（单车道主线）→ 汇入点 J
    * `ramp`（单车道匝道）→ J 的**加速车道**（`main_out` 的 lane 1）
    * `main_out`（双车道：lane 0 = 主路直行，lane 1 = 加速车道）→ B
    * 自车在 lane 1 上加速追赶，经 TraCI `changeLane` 并到 lane 0（trailing 在 lane 0 上让/不让）。
- 路权：汇入点 J 是"加车道"（ramp→lane1、main_in→lane0 互不冲突），无让行冲突；
  A/B 差异只来自 trailing 的**行为层**速度响应（见 `src/env/sumo_scenario.py`）。
- 本脚本可被 import（`from generate_sumo_network import generate`），也可直接运行。
- 无 netconvert 时：仍写入 `.rou.xml` / `.sumocfg` / 输入文件，并写出一份内嵌的手写 `.net.xml`
  （best-effort，建议在装有 SUMO 的环境重跑本脚本以覆盖它）。

用法：
    python generate_sumo_network.py [--out-dir DIR] [--check]
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# 场景几何常量（必须与 src/env/sumo_scenario.py 中的常量保持一致）
MAIN_IN, MAIN_OUT, RAMP = "main_in", "main_out", "ramp"
A, J, B, R = "A", "J", "B", "R"

NODES_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<nodes>
  <node id="{A}" x="0" y="0"/>
  <node id="{J}" x="300" y="0"/>
  <node id="{B}" x="800" y="0"/>
  <node id="{R}" x="150" y="-40"/>
</nodes>
"""

EDGES_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<edges>
  <!-- 汇入点上游：单车道主线 -->
  <edge id="{MAIN_IN}" from="{A}" to="{J}" priority="10" numLanes="1" speed="30.0"/>
  <!-- 汇入点下游：双车道（lane 0 直行主线，lane 1 加速车道） -->
  <edge id="{MAIN_OUT}" from="{J}" to="{B}" priority="10" numLanes="2" speed="30.0"/>
  <!-- 匝道：并入 main_out 的 lane 1（加速车道） -->
  <edge id="{RAMP}" from="{R}" to="{J}" priority="2" numLanes="1" speed="30.0"/>
</edges>
"""

CONNECTIONS_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<connections>
  <connection from="{MAIN_IN}" to="{MAIN_OUT}" fromLane="0" toLane="0"/>
  <connection from="{RAMP}" to="{MAIN_OUT}" fromLane="0" toLane="1"/>
</connections>
"""

# 固定 car-following 安全参数（§9.1）：A/B 完全一致。sigma=0 → Krauss 跟驰确定性（§9.2 复现前提）。
# tau=0.5 / minGap=1.0：这是 SUMO 的**安全地板**（Krauss 防追尾 + 换道安全间隙），与 regimes 的
# 行为层 headway(1.6s) 解耦。取较小值使换道安全间隙 ≈ 0.5*15+1 = 8.5m，从而自车能在
# regimes 均衡 headway（≈28m）内安全并线（20m 抽象间隙在物理层不可行）。
ROUTES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
        xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
  <vType id="managed" vClass="passenger" length="5.0" maxSpeed="30.0"
         accel="2.6" decel="4.5" emergencyDecel="9.0" sigma="0.0" tau="0.5" minGap="1.0"
         carFollowModel="Krauss"/>
  <vType id="background" vClass="passenger" length="5.0" maxSpeed="30.0"
         accel="2.0" decel="4.0" emergencyDecel="9.0" sigma="0.0" tau="0.5" minGap="1.0"
         carFollowModel="Krauss"/>

  <route id="ego_route" edges="ramp main_out"/>
  <route id="main_route" edges="main_in main_out"/>
  <route id="ahead_route" edges="main_out"/>
</routes>
"""

SUMOCFG_XML = """<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
               xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
  <input>
    <net-file value="ramp_merge.net.xml"/>
    <route-files value="ramp_merge.rou.xml"/>
  </input>
  <time>
    <begin value="0"/>
    <end value="600"/>
    <step-length value="0.2"/>
  </time>
  <processing>
    <!-- 碰撞后移除车辆（可计数、确定）；由 SafetyAudit 在 step 内记录 -->
    <collision.action value="remove"/>
  </processing>
  <random_number>
    <!-- 确定性：关闭随机 departure，固定 seed（resume 时由 TraCI 覆盖 seed） -->
    <random value="false"/>
    <seed value="0"/>
  </random_number>
</configuration>
"""

# 内嵌的手写 .net.xml（无 netconvert 时的 best-effort 兜底；建议用 netconvert 重新生成）。
# 结构镜像 netconvert 1.27 输出：main_in(1车道) → J → main_out(2车道, lane1=加速车道) + ramp。
EMBEDDED_NET_XML = f"""<?xml version="1.0" encoding="UTF-8"?>
<net version="1.20" junctionCornerDetail="5" limitTurnSpeed="5.50"
     xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
     xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/net_file.xsd">
  <location netOffset="0.00,40.00" convBoundary="0.00,0.00,800.00,40.00"
            origBoundary="0.00,-40.00,800.00,0.00" projParameter="!"/>

  <edge id=":J_0" function="internal">
    <lane id=":J_0_0" index="0" speed="30.00" length="4.96" shape="286.56,34.76 289.92,38.40"/>
  </edge>
  <edge id=":J_1" function="internal">
    <lane id=":J_1_0" index="0" speed="30.00" length="4.68" shape="286.50,38.40 289.92,35.20"/>
  </edge>

  <edge id="{MAIN_IN}" from="{A}" to="{J}" priority="10">
    <lane id="main_in_0" index="0" speed="30.00" length="286.50" shape="0.00,38.40 286.50,38.40"/>
  </edge>
  <edge id="{MAIN_OUT}" from="{J}" to="{B}" priority="10">
    <lane id="main_out_0" index="0" speed="30.00" length="510.08" acceleration="1" shape="289.92,35.20 800.00,35.20"/>
    <lane id="main_out_1" index="1" speed="30.00" length="510.08" shape="289.92,38.40 800.00,38.40"/>
  </edge>
  <edge id="{RAMP}" from="{R}" to="{J}" priority="2">
    <lane id="ramp_0" index="0" speed="30.00" length="140.90" shape="150.41,-1.55 286.56,34.76"/>
  </edge>

  <junction id="{A}" type="dead_end" x="0.00" y="40.00" incLanes="" intLanes="" shape="0.00,40.00 0.00,36.80"/>
  <junction id="{B}" type="dead_end" x="800.00" y="40.00" incLanes="main_out_0 main_out_1" intLanes="" shape="800.00,33.60 800.00,40.00"/>
  <junction id="{J}" type="priority" x="300.00" y="40.00" incLanes="ramp_0 main_in_0" intLanes=":J_0_0 :J_1_0"
             shape="289.92,40.00 289.92,33.60 288.81,33.58 288.43,33.55 288.04,33.48 287.58,33.38 286.97,33.21 286.15,36.31 286.50,36.80 286.50,40.00">
    <request index="0" response="00" foes="00" cont="0"/>
    <request index="1" response="00" foes="00" cont="0"/>
  </junction>
  <junction id="{R}" type="dead_end" x="150.00" y="0.00" incLanes="" intLanes="" shape="150.00,-0.00 150.82,-3.09"/>

  <connection from="{MAIN_IN}" to="{MAIN_OUT}" fromLane="0" toLane="0" via=":J_1_0" dir="s" state="M"/>
  <connection from="{RAMP}" to="{MAIN_OUT}" fromLane="0" toLane="1" via=":J_0_0" dir="s" state="M"/>
  <connection from=":J_0" to="{MAIN_OUT}" fromLane="0" toLane="1" dir="s" state="M"/>
  <connection from=":J_1" to="{MAIN_OUT}" fromLane="0" toLane="0" dir="s" state="M"/>
</net>
"""


def _netconvert_candidates() -> list[str]:
    """返回 netconvert 可执行文件候选路径。"""
    cands = []
    env = os.environ.get("SUMO_HOME")
    if env:
        cands.append(str(Path(env) / "bin" / "netconvert"))
        cands.append(str(Path(env) / "bin" / "netconvert.exe"))
    cands.append("netconvert")
    return cands


def _find_netconvert() -> str | None:
    for c in _netconvert_candidates():
        if shutil.which(c) or Path(c).exists():
            return c
    return None


def write_input_files(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ramp_merge.nod.xml").write_text(NODES_XML, encoding="utf-8")
    (out_dir / "ramp_merge.edg.xml").write_text(EDGES_XML, encoding="utf-8")
    (out_dir / "ramp_merge.con.xml").write_text(CONNECTIONS_XML, encoding="utf-8")


def write_routes_and_config(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ramp_merge.rou.xml").write_text(ROUTES_XML, encoding="utf-8")
    (out_dir / "ramp_merge.sumocfg").write_text(SUMOCFG_XML, encoding="utf-8")


def build_net_with_netconvert(out_dir: Path, netconvert: str) -> str:
    """用 netconvert 从 nod/edg/con 生成 net.xml（保证 schema 与路权正确）。返回命令输出。"""
    cmd = [
        netconvert,
        "--node-files", str(out_dir / "ramp_merge.nod.xml"),
        "--edge-files", str(out_dir / "ramp_merge.edg.xml"),
        "--connection-files", str(out_dir / "ramp_merge.con.xml"),
        "--output-file", str(out_dir / "ramp_merge.net.xml"),
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "5",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"netconvert 失败（{cmd}）：\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def generate(out_dir: str | Path | None = None, check: bool = False) -> Path:
    """生成全部场景文件；返回 out_dir。

    - 若 netconvert 可用：生成权威 `.net.xml`。
    - 否则：写入内嵌手写 `.net.xml`（best-effort）并打印警告。
    """
    out_dir = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_input_files(out_dir)
    write_routes_and_config(out_dir)

    netconvert = _find_netconvert()
    if netconvert is not None:
        build_net_with_netconvert(out_dir, netconvert)
        print(f"[generate_sumo_network] netconvert -> {out_dir / 'ramp_merge.net.xml'}")
        if check:
            _check_sumocfg(out_dir)
    else:
        (out_dir / "ramp_merge.net.xml").write_text(EMBEDDED_NET_XML, encoding="utf-8")
        print("[generate_sumo_network] 警告：未找到 netconvert，已写入内嵌手写 net.xml（"
              "建议在装有 SUMO 的环境重跑本脚本）。")
    return out_dir


def _check_sumocfg(out_dir: Path) -> None:
    """可选：启动一次 sumo 空跑，验证配置可加载（`--no-step-log --quit-on-end`）。"""
    env = os.environ.get("SUMO_HOME")
    sumo = None
    for c in (str(Path(env) / "bin" / "sumo") if env else "", "sumo"):
        if c and (shutil.which(c) or Path(c).exists()):
            sumo = c
            break
    if sumo is None:
        print("[generate_sumo_network] 跳过校验：未找到 sumo 可执行文件。")
        return
    cmd = [sumo, "-c", str(out_dir / "ramp_merge.sumocfg"), "--no-step-log", "--quit-on-end", "true"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"sumo 配置校验失败：\n{proc.stdout}\n{proc.stderr}")
    print("[generate_sumo_network] sumo 配置校验通过。")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None, help="输出目录（默认脚本所在目录）")
    parser.add_argument("--check", action="store_true", help="生成后启动 sumo 空跑校验配置")
    args = parser.parse_args()
    d = generate(args.out_dir, check=args.check)
    print(f"场景文件已生成到：{d}")
    sys.exit(0)
