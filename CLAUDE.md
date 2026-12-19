# myCobot 280 Jetson Nano — 로봇 조작 연습 프로젝트

> 이 파일은 Claude가 이 저장소에서 코드를 짤 때 따르는 기준 문서다.
> 조사일: 2026-12-19. 공식 문서끼리도 값이 다른 경우가 많으니 **「실물에서 확인할 것」** 항목은 첫 접속 때 반드시 확인하고 이 문서를 갱신한다.

## 0. 목표와 현재 단계

| 단계 | 내용 | 상태 |
|---|---|---|
| **1. 코드 제어** | pymycobot으로 각도/좌표/그리퍼를 직접 제어하고 pick & place까지 | **지금 하는 것** |
| 2. LLM 제어 | LLM이 도구(move_to, grip 등)를 호출해 로봇을 움직이는 하네스 (Code as Policies / Gemini Robotics-ER 스타일) | 나중 |
| 3. VLA 구동 | 직접 모은 데모로 SmolVLA → π0.5 파인튜닝, GPU 서버에서 추론 | 나중 |

**핵심 감각:** 2·3단계도 결국 1단계의 `send_angles` / `send_coords` / `set_gripper_value`를 만들어내는 것. 1단계 API 레이어를 깔끔하게 만들어 두면 그대로 재사용된다.

---

## 1. 하드웨어 (사진 IMG_2482/2483 기준)

- **모델:** Elephant Robotics **myCobot 280 Jetson Nano** (SN ER28003230500157, 제조 2025-12-03)
- 6축, 가반하중 250 g, 작업 반경 280 mm, 반복정밀도 ±0.5 mm, 본체 약 1 kg
- 전원: **DC 12V 60W 어댑터** (USB 전원으로는 팔이 안 움직임)
- 엔드이펙터: **적응형 그리퍼(Adaptive Gripper)** — 흰색, 검은 패드. 잡기 폭 20–45 mm, 최대 150 g
- 베이스에 USB·HDMI·이더넷이 연결된 상태

### 내부 제어 구조
```
[Jetson Nano (베이스 안, Ubuntu)]  ← 여기서 파이썬 코드 실행
        │ UART /dev/ttyTHS1 @ 1,000,000 baud
        ▼
[ATOM 보드 (팔 끝, ESP32, AtomMain 펌웨어)]  ← IK/FK, 보간, 가감속 담당 (비공개)
        │ 시리얼 서보 버스
        ▼
[서보 J1~J6] + [그리퍼 = 서보 ID 7]
```
- 좌표 → 관절각 변환(IK)은 **ATOM 보드가 한다.** 우리는 목표만 보낸다.
- 서보 엔코더 0–4096, 2048 = 0°.
- **하드웨어 비상정지 버튼 없음.**

### 베이스 포트
전원 버튼, DC 잭, 40핀 GPIO(라즈베리파이 BCM 호환, 3.3V), Type-C(Jetson 전용), HDMI, USB ×3, 이더넷, Micro-USB.
팔 끝 ATOM: 5×5 LED, 버튼, 그리퍼 서보 포트, IO 핀(G19/22/23/33), Grove, Type-C(펌웨어 업로드용).

---

## 2. 접속 방법

| 항목 | 값 |
|---|---|
| 사용자 | `er` |
| 비밀번호 | `Elephant` (일부 이미지에서는 `aibot1234`) |
| OS | 2024-10 이후 출하분은 **Ubuntu 20.04** 커스텀 이미지 (구형은 18.04) |
| Python | 3.8 (20.04 이미지 기준) |
| ROS | ROS1 Noetic `~/catkin_ws`, ROS2(Foxy 추정) `~/colcon_ws` |

접속 방법:
1. **모니터+키보드:** HDMI + USB. 가장 확실함
2. **SSH:** `ssh er@<로봇IP>` — 이더넷을 노트북/공유기에 연결 후 `ifconfig`로 IP 확인
3. **VNC:** 사전 설정되어 있음, 같은 비밀번호
4. 핫스팟 `ElephantRobotics_AP_XXXX`가 자동으로 켜질 수 있음 (끄려면 `~/.config/autostart/hotspot_on.desktop` 이동)

---

## 3. 첫 구동 순서 (반드시 이 순서)

### 3-1. 실물에서 확인할 것 (읽기 전용, 팔 안 움직임)
```bash
lsb_release -a                     # Ubuntu 18.04 vs 20.04
cat /proc/device-tree/model; free -h   # Jetson Nano 2GB vs 4GB (문서상 2GB 가능성)
python3 --version
pip3 show pymycobot                # 3.6.0 미만이면 MyCobot280 클래스 없음
ls /dev/ttyTHS*                    # ttyTHS1 존재 확인
groups                             # dialout 포함 여부
ls /opt/ros                        # ROS 배포판
nmcli device                       # Wi-Fi 유무
```
- pymycobot이 오래됐으면: `pip3 install -U pymycobot --user` (현재 최신 4.0.8)
- 권한 에러 시: `sudo usermod -aG dialout er` 후 재로그인

### 3-2. 통신 확인 (팔 안 움직임)
```python
from pymycobot import MyCobot280
mc = MyCobot280("/dev/ttyTHS1", 1000000)   # baud 꼭 명시 (기본값 115200)
print(mc.get_system_version())             # ATOM 펌웨어 버전
print(mc.is_power_on(), mc.is_all_servo_enable(), mc.get_error_information())
print([mc.get_servo_data(i, 5) for i in range(1, 8)])  # 서보 ID 1~7 응답 확인
print(mc.get_angles(), mc.get_coords())
print(mc.is_torque_gripper())              # 그리퍼 종류 (1=힘제어형, 0=구형)
mc.set_color(0, 255, 0)                    # 팔 끝 LED 초록 → 통신 OK
```
- 응답 없음 / `-1` → baud 115200으로 재시도, 다른 프로세스(myBlockly, ROS)가 포트를 잡고 있는지 확인

### 3-3. 첫 움직임
1. 베이스를 책상에 고정 (빠른 동작 시 넘어짐)
2. 반경 280 mm + 위쪽 약 45 cm 비우기
3. `send_angles`로 **속도 15–30**, 한 관절씩 ±20°
4. 그리퍼 열기/닫기
5. 그 다음에야 좌표 이동

---

## 4. pymycobot 핵심 API 치트시트

```python
from pymycobot import MyCobot280          # 구형 MyCobot 클래스는 쓰지 않는다
mc = MyCobot280("/dev/ttyTHS1", 1000000)
```

| 분류 | 함수 | 메모 |
|---|---|---|
| 전원 | `power_on()`, `power_off()`, `is_power_on()` | power_off 시 팔이 떨어짐 |
| 서보 | `release_all_servos()`, `focus_all_servos()` | release 시 팔이 **중력으로 떨어짐** — 손으로 받칠 것 |
| 관절 이동 | `send_angles([j1..j6], speed)`, `send_angle(id, deg, speed)` | 단위 도, speed 1–100 |
| 좌표 이동 | `send_coords([x,y,z,rx,ry,rz], speed, mode)` | mm·도, mode 0=관절보간(관대), 1=직선 |
| 상태 읽기 | `get_angles()`, `get_coords()` | 실패 시 `-1` 또는 `[]` |
| 동기 이동 | `sync_send_angles(a, sp, timeout)`, `sync_send_coords(c, sp, mode, timeout)` | **타임아웃이어도 1을 반환** → 이후 `get_angles()`로 검증 |
| 대기 | `is_moving()`, `is_in_position(data, flag)` | flag 0=각도, 1=좌표 |
| 정지 | `stop()`, `pause()`, `resume()` | 관절 잠긴 채 정지 (안전한 정지) |
| 기구학 | `angles_to_coords(a)`, `solve_inv_kinematics(coords, cur_angles)` | 이동 전 도달 가능 여부 확인용 |
| 모드 | `set_fresh_mode(0/1)` | 0=큐 순차 실행(예측 가능, 직선이동시 필요), 1=최신 명령 우선(텔레옵/추종용) |
| 조그 | `jog_angle`, `jog_coord`, `jog_increment_coord` | |
| 그리퍼 | `set_gripper_state(0/1, speed)`, `set_gripper_value(0–100, speed)`, `get_gripper_value()` | 0=열림/1=닫힘. **`set_gripper_mode`는 280에 없음** |
| 에러 | `get_error_information()`, `clear_error_information()` | 0 정상, 1–6 관절 한계초과, 16–19 충돌, 32 IK 해 없음, 33–34 직선 해 없음 |
| LED | `set_color(r,g,b)` | |
| 드래그 | `set_free_mode(1)` | 손으로 끌어서 티칭 |

**중요: 이동 명령은 ATOM이 "받았다"고 하면 바로 리턴한다. 이동 완료를 기다리지 않는다.** → `sync_*`나 `is_moving()` 폴링, 또는 `time.sleep` 필요.

### 좌표계
- 원점 = 베이스 중심, 단위 mm / 도, 자세는 **ZYX 오일러**
- 허용 범위: x, y −293…293, z −128…434
- 모든 관절 0° = 팔이 위로 곧게 선 자세
- 그리퍼가 아래를 보는 자세는 대략 `rx≈-180, ry≈0` 근처 (실측으로 확인할 것)

### 관절 한계 (도) — 출처마다 다름, 가장 보수적인 값을 쓴다
| | J1 | J2 | J3 | J4 | J5 | J6 |
|---|---|---|---|---|---|---|
| 코드에서 쓸 값 (보수적) | ±165 | ±135 | ±150 | ±145 | −155…+160 | ±175 |

실제 값은 `get_joint_min_angle(j)` / `get_joint_max_angle(j)`로 읽어서 갱신.

---

## 5. 코드 작성 규칙 (Claude가 지킬 것)

1. **클래스:** 항상 `MyCobot280("/dev/ttyTHS1", 1000000)`. 로컬 실행/원격 실행은 설정 하나로 바꿀 수 있게 (`MyCobot280Socket(ip, 9000)`과 API 동일).
2. **안전 레이어를 먼저 만들고 모든 스크립트는 그걸 통해서만 움직인다.**
   - 관절각을 위 표의 한계로 clip
   - 좌표는 작업 박스로 clamp (초기값 예: x 100~250, y −150~150, z 테이블높이+30 이상 ~ 300) — 실측 후 갱신
   - 기본 속도 ≤ 30, 상한 50
   - 이동 후 `get_angles()`/`get_coords()`로 도착 검증, `get_error_information()` 확인
   - `get_*`가 `-1`/`[]`이면 재시도, 그래도 실패면 마지막 유효값 유지하고 동작 중단
3. **팔을 떨어뜨리는 호출 금지:** `release_all_servos()`, `power_off()`는 스크립트에 넣지 않는다 (드래그 티칭 스크립트에서만, 경고 출력 후 사용자 확인).
4. **Ctrl+C 처리:** `KeyboardInterrupt`에서 `mc.stop()` 호출.
5. **포트 단일 점유:** 동시에 한 프로세스만 `/dev/ttyTHS1` 사용. myBlockly·ROS 노드와 같이 돌리지 않는다.
6. **좌표 이동 전** 가능하면 `solve_inv_kinematics`로 도달 가능 여부 확인. 특이점(J5≈0, 손목 일직선) 근처에서 `mode=1` 피하기.
7. 새 스크립트는 처음엔 **dry-run(출력만)** 옵션을 지원한다.
8. Jetson 쪽 Python 버전(3.8 예상)에서 돌아야 한다 → f-string OK, `match`문·3.9+ 타입 문법(`list[int]`) 금지.

---

## 6. 1단계 연습 커리큘럼

| # | 스크립트 | 배우는 것 |
|---|---|---|
| 00 | `00_check.py` | 버전·포트·서보·에러 읽기만 (3-2 내용) |
| 01 | `01_angles.py` | 홈 자세, 관절 하나씩 ±20°, `sync_send_angles` |
| 02 | `02_read_pose.py` | 드래그 모드로 손으로 옮기고 `get_angles`/`get_coords` 실시간 출력 → 좌표 감각 익히기 |
| 03 | `03_coords.py` | 02에서 기록한 좌표로 `send_coords` 복귀, mode 0 vs 1 비교, x/y/z 한 축씩 이동 |
| 04 | `04_gripper.py` | 열기/닫기/값 지정, 물체 잡기 테스트 |
| 05 | `05_pick_place.py` | 접근(위) → 하강 → 잡기 → 상승 → 이동 → 하강 → 놓기 |
| 06 | `06_teach_replay.py` | 웨이포인트 기록(JSON) → 재생 |
| 07 | `07_remote.py` | 노트북에서 `MyCobot280Socket`으로 원격 제어 |
| 08 | `08_camera.py` | USB 카메라 + ArUco/색상 검출 → 픽셀→로봇 좌표 변환(호모그래피) |

08까지 오면 2단계(LLM이 `pick(x,y)`를 호출)로 바로 넘어갈 수 있다.

### 권장 저장소 구조
```
robot/            # 공통 라이브러리
  config.py       # 포트, baud, 속도, 작업 박스, 관절 한계, 로컬/원격 모드
  arm.py          # SafeArm: 안전 레이어 래퍼 (move_angles, move_to, grip, home, stop)
scripts/          # 위 커리큘럼 00~08
data/             # 기록한 웨이포인트, 캘리브레이션 결과
```

### 개발 흐름
- Mac에서 코드 작성 → `rsync`/`git`으로 Jetson에 보내서 실행 (또는 VS Code Remote-SSH)
- 또는 Jetson에서 `Server_280.py`를 띄우고 Mac에서 원격 실행 (7절)

---

## 7. 노트북에서 원격 제어

Jetson에서:
```bash
git clone https://github.com/elephantrobotics/pymycobot
# demo/Server_280.py 수정:
#   "/dev/ttyAMA0" → "/dev/ttyTHS1" (baud 1000000 유지)
#   ifname = "wlan0" → "eth0" (실제 IP가 있는 인터페이스)
#   import RPi.GPIO 에러 시 GPIO 관련 줄 주석 처리
python3 demo/Server_280.py      # TCP 9000 대기
```
Mac에서:
```python
from pymycobot import MyCobot280Socket
mc = MyCobot280Socket("<로봇IP>", 9000)   # 이후 API 동일
```
- 인증 없음, 클라이언트 1개만 → 신뢰할 수 있는 LAN에서만.
- 왕복 지연이 생기므로 빠른 제어 루프는 Jetson 로컬이 낫다.

---

## 8. 자주 생기는 문제

| 증상 | 원인 / 해결 |
|---|---|
| 응답 없음 | baud 미지정(기본 115200) → 1000000 명시. 안 되면 115200 시도. 포트를 다른 프로세스가 점유 |
| `Permission denied: /dev/ttyTHS1` | `sudo usermod -aG dialout er` 후 재로그인 |
| `get_angles()` → `-1`/`[]` | 통신 실패 또는 전원 off → `power_on()` |
| `AttributeError: MyCobot280` | pymycobot 구버전 (이미지 기본 3.1.6) → 업그레이드 |
| 그리퍼 안 움직임 | ATOM 서보 포트 연결 확인, `is_torque_gripper()`로 종류 확인 |
| 좌표 이동 안 함 | 도달 불가 / IK 해 없음 → `get_error_information()` 32~34, mode 0으로 재시도 |
| 직선이 직선이 아님 | `set_fresh_mode(0)` + `mode=1` |
| 관절 떨림 | 과부하/PID → 속도 낮추기, 필요시 재캘리브레이션 |
| 0점이 틀어짐 | 서보 풀고 각 관절 홈 마크 맞춘 뒤 `set_servo_calibration(j)` (꼭 필요할 때만) |
| ArUco 예제 에러 | aikit 예제는 OpenCV 4.6 구 API 사용 → `ArucoDetector` 신 API로 포팅 |

펌웨어 갱신은 로봇 안의 Ubuntu에서 **myStudio**로 ATOM만 한다 (공식 펌웨어만). Transponder 모드는 M5 모델 전용이라 해당 없음.

---

## 9. 2단계 — LLM 하네스 (메모)

- 제목에 "harness"가 들어간 Google **로봇** 논문은 못 찾음. 후보:
  - **AutoHarness** (Google DeepMind, 2026-02, arXiv 2603.03329) — LLM이 직접 코드 하네스를 작성. 로봇이 아닌 텍스트 게임
  - **Gemini Robotics 1.5 / ER 1.5 → ER 2** (2025–2026) — ER이 오케스트레이터로서 도구(VLA, 이동 API)를 호출. ER 2는 API 공개(`gemini-robotics-er-2-preview`)
  - **Code as Policies** (2022) — LLM이 로봇 API를 쓰는 파이썬 코드를 생성. 재현하기 가장 쉬움
  - **어떤 논문인지 사용자에게 확인 필요.**
- 구조: **Jetson = 얇은 로봇 서버**(pymycobot + 안전 clamp, HTTP/MCP 노출), **노트북 = LLM 에이전트 루프**(Claude/Gemini API). Jetson에서 최신 LLM SDK는 Python 버전 문제로 설치가 어려울 수 있음.
- 노출할 도구: `get_scene()`, `locate(name)`, `move_to(x,y,z)`, `open_gripper()`, `close_gripper()`, `pick(x,y)`, `place(x,y)`, `home()`, `stop()`
- 인식: 고정 탑뷰 USB 카메라 → VLM이 2D 점 반환 → 호모그래피로 로봇 x,y → z는 고정
- 참고 구현: [google-gemini/robotics-samples](https://github.com/google-gemini/robotics-samples) (`live-api/agent`의 Embodiment 클래스 → `MyCobotEmbodiment` 작성이 좋은 캡스톤), [TommyZihao/vlm_arm](https://github.com/TommyZihao/vlm_arm) (myCobot 280 Pi), [neka-nat/mycobot-mcp](https://github.com/neka-nat/mycobot-mcp)
- 안전은 프롬프트가 아니라 **도구 레이어**에서 강제 (작업 박스, 속도 상한, 실행 전 y/n 확인, 최대 스텝 수).

## 10. 3단계 — VLA (메모)

- 제로샷은 안 됨(이 로봇이 사전학습 데이터에 없음) → **자체 데모 50~200개 수집 후 파인튜닝** 필수
- 추천: **SmolVLA (450M)** 먼저 → 다음 **π0.5** (LeRobot `pi05`, LoRA). OpenVLA 7B는 A5000 24GB로 학습 불가
- 구조: Jetson은 로봇 브리지만 (LeRobot은 Python ≥3.12라 Jetson에서 안 돌아감). 학습/추론은 연구실 GPU PC (2× RTX A5000, Windows라면 WSL2 Ubuntu 22.04)
- 제어 주기는 **10 Hz** 정도로 잡기 (serial send+read 기준), 액션 청크 사용
- 커뮤니티 LeRobot 플러그인: [CaseyLi-Ag/Lerobot-for-Mycobot280JN](https://github.com/CaseyLi-Ag/Lerobot-for-Mycobot280JN) (280 JN 전용, 리더-팔로워/키보드 텔레옵), [PARKBONG/lerobot-robot-mycobot280](https://github.com/PARKBONG/lerobot-robot-mycobot280)
- 데이터: LeRobotDataset v3, `observation.state` 7 = 6관절(도) + 그리퍼, `action` 7, 카메라 2대(고정 3인칭 + 손목), 카메라 위치는 수집과 배포 시 동일하게

---

## 11. 출처

- 공식 문서 (JN): https://docs.elephantrobotics.com/docs/mycobot_280_jn_en/
- pymycobot: https://github.com/elephantrobotics/pymycobot (API 문서 `docs/MyCobot_280_en.md`, 원격 서버 `demo/Server_280.py`)
- ROS1: https://github.com/elephantrobotics/mycobot_ros (`noetic` 브랜치, `mycobot_280/mycobot_280jn`)
- ROS2: https://github.com/elephantrobotics/mycobot_ros2 (`foxy`/`galactic`, JN용 MoveIt2 없음)
- 비전 예제: https://github.com/elephantrobotics/aikit_V2 (`AiKit_280JN/scripts/`)
- myStudio: https://github.com/elephantrobotics/myStudio/releases
