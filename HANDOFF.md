# myCobot 280 Jetson Nano 인수인계 (2026-12-19)

실제 Elephant Robotics myCobot 280 Jetson Nano(6축, 어댑티브 그리퍼, SN ER2800323050157)를 Mac에서 SSH로 조작해 본 기록이다. 다음 작업자는 이 문서만 읽고 이어서 할 수 있게 정리했다.

지금까지의 코드는 `~/project/WEMINE` 저장소의 `jetson_nano_jeff` 브랜치, `robot/jetson_nano/` 아래에 있다. push하지 않았다. 이 폴더(`mycobot_jetson_nano`)는 아직 비어 있는 새 저장소다.

## 1. 연결

- 로봇: `er@192.168.2.2`. Mac의 인터넷 공유로 연결된다. `ssh-copy-id`를 한 번 해 둬서 키로 로그인된다.
- Jetson: Python 3.8, pymycobot 4.0.4b2, `MyCobot280` 클래스, 포트 `/dev/ttyTHS1`, 1000000 baud, 펌웨어 7.3.
- `AiKit_UI`(`~/.local/opt/AiKit_UI/main.py`)가 켜져 있으면 먼저 끈다. 시리얼 포트를 같이 쓰면 명령과 응답이 섞인다.
- Claude Code에서 LAN에 접근하려면 Bash 샌드박스를 꺼야 한다(`dangerouslyDisableSandbox`).
- 비밀번호는 사람이 직접 입력한다. 에이전트가 입력하지 않는다.

## 2. 로봇 서버 (Jetson)

`~/robot_server.py`가 포트 8770에서 HTTP로 돈다. 다시 켜려면 아래를 실행한다.

```sh
ssh er@192.168.2.2 'bash ~/start_server.sh'
```

| 엔드포인트 | 하는 일 |
| --- | --- |
| `GET /state` | 관절, 좌표, 그리퍼 값 |
| `POST /move_joints` | 절대 관절 목표 |
| `POST /move_xyz` | 절대 xyz 목표. Z 처짐 보정 +10 mm, 기본 자세는 그리퍼가 아래를 향함(RPY −180, 0, −90) |
| `POST /gripper` | 0–100 |
| `POST /home`, `POST /stop` | 원점, 정지 |

- 작업 영역 밖이면 422로 거절한다. 허용 범위: xy 반경 100–270 mm, 플랜지 z 170–420 mm, 속도 최대 50.
- 바닥(z 하한)은 환경 변수 `XH_Z_MIN`으로 바꾼다(기본 170). 잡기 실험 때만 잠깐 낮추고 끝나면 170으로 되돌린다. `start_server.sh` 앞에 `XH_Z_MIN=...`을 붙였다면 실험 후 원래대로 돌려 놓는다. 지금은 원래대로(170)다.
- 모든 명령은 `~/xh_robot_log.jsonl`에 기록된다.

## 3. 측정해서 알게 된 것

| 항목 | 결과 |
| --- | --- |
| 기본 상태 | 에러 없음, 서보 상태 모두 0, 온도 27–43 °C, 12.2 V(J1–J3) / 7.3–7.9 V(J4–J6) |
| 관절 ±15° | 6축 모두 양방향 동작, 목표와 1.7° 이내, 1.2–2.0초 |
| 속도 10/30/60/90 | J1 +20°가 어느 속도든 1.4–2.0초에 안정. 속도 값이 시간에 거의 영향 없음 |
| 반복성 4회 | 퍼짐 0.17° 이하. 하지만 관절마다 약 1°의 일정한 오프셋 |
| 좌표 이동 | 보정 없으면 Z가 9–13 mm 낮게 도착. 모드 0(각도 보간)은 X +30 mm를 거의 못 감. 모드 1(직선)은 8 mm 이내 |
| `move_xyz` (서버, 보정 포함) | 보통 1–5 mm 이내. y=40–45 근처에서 y가 −5~−6 mm 어긋남 |
| 그리퍼 | 100/70/40/10/0 → 97/71/41/11/1. 빈 채로 닫으면 1, 열면 97–98 |
| LED | 빨강, 초록, 파랑, 흰색 명령 모두 됨 |
| 정지 | `stop()`이 J1을 43.5°로 가던 중 33.4°에서 멈췄고, 그 뒤 1.4° 더 밀림 |

교훈:

- "현재 자세 + 변화량"으로 보내면 약 1°씩 오차가 쌓인다(J4가 한 세션에 −5.9° → −11.3°). 항상 절대 목표를 보낸다.
- 로봇이 보고하는 z는 손가락 끝이 아니라 **플랜지**(J6 끝)다. 정면 카메라로 추정하면, 열린 손가락 끝이 책상에 닿는 플랜지 높이는 **약 60 mm(±10)**다. 플랜지 130일 때 손가락 끝이 책상 위 약 70 mm였다. 아직 정확히 잰 값은 아니다.
- 그리퍼(어댑티브)는 20–45 mm 폭, 150 g까지 잡는다.

## 4. 사고와 실패

1. **캔 넘어뜨림.** 보정 중 플랜지 z=120에서 이동하다가, 내려와 있던 손가락이 서 있는 캔 중간을 쳐서 넘어뜨렸다. 그 뒤 z 하한을 170으로 올렸고, 보정 이동은 z 180 이상에서만 한다.
2. **캔은 못 잡는다.** 표준 캔은 지름 66 mm, 무게 약 370 g이라 그리퍼 한계(45 mm, 150 g)를 넘는다. 작은 물체로 바꿨다(검은 유선 이어폰 → 흰색 달걀 모양 물체, 이어폰 케이스로 보임, 폭이 45 mm 한계에 걸칠 수 있음).
3. **위에서 내려다보는 카메라가 없다.** 그래서 잡기를 아직 못 했다. 자세한 내용은 5절.

## 5. 카메라

- **손목 카메라라고 생각한 USB 카메라**("USB 2.0 Camera", 0bda:5a63):
  - Jetson에서는 부팅 4.5분 뒤 끊기고 다시 안 잡힌다(`/dev/video*` 없음). CSI 포트는 비어 있다.
  - Mac에 꽂으면 잘 잡힌다. 그런데 실제로는 손목에 달려 있지 않았다. 팔을 20 mm 움직여도 화면이 안 바뀐다. 책상 가장자리에 누워 책상과 바닥, 물체 일부만 보여서 보정에는 못 쓴다.
- **아이폰(Continuity Camera):** 지금은 바닥에 세워져 로봇을 정면에서 본다. 높이·정렬 확인에는 좋다(약 2 px/mm). 하지만 위치 계산(pixel → 로봇 xy)은 못 한다. "Desk View" 카메라는 아이폰 앞 바닥만 보여 준다.
- 캡처 방법:
  - macOS는 카메라 권한이 있는 프로세스에만 프레임을 준다. Claude Code의 Bash에는 권한이 없다. 앱의 터미널 탭에서 ffmpeg를 돌려 파일 하나를 계속 덮어쓰게 한다.
  - 장치 목록은 `ffmpeg -f avfoundation -list_devices true -i ""`로 본다. 확인했을 때 번호는 0 USB, 1 MacBook, 2 iPhone, 3 iPhone Desk View였다.
  - 아이폰은 해상도를 `1920x1080`으로 고정한다. 안 그러면 스트림 중간에 크기가 바뀌어 ffmpeg가 멈춘다.

```sh
# 아이폰 → live/latest.jpg (위치 계산용 메인 프레임)
ffmpeg -f avfoundation -framerate 30 -video_size 1920x1080 -pixel_format nv12 -i "iPhone (4) Camera:none" -vf fps=4 -update 1 -y live/latest.jpg
# USB 카메라 → live/side.jpg
ffmpeg -f avfoundation -framerate 30 -video_size 1280x720 -i "USB 2.0 Camera:none" -vf fps=4 -update 1 -y live/side.jpg
# 보기
python3 -m http.server 8790 --directory live   # http://127.0.0.1:8790/
```

## 6. LLM 조작 하니스 (X-Harness 방식)

Google의 X-Harness 논문 방식을 팔 하나, RGB 카메라 하나에 맞게 옮겼다.

- VLM은 3D 자세를 직접 내지 않는다. 화면의 픽셀을 찍으면 보정(homography)으로 로봇 xy로 바꾼다.
- 실행은 Python 프로그램이 LLM 호출 없이 닫힌 루프로 한다. 프로그램은 `set_task / get_action / update_step`을 구현한다.
- 실패 처리:
  - 프로그램이 판단해 실패하면 `ProgramError`를 낸다. 그러면 `status: rescue`와 스냅샷이 남고, 그때만 VLM을 부른다.
  - 인프라 문제는 `InfrastructureError`로 구분한다.
- 파일 (`WEMINE/robot/jetson_nano/harness/`):
  - `xh.py`: Mac 쪽 클라이언트, 프레임, 보정, 에피소드 로그, 실행기.
  - `programs/hover_over.py`: 목표 위에 떠 있다 물러난다. 접촉하지 않는다.
  - `programs/pick.py`: 열기 → 접근(travel_z, 속도 30) → 하강(grasp_z, 12) → 닫기 → 들기(15) → 그리퍼 값 확인.
    - 그리퍼 값이 2 이하면 빈 손으로 보고 한 번 다시 시도한다. 두 번째도 실패하면 `ProgramError`.
    - `TABLE_FLANGE_Z = 60`은 커밋하지 않은 수정이다.

```sh
alias xh='uv run --no-project -q --with numpy --with pillow python xh.py'
xh calib-collect --z 200        # 팔이 5개 점을 돌며 프레임 저장 (이동은 z 180 이상)
xh calib-fit calib_marks.json --z 200
xh run programs/pick.py --task "pick the white object" --marks '{"target":[u,v],"height_mm":30}'
```

- `calib_frames/`에 5점 프레임(정면 아이폰 시점)이 있다. 위에서 본 화면이 아니라서 쓸모없다. homography(`calib.json`)는 아직 없다.

## 7. 지금 상태 (2026-12-19 오후)

- 팔: 약 (190, 3, 199) mm에서 그리퍼를 연 채(97) 대기 중. 서버 z 하한은 170.
- 앱 터미널 탭에서 아이폰 캡처, USB 캡처, 뷰어 서버(8790)가 돌고 있을 수 있다.
- 흰 물체는 로봇 받침대 왼쪽 앞에 놓여 있다.

## 8. 다음에 할 일

잡기를 하려면 둘 중 하나를 고른다.

**A. 카메라 없이 바로 잡기 (빠름)**
1. 물체를 그리퍼 바로 아래 책상에 둔다. 가장 좁은 쪽이 손가락 사이로 오게 한다.
2. 정면 아이폰 화면으로 좌우 정렬을 확인한다.
3. `XH_Z_MIN`을 약 65로 낮추고 서버를 다시 켠다.
4. 200에서 천천히 단계적으로 내려가며 손가락 끝과 책상 사이를 화면으로 확인한다.
5. 닫고, 그리퍼 값이 2보다 큰지 확인하고, 든다.
6. `XH_Z_MIN`을 170으로 되돌린다.

**B. 아이폰을 위에 달기 (하니스 전체 흐름)**
1. 책상 위 40–60 cm에서 화면이 책상과 평행하게 아래를 보게 단다(옆 알루미늄 프레임에 거치대나 테이프). 로봇 받침대와 앞쪽 책상이 다 보여야 한다.
2. z 200 이상에서 5점 보정을 한다(`calib-collect` → 각 프레임에서 그리퍼 끝 표시 → `calib-fit`).
3. 물체 위치를 표시하고 `pick.py`를 실행한다. 이때만 `XH_Z_MIN`을 약 65로 낮췄다가 되돌린다.

그 밖에:
- 손가락 끝이 책상에 닿는 플랜지 높이를 정확히 잰다(지금은 60 ± 10 추정치).
- 에피소드를 계속 기록한다. 나중에 SmolVLA를 이 팔에 맞춰 학습할 데이터로 쓴다.
- Jetson에서 USB 카메라가 안 잡히는 원인을 찾는다(내부 허브 포트 4개 모두 비어 있음).
- `pick.py`의 `TABLE_FLANGE_Z` 수정을 커밋한다.

## 9. 참고: 이 팔용 공개 모델·데이터 (Hugging Face에서 찾은 후보, 검증 안 함)

- `wajeeha2004/smolvla-mycobot-finetuned`
- `purplehihi/minivla-myCobot280pi-task2-v6` (280 Pi 버전)
- `jklrc/mycobot-openvla-adapters`
- `isYes/act-labelnet-mycobot280`
- `namenu/mycobot280-pick-place-env`

카메라 위치, 그리퍼, 작업이 우리와 다르니 그대로 쓰기보다 직접 모은 데이터로 미세 조정하는 쪽을 본다.

## 10. 안전 규칙 (꼭 지킬 것)

- 절대 목표만 보낸다. 처음 가는 자세는 속도 15–30으로 보낸다.
- 물체 근처를 지날 때 플랜지 높이는 `물체 높이 + 손가락 길이 + 여유`보다 높게 잡는다. 플랜지 z ≠ 손가락 끝 z.
- z 하한은 잡을 때만 낮추고 바로 되돌린다.
- 사람이 팔 근처에 손을 넣는 동안은 움직이지 않는다.
