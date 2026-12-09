# CS577 gripper 데이터 수집

## 첫 설치

### 1. PC 준비 및 빌드

- **수집 PC** — Ubuntu 22.04 (x86_64), ROS 2 Humble, Git, 데스크톱 세션. [ROS 2 Humble 설치](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
- **소스** — `bigbear1655/yubi_sw`의 `main` 사용.

```bash
git clone --branch main https://github.com/bigbear1655/yubi_sw.git ~/yubi-sw
cd ~/yubi-sw/cs577_gripper
```

- **도구 및 빌드** — 새 PC에서 `rosdep update` 전에 `sudo rosdep init` 한 번 실행.

```bash
sudo apt update
sudo apt install ros-dev-tools adb android-sdk-platform-tools-common
# sudo rosdep init  # 초기화되지 않은 PC에서 한 번 실행
source /opt/ros/humble/setup.bash
rosdep update
rosdep install --from-paths . hardware/handheld_gripper_description \
  hardware/robot_gripper_description --ignore-src -y
colcon build --paths . hardware/handheld_gripper_description \
  hardware/robot_gripper_description --symlink-install
source install/setup.bash
```

### 2. PICO 헤드셋 USB 연결

1. **개발자 메뉴 표시** — PICO 4 Ultra 착용 → **설정 → 일반 → 정보 → 소프트웨어 버전** 여러 번 선택. [PICO 개발자 설정](https://developer.picoxr.com/document/unity/pdc-basic-info/)
2. **USB 디버깅 켜기** — **설정 → 개발자 → USB 디버깅** 활성화.
3. **PC 연결 및 승인** — USB 데이터 케이블로 헤드셋과 수집 PC 연결 → 헤드셋의 **USB 디버깅 허용** 팝업에서 **허용**.
4. **ADB 확인** — PC에서 `adb devices -l` 실행 → 헤드셋 일련번호 옆 `device` 확인. [ADB 연결 확인](https://developer.android.com/studio/run/device.html)
   - `unauthorized` — 헤드셋의 USB 디버깅 팝업 승인.
   - 목록이 비어 있음 — 데이터 케이블 및 USB 포트 확인, 재연결.
   - `no permissions` — `sudo usermod -aG plugdev "$USER"` 실행 → 로그아웃 후 다시 로그인.

### 3. PICO Wi-Fi 및 송신 주소 설정

- **헤드셋 네트워크** — PICO **설정 → Wi-Fi**에서 수집 PC와 같은 LAN의 SSID 선택 → 비밀번호 입력 → 연결 확인. PC는 같은 공유기의 Wi-Fi 또는 유선 LAN 사용.
- **수집 PC IP** — PC에서 `ip -brief -4 addr` 실행 → 해당 Wi-Fi 또는 유선 인터페이스의 IPv4 주소 확인. 예를 들어 `192.168.0.45/24`이면 입력할 주소는 `192.168.0.45`.
- **Unity 준비** — Hub 설치 → 로그인 및 라이선스 활성화 → Editor `2022.3.62f3` 설치 시 **Android Build Support**, **Android SDK & NDK Tools**, **OpenJDK** 선택. [Unity Hub 설치](https://docs.unity.com/en-us/hub/install-hub-linux) · [Editor 다운로드](https://unity.com/releases/editor/whats-new/2022.3.62f3)
- **프로젝트 열기** — Unity Hub **Projects → Add → Add project from disk** → `~/yubi-sw/cs577_gripper/pico` 선택. 첫 실행 시 패키지 가져오기 완료까지 대기.
- **UDP 송신 대상** — Unity **Project → Assets → Tracker** 씬 열기 → **Hierarchy → PICO Tracker → Inspector → Pico Pose Sender**에서 설정. [씬 파일](pico/Assets/Tracker.unity)
  - **Pc Address** — 수집 PC의 LAN IPv4 주소. PC 또는 IP가 바뀌면 갱신.
  - **Port** — 기본 `5577`. 변경 시 [수집기 실행](#1-수집기-실행)의 `port:=`와 동일한 값 사용.
- **설정 저장** — 씬 저장 후 Unity Editor 종료. IP나 포트를 변경할 때마다 APK 재빌드 및 설치.

### 4. PICO 앱 설치 및 실행

- **USB 연결 유지** — `adb devices -l`에서 설치할 헤드셋 한 대의 상태가 `device`인지 확인.
- **빌드 → 설치 → 실행** — 아래 스크립트 실행. APK는 `pico/Builds/CS577Tracker.apk`, 로그는 `pico/Builds/build.log`.

```bash
cd ~/yubi-sw/cs577_gripper
./pico/build_and_install.sh
```

- **Unity 경로가 다른 경우** — `UNITY_EDITOR=/실제/Editor/Unity ./pico/build_and_install.sh`.
- **헤드셋 확인** — 자동 실행된 **CS577 Gripper Tracker**에서 오른쪽 컨트롤러 켜기 → `IP:포트`, `UDP sent` 카운터 확인. 다시 열 때는 **앱 라이브러리 → CS577 Gripper Tracker** 선택. 설치 후 자세 데이터는 Wi-Fi로 전송하므로 USB 분리 가능. [PICO 앱 실행 안내](https://developer.picoxr.com/document/pico-cli/quickstart-unity/)
- **PC 수신 확인** — [수집기 실행](#1-수집기-실행) 후 [수신 확인](#수신-확인)에서 `/cs577/pico/tracked`의 `data: true` 확인.

## 1. 수집기 실행

- **PICO** — **CS577 Gripper Tracker** 실행, 오른쪽 컨트롤러 켜기, 앱의 UDP 포트와 아래 `port:=` 일치.
- **Teensy** — PC에 USB 연결. `ls -l /dev/serial/by-id/`로 실제 장치 경로 확인 후 `teensy_port:=`에 입력.
- **GoPro** — PC에 USB 연결, 카메라에서 **GoPro Connect** 모드 선택. 카메라의 USB 네트워크 주소를 `gopro_address:=`에 입력. 수신 형식은 1080p Wide 약 30 fps.

```bash
cd ~/yubi-sw/cs577_gripper
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch cs577_gripper collect.launch.py bind_address:=0.0.0.0 port:=5577 \
  teensy_port:=/dev/ttyACM0 gopro_address:=172.27.161.51 \
  "required_inputs:=['pico','motor','camera']"
```

- **PICO만 연결 확인** — 위 환경을 불러온 터미널에서 `ros2 launch cs577_gripper collect.launch.py bind_address:=0.0.0.0 port:=5577` 실행. 앱에서 기본과 다른 포트를 사용하면 이 명령에도 같은 값 지정.

### D405로 수집

D405를 USB 3 포트에 연결하고 ROS에서 쓰는 Python에 `pyrealsense2`를 설치하세요. `collect_d405.launch.py`는 RGB 640×480·30 FPS로 시작하고, 기존 녹화 창에서 D405 미리보기를 표시합니다.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch cs577_gripper collect_d405.launch.py bind_address:=0.0.0.0 port:=5577 \
  teensy_port:=/dev/ttyACM0 experiment_name:=JY_D405 \
  "required_inputs:=['pico','motor','camera']"
```

- **해상도와 FPS**는 `d405_width:=`, `d405_height:=`, `d405_fps:=`로 지정합니다. 여러 대 연결한 경우 `d405_serial:=`로 선택하세요.
- **시간 기록**은 JPEG마다 카메라 시각(`pts_ns`), 호스트 수신 시각(`receive_ros_ns`), D405 프레임 번호를 저장합니다. D405 데이터의 동기화에는 이 수집 경로에서 확인한 지연값을 사용하세요.

### AprilTag로 녹화 시작 위치 맞추기

GoPro 수집 명령 끝에 `start_tag_id:=2`를 추가하세요. 기본 태그 패밀리는 `tag36h11`이며, 인쇄한 태그에 맞춰 `start_tag_family:=tag25h9`처럼 바꿀 수 있습니다.

실험 폴더를 적용한 뒤 그리퍼를 원하는 시작 자세에 두고, GoPro 미리보기 옆의 **기준 위치 등록**을 누르세요. 점선으로 표시된 기준 윤곽에 태그를 맞춰 **시작 가능**이 뜨면 녹화를 시작할 수 있습니다. 기준은 수집기를 실행한 동안 실험 폴더별로 유지됩니다.

기본 허용 오차는 기준 태그의 평균 변 길이 대비 네 모서리의 RMS 이동량 25%입니다. `start_tag_tolerance:=0.35`로 늘릴 수 있습니다. 태그는 녹화 시작 시에 확인하므로, 녹화 중에는 시야에서 벗어나도 됩니다.

## 2. 녹화 창에서 에피소드 수집

왼쪽 **센서 상태**에서 PICO Tracker, GoPro 영상, Teensy 엔코더의 최근 수신 Hz와 유효 상태를 확인한다. PICO 추적 해제와 센서 수신 끊김은 별도로 표시된다. GoPro는 JPEG와 타이밍 메시지가 짝을 이뤄야 유효로 표시되며, 오른쪽 **GoPro 미리보기**에서 수집 중인 영상을 볼 수 있다.

1. **실험 선택** — **실험 폴더**에 `pick_place_01`처럼 이름을 입력한 뒤 **적용** 또는 **Enter**. 현재 경로가 창 아래에 표시되고, 첫 녹화에서 `data/pick_place_01/` 폴더를 만든다. 녹화 중에는 정지한 뒤 저장 또는 폐기를 마쳐야 이름을 바꿀 수 있다.
2. **목표** — 현재 실험의 총 목표 개수를 입력한다. 입력 후 **Tab**으로 입력칸을 벗어나면 녹화 단축키를 사용할 수 있다.
3. **녹화** — **녹화 시작** 또는 **Space** → 그리퍼 조작 → **정지** 또는 **Space**.
4. **검토** — **저장** 또는 **S**로 저장. **폐기** 또는 **D**로 폐기 확인. 센서 샘플 누락이나 기록 오류가 있는 에피소드는 폐기.
5. **결과** — **저장 폴더 열기**로 확인. 목표 달성 후 계속 수집하려면 목표 개수 상향.

- **저장 개수** — 현재 실험 폴더의 정상 에피소드 기준. 실행 시 `experiment_name:=pick_place_01`로 실험 이름을 미리 지정할 수 있다. `output_dir:=/경로`는 실험 폴더를 만들 상위 경로를 지정한다.
- **창 다시 열기** — 수집기 실행 중 `ros2 run cs577_gripper recording_ui`. 창 없이 수집기 실행 시 `recording_ui:=false` 추가.

## 3. 같은 bag에 기록됐는지 확인

- **저장 경로** — **저장 폴더 열기**에서 확인. 기본값 `~/yubi-sw/cs577_gripper/data/<실험 폴더>/<에피소드>/bag/`.

```bash
read -r -p '에피소드 폴더: ' EPISODE
ros2 bag info "$EPISODE/bag"
cat "$EPISODE/capture_status.json"
```

- **합동 수집 성공 기준** — `complete: true`, 아래 네 토픽의 `Count`가 모두 1 이상, 두 카메라 토픽의 `Count` 일치.

- `/cs577/gripper/body_pose` — PICO 기준 그리퍼 본체 자세
- `/cs577/motor/sample` — 엔코더 원시값. `enc3` 왼쪽, `enc4` 오른쪽
- `/cs577/camera/image_raw/compressed` — GoPro 프레임
- `/cs577/camera/frame_timing` — 프레임 시각

## JY 영상과 엔코더 함께 검토

`big_screw_JY`, `big_screw_JY_1`, `small_screw_JY`의 영상과 엔코더 4개를 같은 재생 위치에서 확인할 수 있습니다. 생성된 검토 파일이 있으면 ROS 환경 없이 실행합니다.

```bash
cd ~/yubi-sw/cs577_gripper
python3 tools/review_jy.py --serve-only
```

브라우저에서 `http://127.0.0.1:8776`을 엽니다. 에피소드 선택, 0.25배 재생, 한 프레임 이동, 그래프 클릭 이동, 주변 1초/4초 확대를 지원합니다. **급변 있는 항목만**은 연속 엔코더 샘플 사이 변화가 500 count를 초과하는 에피소드를 표시합니다. 이 수치는 검토 기준이며 불량 판정이 아닙니다.

**동기화:** 장치 시계를 PC 수신 시각에 맞춰 표시합니다. 실제 촬영 지연은 보정되지 않았으므로, **GoPro가 엔코더보다 늦는 시간**을 직접 조정하세요. 양수 800 ms이면 현재 영상과 0.8초 더 이른 엔코더 시점을 비교합니다. 값은 브라우저에 에피소드별로 저장되며 원본이나 학습 설정에는 반영되지 않습니다. 보정 후 영상에 대응하는 센서 기록이 없는 구간은 **기록 범위 밖**으로 표시합니다.

**세 소스 보정 미리보기:** 상단의 **Big · 세 소스 보정** / **Small · 세 소스 보정** 버튼은 각 작업의 첫 에피소드를 엽니다. 영상–엔코더 지연은 각각 765/735 ms, 영상–VR 지연은 805/760 ms를 적용합니다. 아래 **본체 회전 · AprilTag와 VR 비교** 그래프에서 고정된 보드 태그와 VR의 회전 속도를 비교하세요. **보정 전 / 후**는 엔코더와 VR에 함께 적용되며 원본이나 저장된 수동 설정을 바꾸지 않습니다. 다른 에피소드에는 이 값을 자동 적용하지 않습니다.

카메라–VR 지연은 원본 영상의 고정 AprilTag를 어안 보정한 뒤 상대 회전과 VR 상대 회전을 비교해 구합니다. 앞/뒤 구간과 태그별 재추정으로 검증하며, 영상 한 프레임은 약 33 ms이므로 표시된 값이 밀리초 정밀도를 보장하지는 않습니다. 검토 데이터 생성 후 ROS 환경에서 `python3 tools/calibrate_review_sync.py`로 재계산할 수 있습니다(`mcap`, OpenCV의 `aruco`, NumPy, SciPy, PyYAML 필요). 결과와 검증 수치는 `reviews/jy/sync_check/three_source_summary.json`에 저장됩니다.

원본 bag은 읽기만 하며, 검토용 960×540 H.264 영상과 500 Hz 엔코더 데이터는 Git에서 제외된 `reviews/jy/`에 저장합니다. 데이터를 추가한 뒤 다시 변환하려면 ROS Python 환경, `ffmpeg`, Python `mcap` 패키지가 필요합니다. 동일 원본으로 만든 파일은 재사용합니다.

```bash
source /opt/ros/humble/setup.bash
# ROS 메시지 패키지와 numpy/scipy를 사용할 수 있는 Python 환경에서:
python3 -m pip install mcap
python3 tools/review_jy.py --serve
```

`--groups big_screw_JY small_screw_JY`로 대상을 선택하거나 `--port 8777`로 포트를 바꿀 수 있습니다.

## 수신 확인

```bash
cd ~/yubi-sw/cs577_gripper
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 topic list --no-daemon --spin-time 2
timeout --foreground 5 ros2 topic echo /cs577/pico/tracked --once
timeout --foreground 5 ros2 topic echo /cs577/motor/sample --once
timeout --foreground 5 ros2 topic echo /cs577/camera/frame_timing --once
```

- **PICO 수신 정상** — `/cs577/pico/tracked`에 `data: true` 출력.
- **`Waiting for fresh valid input: pico`** — 헤드셋 절전 해제, 앱과 오른쪽 컨트롤러 확인, 동일 LAN 및 앱의 `IP:포트` 확인. PC 방화벽 사용 시 설정한 UDP 포트의 LAN 수신 허용 여부 확인.
- **`!rclpy.ok()`** — `ros2 daemon stop` 후 `ros2 daemon start`.

## 30 Hz LeRobot 데이터셋으로 변환

- **변환 환경** — ROS 2 Humble의 Python 3.10 사용. LeRobot은 변환용 가상환경에만 설치.

```bash
cd ~/yubi-sw/cs577_gripper
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages ~/.venvs/cs577-lerobot
source ~/.venvs/cs577-lerobot/bin/activate
python -m pip install 'lerobot==0.4.4' 'numpy>=2,<2.3' 'scipy>=1.13,<2' 'pandas>=2.2,<3'
```

- **입력** — `--episode`마다 수집 폴더 또는 `bag/` → GoPro–PICO 지연(ms) → GoPro–Teensy 지연(ms) → 작업 설명 순서. GoPro가 늦으면 양수.
- **출력** — 새 폴더 지정. 아래는 두 bag에서 측정한 지연 예시.

```bash
python -m cs577_gripper.export_lerobot data/lerobot_30hz \
  --episode data/20261128T085338Z-70696aea 792 770 "Rotate the handheld gripper and open and close the jaws" \
  --episode data/20261128T085439Z-20451bc5 792 764 "Rotate the handheld gripper and open and close the jaws"
```

- **동기화** — 장치 시계 보정 후 공통 구간에 30 Hz 직전값 유지 적용. 시계 재연결, 센서 공백 또는 추적 손실 시 에피소드 분리. [YUBI 변환 설정](https://github.com/airoa-org/rebake/blob/main/config/pipeline/yubi.yaml)
- **형식** — LeRobot v3.0 Parquet 및 H.264 영상. [YUBI 공개 스키마](https://huggingface.co/datasets/airoa-org/yubi-corl2026-umi-arena)

| 필드 | 값 |
| --- | --- |
| `observation.image.right` | GoPro RGB 영상 |
| `observation.pose.right_controller.*`, `observation.pose.right_hand_root.*` | 절대 자세와 직전 자세 기준의 변화량 `[x, y, z, qx, qy, qz, qw]` |
| `observation.joint_states` | 기록된 영점을 기준으로 환산한 `enc1`–`enc4` 피니언 각도 (rad) |
| `action.pose.*.relative`, `action.joint_states` | 직전 행에서 현재 행까지의 자세 변화량과 다음 행의 엔코더 각도. 마지막 엔코더 액션은 마지막 관측값을 사용 |
| `*.is_fresh` | 해당 센서에서 직전 행 이후 새 샘플이 선택되었는지 표시 |

- **카메라 갱신** — `observation.camera.right.is_fresh`에 저장. LeRobot 통계에서는 스칼라 Boolean으로 처리.
- **자세 기준** — 기본 `pico_origin`. 세션 간 절대 자세 비교 시 세션마다 테이블 좌표계 캘리브레이션. 캘리브레이션을 함께 기록한 bag은 `--pose-frame table` 지정 가능.
- **첫 유효 행** — 시간 0초, 상대 자세는 항등 변환, 절대 자세는 선택한 좌표계 기준.
- **변환 기록** — `meta/cs577_conversion.json`에 원본 수집 폴더, 상대 지연, 자세 기준, 출력 에피소드 길이 저장.

## Policy 학습용 데이터셋 (Diffusion Policy / ACT)

`export_lerobot`과 별개로, YAML config 하나로 LeRobot 표준 key만 가진 데이터셋을 생성. bag 읽기·동기화는 `export_lerobot`의 함수를 그대로 사용.

```bash
python -m cs577_gripper.policy_dataset config/policy_dataset.yaml data/policy_30hz
```

| 필드 | 값 |
| --- | --- |
| `observation.images.<camera.name>` | GoPro RGB 영상 (`camera.resize`로 축소 가능) |
| `observation.state` | 절대 TCP 자세 `[x, y, z, rot]` + gripper 관절. `rotation: rot6d`(9-D) 또는 `quat`(7-D) |
| `action` | `observation.state`와 같은 구성, `action_offset` 프레임 뒤 값 |

- **TCP** — 기본값 `tcp: tcp`는 기록된 `handheld_root` 자세에 `handheld_gripper.urdf`의 `tcp` 링크(손가락 끝 중간점) 오프셋을 곱한 자세를 state/action으로 써요. `robot_gripper.urdf`의 `tcp` 링크와 같은 정의라 로봇 배포 때 그대로 써요.
- **config 항목** — `tcp`, `rotation`, `joints`, `action_offset`, `camera`, `pose_frame`, `min_episode_frames`, `episodes`. 설명은 [config/policy_dataset.yaml](config/policy_dataset.yaml) 참고.
- **window 길이는 데이터셋에 넣지 않음** — DP의 `n_obs_steps`/`horizon`, ACT의 `chunk_size`는 학습 시 policy config로 지정. 데이터셋 하나로 두 policy 모두 학습 가능.
- **상대 자세 변환** — `train_relative`가 매 샘플마다 window 안의 모든 TCP 자세를 *현재 관측 시점의 TCP* 기준으로 변환(`anchor⁻¹ · pose`)하고, 정규화 통계도 변환된 값으로 다시 계산. gripper 관절은 절대값 유지. 인자는 `lerobot-train`과 동일.

```bash
# Diffusion Policy
python -m cs577_gripper.train_relative --dataset.repo_id=local/cs577-policy --dataset.root=data/policy_30hz \
  --policy.type=diffusion --policy.n_obs_steps=2 --policy.horizon=16 --policy.n_action_steps=8 \
  --policy.push_to_hub=false --output_dir=outputs/dp
# ACT
python -m cs577_gripper.train_relative --dataset.repo_id=local/cs577-policy --dataset.root=data/policy_30hz \
  --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --policy.push_to_hub=false --output_dir=outputs/act
```

- **배포** — policy 입력은 `relative.relative_to_anchor(과거 TCP 자세, 현재 TCP 자세, layout)`, 출력은 `relative.absolute_from_anchor(action, 로봇 FK의 현재 TCP 자세, layout)`으로 로봇 base 좌표의 목표값으로 변환. `layout`은 `relative.load_layout(데이터셋 경로)`.
- **ACT 참고** — ACT는 관측 window가 현재 프레임 하나뿐이라 state의 자세 부분은 항상 항등. 실질적인 state 입력은 gripper 관절.

## 좌표계 (URDF)

`hardware/*_gripper_description/urdf/`의 고정 링크가 기준이에요. 핸드헬드와 로봇이 같은 이름, 같은 정의를 써요.

| 링크 | 정의 |
|---|---|
| `tcp` | zero 자세에서 L/R 손가락 끝 앞면 중심의 중간점. 축은 root와 같음(x 앞, y 왼쪽, z 위). state/action 기준 |
| `gopro_link`, `gopro_optical_frame` | GoPro를 마운트 힌지 기준 15°(실측) 아래로 기울임. 광학 축은 ROS 규칙(z 광축, x 오른쪽, y 아래). 내부 파라미터는 `config/gopro_intrinsics.yaml` |
| `vr_controller` | 컨트롤러 STL 좌표계(핸드헬드만) |
| `pico_grip` | PICO가 실제로 보내는 자세(OpenXR grip pose)의 좌표계(핸드헬드만). `vr_controller`와 86° 다름 |

- **PICO 자세 원점** — PICO SDK의 공식 PICO 4U 컨트롤러 모델에 컨트롤러 STL을 정합해서 구했어요(표면 평균 0.8 mm). 재계산: `cd hardware && python tools/pico_grip_alignment.py`. bridge의 `grip_from_vr_controller`는 기본으로 이 링크에서 읽어요(launch 인자로 덮어쓰기 가능).
- **2026-12-01 이전 bag** — `gripper/body_pose`가 identity 가정과 옛 컨트롤러 장착값으로 계산돼 있어서 TCP가 맞지 않아요. 학습 데이터로 쓰지 마세요.
- **시각화** — `python hardware/tools/serve.py` 후 `http://localhost:8765/sim/compare.html?mode=side&view=iso`. 공식 모델 와이어프레임을 보려면 먼저 `python tools/pico_grip_alignment.py --write-mesh`(생성 파일은 commit하지 않음).

## GoPro 내부 파라미터 캘리브레이션

수집과 같은 경로(`gopro_receiver`, 1080p Wide, 같은 JPEG 설정)의 영상을 받아 체커보드로 캘리브레이션. GoPro 해상도나 FOV 설정을 바꾸면 다시 수행.

- **체커보드** — [calibration/checkerboard_A4_10x7_20mm.pdf](calibration/checkerboard_A4_10x7_20mm.pdf). 10×7칸(내부 코너 9×6), 한 칸 20 mm, A4 가로.
  - **실제 크기(100%)로 인쇄**하고, 페이지 맞춤 옵션은 끔. 하단 100 mm 눈금자와 칸 크기를 자로 측정한 값을 `--square-mm`에 입력.
  - 폼보드나 아크릴처럼 **평평하고 단단한 판**에 붙임. 휘거나 광택이 있으면 정확도가 떨어짐.
  - 다른 규격: `python -m cs577_gripper.camera_calibration board out.pdf --cols 10 --rows 7 --square-mm 25 --paper A3`.

```bash
# 터미널 1: GoPro 스트림
ros2 run cs577_gripper gopro_receiver --ros-args -p address:=172.27.161.51
# 터미널 2: 실시간 캘리브레이션 (--square-mm은 인쇄물에서 실측한 값)
python -m cs577_gripper.camera_calibration live --square-mm 20.0 --output config/gopro_intrinsics.yaml
```

- **자동 캡처** — 보드가 검출되고 0.3초 이상 정지했으며 기존 캡처와 위치·크기·기울기가 다르면 자동 저장. 초록색 칸은 화면에서 코너가 수집된 영역.
- **찍는 방법** — 25장 내외. 화면 **가장자리와 모서리까지** 보드가 오도록 촬영(광각 왜곡은 가장자리에서 큼). 보드를 좌우·상하로 30–45° 기울인 장면을 섞고, 거리는 실제 작업 거리(20–40 cm) 위주. 흔들리면 검출이 실패하므로 조명을 밝게 유지.
- **키** — `space` 수동 캡처, `a` 자동 캡처 켜기/끄기, `d` 마지막 장면 삭제, `c` 캘리브레이션(15장 이상), `u` 왜곡 보정 미리보기, `m` 모델 전환, `s` 저장, `q` 종료.
- **결과** — `pinhole`(rational, 계수 8개)과 `fisheye`(equidistant) 두 모델을 모두 저장하고 RMS 차이가 5% 이내이면 `fisheye`를 `recommended_model`로 표시(계수가 작고 안정적이며 광각 GoPro에 맞음). 사용 시 `cv2.fisheye.*` 함수 사용. RMS는 0.5 px 이하가 목표. `u`를 눌러 직선이 곧게 펴지는지 확인.
- **장면 추가** — 같은 `--output`에 `--resume`을 붙이면 저장된 장면을 불러온 뒤 이어서 캡처(기존 파일은 덮어쓰지 않음). `--resume` 없이 장면 폴더가 이미 있으면 실행이 거부됨.
- **재계산** — 캡처 장면은 `<output>_frames/`에 저장됨. `python -m cs577_gripper.camera_calibration frames config/gopro_intrinsics_frames --square-mm 20.0`.

## 선택 작업

```bash
ros2 run cs577_gripper calibrate_dock session.yaml \
  --table-from-home X Y Z QX QY QZ QW \
  --controller-from-gripper X Y Z QX QY QZ QW
# 실측값은 m 및 quaternion xyzw. launch에 calibration_file:="$PWD/session.yaml" 추가.
# --controller-from-gripper의 "controller"는 PICO가 보내는 자세(URDF pico_grip)예요. 컨트롤러 STL 기준으로 잰 값을 넣으면 86° 틀려요.

ros2 run cs577_gripper import_gopro "$EPISODE" /media/SD/DCIM/100GOPRO/GX010001.MP4
# microSD 권장 시작 설정은 1080p / 60 fps / Wide. 동기점마다 --sync VIDEO_ELAPSED_S ROS_NS 추가 가능.
```

[하드웨어 문서](hardware/README_cs577_tp.md) · [엔코더 매핑](hardware/handheld_gripper_description/urdf/encoder_map.json)
