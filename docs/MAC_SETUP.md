# 맥북 상시 운영 설정

한 번만 하면 됩니다. 터미널에서 순서대로 실행하세요.

## 1. 잠자기 방지 · 자동 재시작

```bash
sudo pmset -a sleep 0 disksleep 0      # 잠자기 끄기 (전원 연결 상태 유지)
sudo pmset -a autorestart 1            # 정전 후 전원이 돌아오면 자동 부팅
# 덮개를 닫아두고 쓸 경우에만:
sudo pmset -a disablesleep 1
pmset -g                               # 확인
```

시스템 설정 → 사용자 및 그룹 → **자동 로그인**을 켭니다.
launchd 사용자 작업과 Claude Code 로그인 정보는 로그인 세션 안에서만 동작합니다.
(FileVault가 켜져 있으면 자동 로그인을 쓸 수 없습니다. 그 경우 재부팅 후 한 번 직접 로그인해야 합니다.)

## 2. 레포 받기 · 설치

```bash
cd ~                                   # 원하는 위치
git clone https://github.com/danggyugit/market-intel-data.git
cd market-intel-data
bash scripts/install_mac.sh            # venv 생성 → launchd 등록 → 테스트 1회 실행
```

push가 되려면 이 맥북의 git이 GitHub에 로그인되어 있어야 합니다
(stock-dashboard가 이미 push되고 있다면 같은 설정이 그대로 쓰입니다).

## 3. 확인

```bash
launchctl print gui/$(id -u)/com.marketintel.daily | head -20   # 등록 확인
launchctl kickstart gui/$(id -u)/com.marketintel.daily          # 지금 바로 한 번 실행
tail -f logs/daily_$(date +%Y%m%d).log                          # 로그 보기
```

## 4. Claude Code 헤드리스 (정치·뉴스 분석 단계에서 사용)

```bash
claude --version                       # 설치 확인 (없으면 공식 문서대로 설치)
claude setup-token                     # 무인 실행용 장기 토큰 발급
```

발급된 토큰은 레포가 아니라 `~/.config/market-intel/env` 같은 로컬 파일에 저장하고,
`run_daily.sh`가 읽도록 합니다 (해당 단계에서 스크립트에 추가 예정). **토큰은 절대 커밋하지 마세요.**

## (선택) 밖에서 점검

Tailscale(무료)을 설치하고 시스템 설정 → 일반 → 공유 → **원격 로그인**을 켜면,
휴대폰이나 다른 PC에서 SSH로 로그를 확인할 수 있습니다.

## 제거

```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.marketintel.daily.plist
rm ~/Library/LaunchAgents/com.marketintel.daily.plist
```
