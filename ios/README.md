# adaptive-spam · 아이폰 연구용 미리보기

SwiftUI 앱과 IdentityLookup 문자 필터 확장으로 구성된다. **수신 문자는 자동 차단하지 않는다.** 앱에서 직접 입력한 문자만 개인화 비교에 쓸 수 있다. 기기 목표는 iOS 16 이상이다. Linux에서 Core ML 형식으로 변환하고 Swift 구문을 검사했다. Xcode 빌드, 실제 단말 추론과 확장 호출은 미검증이다.

## Mac에서 열기

1. Xcode와 XcodeGen을 준비한다. Homebrew를 사용한다면 `brew install xcodegen`으로 설치할 수 있다.
2. `project.yml` 옆에 `Generated/AdaptiveCNN.mlpackage`와 `Generated/Metadata.json`이 함께 있는지 확인한다. 로컬 실험용 ZIP에는 두 파일이 들어 있다. Git에서 받은 소스에는 가중치가 없다. 학습 PC의 저장소 루트에서 V2.1 학습 후 `python -m lab.export --checkpoint v21`을 실행하고 `ios` 폴더 전체를 옮긴다. 다른 체크포인트의 사전과 가중치를 섞지 않는다.
3. 터미널에서 이 안내서가 있는 폴더로 이동한 뒤 아래 명령으로 프로젝트를 생성하고 서명 없이 시뮬레이터용으로 빌드한다.

```bash
bash build.sh
open AdaptiveSpam.xcodeproj
```

4. 먼저 시뮬레이터에서 AdaptiveSpam 앱을 실행한다. 실기기를 쓸 때는 `project.yml`의 `ADAPTIVE_BUNDLE`을 본인 고유 식별자로 바꿔 프로젝트를 다시 생성한다. Xcode의 Signing & Capabilities에서 앱과 MessageFilter 두 타깃에 서명 팀을 선택한다. 프로젝트를 다시 생성하면 Xcode에서 직접 수정한 설정이 사라질 수 있다.

## 확인 순서

- **검사** 탭이 열릴 때 합성 문구 15건의 토큰과 모델 점수를 Python 기준값과 대조한다. 모든 토큰과 판정이 일치하고 최대 로짓 절대 오차가 0.1 미만이어야 한다. 검증이 실패하면 검사 버튼을 잠근다. 이 허용치는 초기 점검용이다.
- 가상 문구 `로그인 인증번호 000000 입니다`와 앞에 `[국제발신]`을 추가한 문구를 각각 넣는다. 두 기본 점수는 같아야 한다. 국제발신 표기가 있으면 압축 본문도 검사하며 이 점수만 높으면 검토를 권한다.
- **개인화** 탭에서 정상 또는 스팸으로 표시한 사례의 최근 14일 건수, 개별 삭제, 전체 삭제, 앱 재시작 후 유지 여부를 확인한다. 14일은 집계 기간이다. 자동 만료는 없다. 같은 버전의 전체 피드백으로 최대 세 이웃을 비교한다. 같은 벡터를 다시 기록하면 이전 정답을 갱신한다. 비교 점수는 수신 필터에 전달하지 않는다.
- 앱은 피드백의 특징 벡터, 정답, 시각, 모델 이름과 레코드 ID를 파일 보호 및 백업 제외 설정으로 저장한다. 원문과 발신번호를 저장하지 않는다. 벡터도 민감할 수 있으므로 테스트 후 삭제한다. 모델을 다시 학습해 같은 이름으로 교체할 때도 피드백을 먼저 삭제한다.
- **실험실** 탭에서 CPU 단독, CPU와 GPU, CPU와 Neural Engine 설정별 검증 결과를 확인한다. 이모지 단독 예시도 일치 검사에 포함하되 분류할 본문이 없는 입력은 속도 측정에서 제외한다. 전처리와 추론을 포함해 한 건과 순차 16건을 각각 40회 측정한다. 로딩과 측정 직후 앱 전체 메모리는 별도로 표시한다. 최대 메모리와 에너지는 Instruments로 측정한다.

[MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits)는 사용할 수 있는 장치를 지정한다. 실제 연산 배치는 [Xcode Performance Report](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)와 Instruments에서 확인한다. 실기기 측정 시 기종, iOS 버전, 모델, 빌드 구성, 발열 상태, 허용 장치, 실제 장치, 로딩 시간, 중앙값과 P95를 함께 기록한다. 시뮬레이터의 수치를 아이폰 성능으로 인용하지 않는다.

## 수신 확장

[IdentityLookup](https://developer.apple.com/documentation/identitylookup/sms-and-mms-message-filtering)의 대상인 연락처 밖 발신자의 SMS/MMS로 확장을 별도 점검한다. 기기 설정에서 이 확장을 활성화해야 한다. 확장은 CPU로 실행하며 네트워크 요청이나 피드백 기록을 하지 않는다. Debug 빌드에서 모델 호출에 성공하고 본문 전체가 `ADAPTIVE_SPAM_TEST_JUNK`인 경우에만 정크로 보낸다. Release 및 오류 경로는 모두 허용한다. 앱 전경의 성능으로 확장 지연 시간을 추정하지 않는다.

모델은 비상업적 로컬 연구에 한정한다. 학습 원천 중 이용 조건이 불명확한 자료가 있으므로 가중치가 포함된 묶음은 재배포하지 않는다. [데이터 출처와 모델 카드](https://github.com/kbgkbg/adaptive-spam/blob/main/MODEL_CARD.md)
