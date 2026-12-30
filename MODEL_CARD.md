# adaptive-spam · V1 & V2

한국어와 영어 문자에서 스팸·피싱 후보를 찾는 로컬 연구용 신경망이다. 개인 피드백을 섞기 전의 기준 모델로 사용한다. 자동 차단이나 실제 수신함 연동은 구현하지 않았다.

## 학습과 추론

Ubuntu x86-64, Python 3.12, CUDA 12.8용 PyTorch 2.8 환경에서 실행한다. GPU가 보이지 않으면 학습을 중단한다. 추론은 CPU에서 체크포인트를 읽는다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m base.fetch
python -m base.train
python -m unittest discover -s tests -v
python -m base.predict
```

학습하면 로컬에 `artifacts/base.pt`와 `artifacts/metrics.json`이 생긴다. 추론은 터미널에서 본문 한 건을 입력받고 결과만 출력한다. 점수는 보정되지 않은 로짓이다. 국제발신 표기는 별도 정보로 보존한다. 본문 점수가 기준을 넘으면 `spam` 후보가 된다. 국제발신이면 기호와 공백을 정리한 본문도 같은 모델에 넣는다. 추가 점수만 높을 때는 `review`, 나머지는 `allow`다. 발신 표기만 바꿔서는 스팸 판정으로 바뀌지 않는다.

## 데이터

| 원천 | 내려받은 행 | 처리 |
|---|---:|---|
| [Korean Message](https://huggingface.co/datasets/meal-bbang/Korean_message) | 19,009 | 1 정상, 2 피싱. 설명에 없는 3은 제외 |
| [KOR Phishing Detect](https://github.com/Ez-Sy01/KOR_phishing_Detect-Dataset) | 43,209 | 0 일반, 1 피싱. 메신저 대화 포함 |
| [UCI SMS Spam](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,574 | ham과 spam |
| [SMS OTP Spam](https://huggingface.co/datasets/alusci/sms-otp-spam-dataset) | 10,000 | 합성 문구 10종. 정상과 같은 문구의 부정 라벨 900건 제외 |

피싱과 일반 스팸을 양성으로 묶었다. 정상 대화와 정상 SMS의 분포는 다르다. 네 파일의 체크섬을 확인하고, 출처를 통합한 후 NFKC 정규화, 숫자·링크 치환, 공백·기호 제거 기준으로 중복 및 상충 라벨을 제거했다. 중복은 첫 출처로만 센다. 한국어 피싱 두 자료의 중복이 커서 두 번째 출처의 양성은 시험에 한 건만 남았다.

비슷한 문구는 문자 4그램 후보 검색과 Jaccard 유사도 0.75 기준으로 묶었다. 후보 탐색이 근사적이어서 같은 캠페인이 완전히 분리된다는 보장은 없다. 그룹 단위로 학습 43,352건, 검증 5,443건, 시험 5,403건으로 나눴다. 학습에만 정상 OTP 3종의 한국어·영어 변형 및 반복 84건을 추가했다. 검증과 시험에는 각각 정상 OTP 한 문구와 사칭 한 문구만 있다.

[원 작성자의 이용 조건 답변](https://huggingface.co/datasets/meal-bbang/Korean_message/discussions/3)에서 일부 원천의 라이선스가 불명확함을 알렸다. 원문과 가중치는 로컬에만 보관한다. 공개 배포나 상용 사용 전 원천별 허용 범위를 확인해야 한다.

## V1 구조와 선택 기준

- 본문 최대 512자를 문자 2~4그램으로 나누고 32,768개 버킷에 매핑한다. 48차원 학습 임베딩을 평균한 뒤 128차원 은닉층과 이진 분류기로 전달한다. 총 1,579,521개 파라미터를 학습한다.
- 학습 중 30% 확률로 기호와 공백을 줄인 입력을 사용한다. 가중 이진 교차 엔트로피로 학습하며 임베딩에는 Adagrad, 분류기와 은닉층에는 AdamW를 적용한다.
- 검증 정상 오탐률 0.5% 이하와 검증 정상 OTP 통과를 만족하도록 임계값을 정한다. 8개 에포크 중 검증 재현율, 평균 정밀도, 오탐 수 순으로 선택한다. 시드는 2718이며 GPU 연산 결과는 환경에 따라 달라질 수 있다.

## V1 GPU 실행 결과

RTX 5090에서 처음부터 학습했다. 첫 배치의 손실과 모든 파라미터의 기울기가 CUDA 장치에 있는지 검사했다. 학습 입력 인코딩과 검증을 포함한 학습 함수는 5.81초가 걸렸다. 데이터 다운로드, 분할, 최종 시험 시간은 제외했다. 7번째 에포크를 선택했고 로컬 파일을 다시 읽어 CPU에서 동일한 시험 집계를 확인했다.

| 공개 시험 5,403건 | 결과 |
|---|---:|
| 양성 탐지 | 716 / 729 |
| 정상 오탐 | 3 / 4,674 |
| 정밀도 | 99.58% |
| 재현율 | 98.22% |
| F1 | 98.90% |

[출처별 측정값](metrics.json)은 이 실행에서 복사한 결과다. CPU 사전 실험에서 동일 시험 분할의 OTP 오류를 확인한 뒤 학습용 번역을 추가했으므로 이 수치는 개발 중 비교용이다. 새 자료로 독립 평가가 필요하다. 공개 합성 OTP 시험에서 정상 한 건은 통과했고 부정 한 건도 놓쳤다. `python -m base.probes`의 수동 점검에서는 정상 인증 예시 6건이 국제발신 표기 유무와 무관하게 통과했지만 배송 완료 알림은 오탐했다. 실제 서비스 인증문자와 거래·배송 알림이 부족해 자동 차단 용도로 검증되지 않았다.

## V2 Character CNN

`python -m base.train --version v2`는 동일한 공개 분할과 증강을 사용하며 `artifacts/cnn.pt`와 `artifacts/metrics_v2.json`을 생성한다. 추론은 `python -m base.predict --version v2`로 실행한다.

- 학습에서 2회 이상 등장한 문자 2,140개와 패딩·미등록·시작·끝 토큰을 48차원으로 임베딩한다. 길이 3·5·7인 Conv1d에 각 64개 채널을 배정한다. 패딩을 제외한 최댓값과 평균을 연결한 384차원 입력을 128차원으로 투영한다.
- AdamW 학습률 0.002, 가중 이진 교차 엔트로피, 배치 256을 사용했다. GPU의 첫 배치에서 손실과 전체 기울기를 확인했다. 8개 에포크 중 5번째를 선택했고 저장된 가중치로 CPU에서 시험 탐지·오탐 건수를 재현했다.
- [V2 공개 시험](metrics_v2.json)에서 양성 720/729건을 탐지하고 정상 7/4,674건을 잘못 분류했다. 합성 OTP 정상과 사칭 각 1건은 둘 다 통과했다. 수동 점검에서 정상 인증 예시 6건은 통과했고 배송 예시는 국제발신 표기를 추가했을 때 검토로 분류했다.
- 훈련과 임계값 선택 이후 별도로 평가한 기존 미탐 스팸 87건 중 64건을 탐지하고 7건을 검토로 보냈으며 16건을 통과시켰다. 두 모델과 같은 데이터의 반복 비교이므로 새 캠페인에 대한 독립 검증이 필요하다.

## 개인화 경계

베이스는 지정된 공개 파일 네 개와 학습용 변형만 읽는다. 개인 미탐 사례 87건은 학습·검증·공개 시험 분할에 포함하지 않았다. V1 모델과 임계값을 고정한 뒤 별도 추론에서 36건을 탐지하고 10건을 추가 검토로 분류했으며 41건은 통과했다. 수신 시각이 없어 2주간 수집했다는 가정은 향후 개인화 시뮬레이션에만 적용한다. [평가 범위와 한계](README.md#첫-실험에서-발견한-차이)를 참고한다. 이후 정상 피드백을 함께 확보하고, 고정 인코더의 분류기 갱신과 저랭크 어댑터를 별도 실험으로 비교한다. 개인화 입력으로 쓴 문자를 성능 평가에 다시 쓰지 않는다.

## 외부 정상 알림 진단

- [jmjmjm3 / kor-smishing-message](https://huggingface.co/datasets/jmjmjm3/kor-smishing-message/tree/895a168a3b57fef86dae0fd3140e76873afd1946) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). 비상업적 실험에서 정상 라벨을 선별하고, 문구를 정규화해 중복을 줄이고 유형별 집계를 계산했다. 설명 필드와 유형 필드는 모델에 전달하지 않았다.
- [Kakao / credit-card-sms-parser](https://github.com/kakao/credit-card-sms-parser/tree/b510a7eebcfaafbeddb78644962b116014628f67) · [BSD 3-Clause](https://github.com/kakao/credit-card-sms-parser/blob/b510a7eebcfaafbeddb78644962b116014628f67/LICENSE). Ruby 테스트의 문자열만 읽어 별도 예시로 사용했다. 외부 코드를 실행하지 않는다.
- 원문은 재배포하지 않는다. [집계 결과](metrics_normal.json)의 `international_auth`는 `auth`의 부분집합이다. `review`는 스팸 판정에 포함하지 않는다. `reserved_unscored`에는 예측 없이 선별한 표본의 유형별 건수만 있다. 그룹 구성과 분할은 고정 파일 및 시드 2718로 재현한다.
- [외부 평가 결과](README.md#외부-한국어-알림-평가)에서 두 모델 모두 일상 서비스 알림을 스팸으로 판정하는 문제가 확인됐다. 두 모델 모두 자동 차단용으로 권장하지 않는다.
