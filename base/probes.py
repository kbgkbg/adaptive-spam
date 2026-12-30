"""Small hand-written diagnostics, not an independent benchmark."""
import argparse
from collections import Counter

from .predict import classify, load_model

EXAMPLES = {
    'auth': [
        '로그인 인증번호 123456 입니다', 'Example verification code: 123456',
        'Your verification code is 123456.', '결제 승인번호 111222 타인에게 알려주지 마세요',
        '[은행] 해외결제 인증번호 000000', '인증번호는 123456입니다.',
    ],
    'other_normal': ['회의가 3시로 변경됐어요', '[Web발신] 택배가 배송되었습니다.'],
    'promotion': ['오늘 당첨금 무료 지급 고수익 원금보장 https://example.test',
                  '가.입.머.니 지.급 https://example.test'],
}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=('v1', 'v2', 'v2.1'), default='v1')
    model, cut = load_model(parser.parse_args().version)
    for category, texts in EXAMPLES.items():
        for prefix in ('', '[국제발신] '):
            counts = Counter(classify(model, cut, prefix+t)['action'] for t in texts)
            print(category, prefix or 'untagged', dict(counts))
