"""Training-only bilingual paraphrases of the three public training OTPs."""
from .data import Sample
from .model import normalize

TRANSLATIONS = {
    'enter # to complete your login.': (
        '로그인하려면 #을 입력하세요.', '로그인 인증번호 #', '접속을 완료하려면 인증 코드 # 입력',
        '로그인 코드 # 입니다.', 'Login code #', 'To sign in, enter #'),
    'your verification code is #.': (
        '인증번호는 #입니다.', '본인 확인 번호 #', '인증 코드: #', '인증번호 [#]를 입력해주세요.',
        'Verification code: #', 'Use code # for verification'),
    '# is your otp to log in.': (
        '로그인 일회용 비밀번호는 #입니다.', '로그인 OTP #', '# 로그인 인증코드',
        '일회용 인증번호 #', 'Your one-time password is #', 'OTP for login: #'),
}


def augment(train):
    positives = {row.text for row in train if row.source == 'otp.csv' and row.label == 0}
    if positives != TRANSLATIONS.keys():
        raise ValueError('Recheck training-only translations after dataset changes')
    extra = []
    for original, variants in TRANSLATIONS.items():
        for prefix in ('', '[서비스] ', 'Example ', '[Web발신] '):
            for variant in (original, *variants):
                extra.append(Sample('train_paraphrase', normalize(prefix + variant)[0], 0))
    return extra
