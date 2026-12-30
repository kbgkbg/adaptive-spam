"""Download the four pinned public inputs. Do not extract archives onto disk."""
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
SOURCES = {
    'korean.csv': 'https://huggingface.co/datasets/meal-bbang/Korean_message/resolve/733664490a9a1bc985e7590f8a9bd392566e6834/lgaidataset.csv',
    'phishing.zip': 'https://raw.githubusercontent.com/Ez-Sy01/KOR_phishing_Detect-Dataset/6e403edf816f7f6899b8a5b32c2839d581d164a8/data/KOR_phishing_data_raw.zip',
    'sms.zip': 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip',
    'otp.csv': 'https://huggingface.co/datasets/alusci/sms-otp-spam-dataset/resolve/02b19da712a39a743fe8674a80b380b6fd4b99e8/SMS_OTP_10000_samples.csv',
}

CHECKSUM = {
    'korean.csv': 'd56a0c0aea67df0ad3bc783fad37dc56cbe2b64c531e3f335a43befce08abe0d',
    'otp.csv': 'd90055658724a4edf2f70569517bbf996e4a0d4ed23fafd153413b1d55df8579',
    'phishing.zip': '2b983c583f72f973042fada5d190bb6566b5fed7b66b229c25cb59ddfa00aac1',
    'sms.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3',
}


def verify(name, data):
    if sha256(data).hexdigest() != CHECKSUM[name]:
        raise ValueError(f'Unexpected public file: {name}')
    return data


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        with urlopen(url, timeout=60) as response:
            data = response.read(20_000_000)
        verify(name, data)
        print(name, len(data))
        (RAW / name).write_bytes(data)
