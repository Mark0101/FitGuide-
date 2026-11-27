"""Enter EasyDL credentials on the server without displaying them or changing other settings."""
import getpass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit


def update_environment(original, values):
    lines = [line for line in original.splitlines() if line.partition('=')[0].strip() not in values]
    for name, value in values.items():
        if not value or any(ord(char) < 32 or ord(char) > 126 for char in value):
            raise ValueError('Configuration values must be nonempty printable ASCII')
        escaped = value.replace('\\', '\\\\').replace('"', '\\"')
        lines.append(f'{name}="{escaped}"')
    return '\n'.join(lines)+'\n'


def main():
    path = Path('/etc/fitguide/fitguide.env')
    if os.name != 'posix' or os.geteuid() != 0:
        raise SystemExit('Run on the server using sudo python3 /opt/fitguide/deploy/configure_quality.py')
    if not sys.stdin.isatty():
        raise SystemExit('Use an interactive server terminal so credentials remain hidden')
    if not path.is_file():
        raise SystemExit('FitGuide server environment has not been prepared')
    endpoint = input('Quality API URL [fitguidequalityv1]: ').strip() or (
        'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/classification/fitguidequalityv1')
    url = urlsplit(endpoint)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise SystemExit('Use the full HTTPS classification URL without credentials or query parameters')
    key = getpass.getpass('EasyDL API Key (hidden): ').strip()
    secret = getpass.getpass('EasyDL Secret Key (hidden): ').strip()
    version = input('Model version [model-734497-pending-version]: ').strip() or 'model-734497-pending-version'
    original = path.read_text(encoding='utf-8')
    updated = update_environment(original, {'EASYDL_QUALITY_API_URL': endpoint,
        'EASYDL_QUALITY_API_KEY': key, 'EASYDL_QUALITY_SECRET_KEY': secret,
        'EASYDL_QUALITY_MODEL_VERSION': version})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            os.fchmod(handle.fileno(), 0o600)
            handle.write(updated)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
    subprocess.run(['systemctl', 'restart', 'fitguide'], check=True)
    print('Quality configuration saved and service restarted. Credentials were not displayed.')


if __name__ == '__main__':
    main()
