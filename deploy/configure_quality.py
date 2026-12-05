"""Enter EasyDL credentials on the server without displaying them or changing other settings."""
import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', action='store_true', help='configure the four video services with a shared authorized application')
    args = parser.parse_args()
    path = Path('/etc/fitguide/fitguide.env')
    if os.name != 'posix' or os.geteuid() != 0:
        raise SystemExit('Run on the server using sudo python3 /opt/fitguide/deploy/configure_quality.py')
    if not sys.stdin.isatty():
        raise SystemExit('Use an interactive server terminal so credentials remain hidden')
    if not path.is_file():
        raise SystemExit('FitGuide server environment has not been prepared')
    def endpoint_input(prompt, default):
        endpoint = input(prompt).strip() or default
        url = urlsplit(endpoint)
        if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise SystemExit('Use the full HTTPS API URL without credentials or query parameters')
        return endpoint
    values = {}
    if args.video:
        values['EASYDL_VIDEO_API_KEY'] = getpass.getpass('Video application API Key (hidden): ').strip()
        values['EASYDL_VIDEO_SECRET_KEY'] = getpass.getpass('Video application Secret Key (hidden): ').strip()
        for task in ('KIE','KFE','Elbow','Knees'):
            prefix = 'EASYDL_'+task.upper()
            default = 'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/video_cls/fitguide'+task.lower()+'v1'
            values[prefix+'_API_URL'] = endpoint_input(task+' API URL ['+default+']: ', default)
            values[prefix+'_MODEL_VERSION'] = input(task+' model version [unversioned; Enter if unknown]: ').strip() or 'unversioned'
    else:
        endpoint = endpoint_input('Quality API URL [fitguidequalityv1]: ',
            'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/classification/fitguidequalityv1')
        values['EASYDL_QUALITY_API_URL'] = endpoint
        values['EASYDL_QUALITY_API_KEY'] = getpass.getpass('EasyDL API Key (hidden): ').strip()
        values['EASYDL_QUALITY_SECRET_KEY'] = getpass.getpass('EasyDL Secret Key (hidden): ').strip()
        values['EASYDL_QUALITY_MODEL_VERSION'] = input('Model version [model-734497-pending-version]: ').strip() or 'model-734497-pending-version'
    original = path.read_text(encoding='utf-8')
    updated = update_environment(original, values)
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
