"""Stage WeChat login credentials on the server; HTTPS activation is a separate step."""
import getpass
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.configure_quality import update_environment


def main():
    if os.name != 'posix' or os.geteuid() != 0 or not sys.stdin.isatty():
        raise SystemExit('Run in an interactive server terminal using sudo python3 /opt/fitguide/deploy/configure_wechat.py')
    path = Path('/etc/fitguide/fitguide.env')
    if not path.is_file():
        raise SystemExit('FitGuide environment file is missing')
    app_id = input('WeChat AppID [wx2d11419930485a82]: ').strip() or 'wx2d11419930485a82'
    if not re.fullmatch(r'wx[0-9a-fA-F]{16}', app_id):
        raise SystemExit('Check the mini program AppID')
    app_secret = getpass.getpass('WeChat AppSecret (hidden, NOT the Baidu Secret Key): ').strip()
    if not app_secret:
        raise SystemExit('AppSecret must not be empty; existing settings were preserved')
    updated = update_environment(path.read_text(encoding='utf-8'), {
        'FITGUIDE_WECHAT_APP_ID': app_id, 'FITGUIDE_WECHAT_APP_SECRET': app_secret})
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
    print('WeChat credentials saved. Existing runtime mode and Baidu configuration preserved.')


if __name__ == '__main__':
    main()
