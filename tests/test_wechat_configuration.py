import contextlib
import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from deploy import configure_wechat


@unittest.skipUnless(__import__('os').name == 'posix', 'Server configuration requires Linux')
class WechatConfigurationTests(unittest.TestCase):
    def test_stages_credentials_without_changing_runtime_or_baidu(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'test.env'
            target.write_text('FITGUIDE_ENV=development\nEASYDL_API_KEY=equipment-test\n')
            def selected_path(value):
                return target if str(value) == '/etc/fitguide/fitguide.env' else Path(value)
            output = io.StringIO()
            with patch.object(configure_wechat, 'Path', side_effect=selected_path), \
                 patch('os.geteuid', return_value=0), patch('sys.stdin.isatty', return_value=True), \
                 patch('builtins.input', return_value=''), \
                 patch('getpass.getpass', return_value='wechat-secret-test'), contextlib.redirect_stdout(output):
                configure_wechat.main()
            saved = target.read_text()
            self.assertIn('FITGUIDE_ENV=development', saved)
            self.assertIn('EASYDL_API_KEY=equipment-test', saved)
            self.assertIn('FITGUIDE_WECHAT_APP_SECRET="wechat-secret-test"', saved)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertNotIn('wechat-secret-test', output.getvalue())

    def test_empty_secret_preserves_existing_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'test.env'
            original = 'FITGUIDE_ENV=development\n'
            target.write_text(original)
            with patch.object(configure_wechat, 'Path', return_value=target), \
                 patch('os.geteuid', return_value=0), patch('sys.stdin.isatty', return_value=True), \
                 patch('builtins.input', return_value=''), patch('getpass.getpass', return_value=''):
                with self.assertRaises(SystemExit):
                    configure_wechat.main()
            self.assertEqual(target.read_text(), original)


if __name__ == '__main__':
    unittest.main()
