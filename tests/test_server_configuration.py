import unittest

from deploy.configure_quality import update_environment


class ServerConfigurationTests(unittest.TestCase):
    def test_credentials_replaced_without_changing_other_settings(self):
        source = '# saved settings\nFITGUIDE_ENV=development\nEASYDL_API_KEY=equipment-test\nEASYDL_QUALITY_API_KEY=old\n'
        result = update_environment(source, {'EASYDL_QUALITY_API_KEY': 'new-test',
                                             'EASYDL_QUALITY_SECRET_KEY': 'secret-test'})
        self.assertIn('FITGUIDE_ENV=development', result)
        self.assertIn('EASYDL_API_KEY=equipment-test', result)
        self.assertEqual(result.count('EASYDL_QUALITY_API_KEY='), 1)
        self.assertIn('EASYDL_QUALITY_API_KEY="new-test"', result)
        self.assertNotIn('=old', result)

    def test_invalid_values_cannot_inject_environment_settings(self):
        for value in ('', 'key\nINJECTED=1', 'key\rvalue', 'key\0value'):
            with self.assertRaises(ValueError):
                update_environment('', {'EASYDL_QUALITY_API_KEY': value})


if __name__ == '__main__':
    unittest.main()
